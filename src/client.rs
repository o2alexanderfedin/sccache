// Copyright 2016 Mozilla Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use crate::errors::*;
use crate::net::Connection;
use crate::protocol::{Request, Response};
use crate::util;
use backon::BlockingRetryable;
use byteorder::{BigEndian, ByteOrder};
#[cfg(unix)]
use std::io::Write;
use std::io::{self, BufReader, BufWriter, Read};

/// A connection to an sccache server.
pub struct ServerConnection {
    /// A reader for the socket connected to the server.
    reader: BufReader<Box<dyn Connection>>,
    /// A writer for the socket connected to the server.
    writer: BufWriter<Box<dyn Connection>>,
    /// The pipe jobserver of the build that a compile request sends (see
    /// [`ServerConnection::request_compile`]).
    #[cfg(unix)]
    build_jobserver: Option<[std::os::fd::RawFd; 2]>,
}

impl ServerConnection {
    /// Create a new connection using `stream`.
    pub fn new(conn: Box<dyn Connection>) -> io::Result<ServerConnection> {
        let write_conn = conn.try_clone()?;
        Ok(ServerConnection {
            reader: BufReader::new(conn),
            writer: BufWriter::new(write_conn),
            #[cfg(unix)]
            build_jobserver: None,
        })
    }

    /// The two descriptors of the pipe jobserver of the build, read end
    /// first, that each compile request sends. The caller finds them with
    /// [`crate::jobserver::pipe_jobserver_of_env`] before it makes any
    /// descriptor of its own, and keeps them open.
    #[cfg(unix)]
    pub fn send_build_jobserver(&mut self, fds: Option<[std::os::fd::RawFd; 2]>) {
        self.build_jobserver = fds;
    }

    /// Send `request` to the server, read and return a `Response`.
    pub fn request(&mut self, request: Request) -> Result<Response> {
        trace!("ServerConnection::request");
        util::write_length_prefixed_bincode(&mut self.writer, request)?;
        trace!("ServerConnection::request: sent request");
        self.read_one_response()
    }

    /// Send the `Compile` request `request` to the server, read and return a
    /// `Response`. On Unix, when the caller gave the pipe jobserver of the
    /// build (see [`ServerConnection::send_build_jobserver`]), its two
    /// descriptors go with the first bytes of the request (SCM_RIGHTS), so
    /// the compiler that the server runs can use the jobserver of the build.
    /// The bytes are the same
    /// as those of [`ServerConnection::request`]: a server that does not
    /// receive descriptors reads the request as usual, and the kernel drops
    /// the descriptors.
    pub fn request_compile(&mut self, request: Request) -> Result<Response> {
        trace!("ServerConnection::request_compile");
        #[cfg(unix)]
        if let Some(fds) = self.build_jobserver {
            let mut frame = Vec::new();
            util::write_length_prefixed_bincode(&mut frame, request)?;
            self.writer.flush()?;
            let sent = self.writer.get_mut().write_all_with_fds(&frame, &fds)?;
            trace!("ServerConnection::request_compile: sent request, jobserver: {sent}");
            return self.read_one_response();
        }
        self.request(request)
    }

    /// Read a single `Response` from the server.
    pub fn read_one_response(&mut self) -> Result<Response> {
        trace!("ServerConnection::read_one_response");
        let mut bytes = [0; 4];
        self.reader.read_exact(&mut bytes).map_err(|e| {
            let context = if e.kind() == io::ErrorKind::UnexpectedEof {
                "the sccache server closed the connection without replying; \
                 it may have crashed, check its log (SCCACHE_ERROR_LOG)"
            } else {
                "Failed to read response header"
            };
            anyhow::Error::new(e).context(context)
        })?;
        let len = BigEndian::read_u32(&bytes);
        trace!("Should read {} more bytes", len);
        let mut data = vec![0; len as usize];
        self.reader.read_exact(&mut data)?;
        trace!("Done reading");
        Ok(bincode::deserialize(&data)?)
    }
}

/// Establish a TCP connection to an sccache server listening on `addr`.
pub fn connect_to_server(addr: &crate::net::SocketAddr) -> io::Result<ServerConnection> {
    trace!("connect_to_server({addr})");
    let conn = crate::net::connect(addr)?;
    ServerConnection::new(conn)
}

/// Attempt to establish a TCP connection to an sccache server listening on `addr`.
///
/// If the connection fails, retry a few times.
pub fn connect_with_retry(addr: &crate::net::SocketAddr) -> io::Result<ServerConnection> {
    trace!("connect_with_retry({addr})");
    // TODOs:
    // * Pass the server Child in here, so we can stop retrying
    //   if the process exited.
    // * Send a pipe handle to the server process so it can notify
    //   us once it starts the server instead of us polling.
    let backoff = backon::ConstantBuilder::default()
        .with_delay(std::time::Duration::from_millis(500))
        .with_max_times(10);
    match (|| connect_to_server(addr)).retry(backoff).call() {
        Ok(conn) => Ok(conn),
        Err(e) => Err(io::Error::new(
            io::ErrorKind::TimedOut,
            format!("Connection to server timed out: {:?}", e),
        )),
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use std::net::{TcpListener, TcpStream};

    #[test]
    fn test_read_one_response_server_hung_up() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        drop(listener.accept().unwrap());
        let mut conn = ServerConnection::new(Box::new(stream)).unwrap();
        let err = conn.read_one_response().unwrap_err();
        assert!(
            err.to_string()
                .starts_with("the sccache server closed the connection without replying"),
            "{err:#}"
        );
    }
}
