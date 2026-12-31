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

//! The module is used to provide abstraction over TCP socket and UDS.

use std::fmt;
#[cfg(target_os = "android")]
use std::os::android::net::SocketAddrExt;
#[cfg(target_os = "linux")]
use std::os::linux::net::SocketAddrExt;

use futures::{Future, TryFutureExt};
use tokio::io::{AsyncRead, AsyncWrite};

use crate::jobserver::BuildJobserver;

// A unify version of `std::net::SocketAddr` and Unix domain socket.
#[derive(Debug)]
pub enum SocketAddr {
    Net(std::net::SocketAddr),
    // This could work on Windows in the future. See also rust-lang/rust#56533.
    #[cfg(unix)]
    Unix(std::path::PathBuf),
    #[cfg(any(target_os = "linux", target_os = "android"))]
    UnixAbstract(Vec<u8>),
}

impl fmt::Display for SocketAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SocketAddr::Net(addr) => write!(f, "{}", addr),
            #[cfg(unix)]
            SocketAddr::Unix(p) => write!(f, "{}", p.display()),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            SocketAddr::UnixAbstract(p) => write!(f, "\\x00{}", p.escape_ascii()),
        }
    }
}

impl SocketAddr {
    /// Get a Net address that with IP part set to "127.0.0.1".
    #[inline]
    pub fn with_port(port: u16) -> Self {
        SocketAddr::Net(std::net::SocketAddr::from(([127, 0, 0, 1], port)))
    }

    #[inline]
    pub fn as_net(&self) -> Option<&std::net::SocketAddr> {
        match self {
            SocketAddr::Net(addr) => Some(addr),
            #[cfg(unix)]
            _ => None,
        }
    }

    /// Parse a string as a unix domain socket.
    ///
    /// The string should follow the format of `self.to_string()`.
    #[cfg(unix)]
    pub fn parse_uds(s: &str) -> std::io::Result<Self> {
        // Parse abstract socket address first as it can contain any chars.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            if s.starts_with("\\x00") {
                // Rust abstract path expects no prepend '\x00'.
                let data = crate::util::ascii_unescape_default(&s.as_bytes()[4..])?;
                return Ok(SocketAddr::UnixAbstract(data));
            }
        }
        let path = std::path::PathBuf::from(s);
        Ok(SocketAddr::Unix(path))
    }

    #[cfg(unix)]
    pub fn is_unix_path(&self) -> bool {
        matches!(self, SocketAddr::Unix(_))
    }

    #[cfg(not(unix))]
    pub fn is_unix_path(&self) -> bool {
        false
    }
}

// A helper trait to unify the behavior of TCP and UDS listener.
pub trait Acceptor {
    type Socket: AsyncRead + AsyncWrite + Unpin + Send;

    fn accept(&self) -> impl Future<Output = tokio::io::Result<Self::Socket>> + Send;
    fn local_addr(&self) -> tokio::io::Result<Option<SocketAddr>>;

    /// The slot where `socket` puts the jobserver of the build that the client
    /// sent with its first bytes, if this kind of socket can receive one.
    fn build_jobserver_slot(_socket: &Self::Socket) -> Option<BuildJobserverSlot> {
        None
    }
}

/// The jobserver of the build that the client of a connection sent with the
/// first bytes of the connection (see `UnixServerStream`). The server gives
/// it to the first request of the connection when that is a compile.
#[derive(Clone, Default)]
pub struct BuildJobserverSlot(std::sync::Arc<std::sync::Mutex<Option<BuildJobserver>>>);

impl BuildJobserverSlot {
    /// Takes the jobserver out of the slot.
    pub fn take(&self) -> Option<BuildJobserver> {
        self.lock().take()
    }

    #[cfg(unix)]
    fn put(&self, build: BuildJobserver) {
        *self.lock() = Some(build);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<BuildJobserver>> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl Acceptor for tokio::net::TcpListener {
    type Socket = tokio::net::TcpStream;

    #[inline]
    fn accept(&self) -> impl Future<Output = tokio::io::Result<Self::Socket>> + Send {
        tokio::net::TcpListener::accept(self).and_then(|(s, _)| {
            // Failing here would end the accept loop: a connection the peer
            // already reset can refuse it.
            set_nodelay(&s, s.set_nodelay(true));
            futures::future::ok(s)
        })
    }

    #[inline]
    fn local_addr(&self) -> tokio::io::Result<Option<SocketAddr>> {
        tokio::net::TcpListener::local_addr(self).map(|a| Some(SocketAddr::Net(a)))
    }
}

// A helper trait to unify the behavior of TCP and UDS stream.
pub trait Connection: std::io::Read + std::io::Write + Send {
    fn try_clone(&self) -> std::io::Result<Box<dyn Connection>>;

    /// Writes all of `buf`, and sends `fds` with its first bytes (SCM_RIGHTS
    /// on a Unix socket). The bytes are the same as with a plain write; a
    /// reader that does not receive descriptors reads them as usual. Returns
    /// whether the descriptors went. This default sends none.
    #[cfg(unix)]
    fn write_all_with_fds(
        &mut self,
        buf: &[u8],
        fds: &[std::os::fd::RawFd],
    ) -> std::io::Result<bool> {
        let _ = fds;
        self.write_all(buf)?;
        Ok(false)
    }
}

impl Connection for std::net::TcpStream {
    #[inline]
    fn try_clone(&self) -> std::io::Result<Box<dyn Connection>> {
        let stream = std::net::TcpStream::try_clone(self)?;
        Ok(Box::new(stream))
    }
}

/// Report a failure to disable Nagle's algorithm on `stream`, which is not worth
/// failing the connection over. Without it, the last segment of a message
/// spanning several waits on the peer's delayed ACK.
fn set_nodelay(stream: &impl std::fmt::Debug, result: std::io::Result<()>) {
    if let Err(e) = result {
        warn!("failed to set TCP_NODELAY on {stream:?}: {e}");
    }
}

// Helper function to create a stream. Uses dynamic dispatch to make code more
// readable.
pub fn connect(addr: &SocketAddr) -> std::io::Result<Box<dyn Connection>> {
    match addr {
        SocketAddr::Net(addr) => {
            let stream = std::net::TcpStream::connect(addr)?;
            set_nodelay(&stream, stream.set_nodelay(true));
            Ok(Box::new(stream) as Box<dyn Connection>)
        }
        #[cfg(unix)]
        SocketAddr::Unix(p) => {
            std::os::unix::net::UnixStream::connect(p).map(|s| Box::new(s) as Box<dyn Connection>)
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        SocketAddr::UnixAbstract(p) => {
            let sock = std::os::unix::net::SocketAddr::from_abstract_name(p)?;
            std::os::unix::net::UnixStream::connect_addr(&sock)
                .map(|s| Box::new(s) as Box<dyn Connection>)
        }
    }
}

#[cfg(all(unix, test))]
pub use unix_imp::UnixServerStream;

#[cfg(unix)]
mod unix_imp {
    use std::io::{self, Write};
    use std::mem::{self, MaybeUninit};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
    use std::pin::Pin;
    use std::task::{Context, Poll, ready};

    use futures::TryFutureExt;
    use tokio::io::{Interest, ReadBuf};

    use super::*;

    /// The most descriptors that one send carries. The client sends two.
    const MAX_FDS: usize = 8;

    /// A buffer for the control part of `sendmsg` and `recvmsg`, aligned for
    /// a `cmsghdr`. It has room for the control part of any SCM_RIGHTS
    /// message that a kernel lets a peer send (Linux: at most `SCM_MAX_FD`,
    /// 253 descriptors; XNU: control data of at most `MCLBYTES`, 2 KiB, after
    /// its expansion), so the kernel never cuts the control part of a read.
    /// When it cuts it (`MSG_CTRUNC`), macOS has already put all descriptors
    /// of the message into this process: the ones past the cut stay open,
    /// with no close-on-exec, and no code knows their numbers.
    #[repr(C, align(8))]
    struct ControlBuffer([u8; 4096]);

    /// The room for the control part of `count` descriptors.
    fn control_space(count: usize) -> usize {
        // SAFETY: `CMSG_SPACE` only computes a size.
        unsafe { libc::CMSG_SPACE((count * mem::size_of::<RawFd>()) as _) as usize }
    }

    impl ControlBuffer {
        fn new() -> ControlBuffer {
            let buffer = ControlBuffer([0; 4096]);
            assert!(control_space(MAX_FDS) <= buffer.0.len());
            buffer
        }
    }

    /// No SIGPIPE when the server has closed the socket, where the system
    /// has `MSG_NOSIGNAL`. Elsewhere (macOS) the error comes as `EPIPE`, as
    /// Rust programs ignore SIGPIPE.
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "illumos",
        target_os = "solaris"
    ))]
    const SEND_FLAGS: libc::c_int = libc::MSG_NOSIGNAL;
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "illumos",
        target_os = "solaris"
    )))]
    const SEND_FLAGS: libc::c_int = 0;

    /// Sends the first bytes of `buf` with `fds` as one SCM_RIGHTS message.
    /// Returns how many bytes went.
    fn send_with_fds(socket: RawFd, buf: &[u8], fds: &[RawFd]) -> io::Result<usize> {
        let mut control = ControlBuffer::new();
        assert!(!fds.is_empty() && control_space(fds.len()) <= control.0.len());
        let data_len = mem::size_of_val(fds);
        let mut iov = libc::iovec {
            iov_base: buf.as_ptr() as *mut libc::c_void,
            iov_len: buf.len(),
        };
        // SAFETY: a zeroed `msghdr` is a valid empty message. The control
        // part has room for `fds` (see `ControlBuffer::new`), and `sendmsg`
        // only reads `buf`, `iov` and `control`, which live past the call.
        unsafe {
            let mut msg: libc::msghdr = mem::zeroed();
            msg.msg_iov = &mut iov;
            msg.msg_iovlen = 1;
            msg.msg_control = control.0.as_mut_ptr().cast();
            msg.msg_controllen = libc::CMSG_SPACE(data_len as _) as _;
            let cmsg = libc::CMSG_FIRSTHDR(&msg);
            (*cmsg).cmsg_level = libc::SOL_SOCKET;
            (*cmsg).cmsg_type = libc::SCM_RIGHTS;
            (*cmsg).cmsg_len = libc::CMSG_LEN(data_len as _) as _;
            std::ptr::copy_nonoverlapping(
                fds.as_ptr().cast::<u8>(),
                libc::CMSG_DATA(cmsg),
                data_len,
            );
            let sent = libc::sendmsg(socket, &msg, SEND_FLAGS);
            if sent < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(sent as usize)
        }
    }

    /// The kernel sets close-on-exec on each descriptor that comes, where
    /// the system has `MSG_CMSG_CLOEXEC`.
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "illumos"
    ))]
    const RECV_FLAGS: libc::c_int = libc::MSG_CMSG_CLOEXEC;
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "illumos"
    )))]
    const RECV_FLAGS: libc::c_int = 0;

    /// `recvmsg` with [`RECV_FLAGS`] gives each descriptor close-on-exec.
    const RECV_SETS_CLOEXEC: bool = RECV_FLAGS != 0;

    /// Sets close-on-exec on `fd`.
    fn set_cloexec(fd: &OwnedFd) -> io::Result<()> {
        // SAFETY: `fcntl` with these commands only reads and sets the
        // descriptor flags of a descriptor that we own.
        unsafe {
            let flags = libc::fcntl(fd.as_raw_fd(), libc::F_GETFD);
            if flags == -1
                || libc::fcntl(fd.as_raw_fd(), libc::F_SETFD, flags | libc::FD_CLOEXEC) == -1
            {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }

    /// What one `recvmsg` gave.
    struct Received {
        len: usize,
        fds: Vec<OwnedFd>,
        /// Not all descriptors of the message are in `fds`: the kernel cut
        /// the control part (`MSG_CTRUNC`), or a descriptor could not get
        /// close-on-exec and closed at once.
        incomplete: bool,
    }

    /// Reads into `buf` with `recvmsg`. Each descriptor that came is an
    /// `OwnedFd` at once, so each path closes it, and each has close-on-exec
    /// before the next one is taken. Where the system has no
    /// `MSG_CMSG_CLOEXEC` (macOS), a child that another thread spawns between
    /// the `recvmsg` and the `fcntl` can still get a copy, which stays open
    /// until that child ends: no portable call closes this window. The child
    /// does not know the numbers, so it takes no token; only the pipe of the
    /// build stays open longer.
    fn recv_with_fds(socket: RawFd, buf: &mut [MaybeUninit<u8>]) -> io::Result<Received> {
        let mut control = ControlBuffer::new();
        let mut iov = libc::iovec {
            iov_base: buf.as_mut_ptr().cast(),
            iov_len: buf.len(),
        };
        let mut fds = Vec::new();
        let mut lost = false;
        // SAFETY: a zeroed `msghdr` is a valid empty message; `iov` and
        // `control` live past the call. The kernel writes at most
        // `msg_controllen` bytes of control messages, and each SCM_RIGHTS
        // message holds whole descriptors that are now open in this process.
        let (len, flags) = unsafe {
            let mut msg: libc::msghdr = mem::zeroed();
            msg.msg_iov = &mut iov;
            msg.msg_iovlen = 1;
            msg.msg_control = control.0.as_mut_ptr().cast();
            msg.msg_controllen = mem::size_of::<ControlBuffer>() as _;
            let len = libc::recvmsg(socket, &mut msg, RECV_FLAGS);
            if len < 0 {
                return Err(io::Error::last_os_error());
            }
            let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
            while !cmsg.is_null() {
                if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                    let data = libc::CMSG_DATA(cmsg);
                    let header = data as usize - cmsg as usize;
                    // When the kernel cuts the control part, macOS keeps the
                    // whole `cmsg_len`: read only the numbers that came.
                    let end = control.0.as_ptr() as usize + msg.msg_controllen as usize;
                    let len = ((*cmsg).cmsg_len as usize)
                        .saturating_sub(header)
                        .min(end.saturating_sub(data as usize));
                    let count = len / mem::size_of::<RawFd>();
                    for i in 0..count {
                        let fd = std::ptr::read_unaligned(data.cast::<RawFd>().add(i));
                        let fd = OwnedFd::from_raw_fd(fd);
                        let cloexec = if RECV_SETS_CLOEXEC {
                            Ok(())
                        } else {
                            set_cloexec(&fd)
                        };
                        match cloexec {
                            Ok(()) => fds.push(fd),
                            Err(e) => {
                                // Each later child would get it: close it now.
                                warn!("closed a received descriptor with no close-on-exec: {e}");
                                lost = true;
                            }
                        }
                    }
                }
                cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
            }
            (len as usize, msg.msg_flags)
        };
        let truncated = flags & libc::MSG_CTRUNC != 0;
        if truncated {
            // The buffer holds any control part that a kernel sends, so this
            // should not occur. On macOS the descriptors past the cut are
            // now open in this process with no number that we know.
            warn!("the kernel cut the control part of a read; descriptors can stay open");
        }
        Ok(Received {
            len,
            fds,
            incomplete: truncated || lost,
        })
    }

    /// Whether `fd` is open with the access mode `mode` (`O_RDONLY` or
    /// `O_WRONLY`), or for reading and writing.
    fn opened_for(fd: &OwnedFd, mode: libc::c_int) -> bool {
        // SAFETY: `F_GETFL` only reads the status flags of a descriptor that
        // we own. It changes nothing: the open file is also the one of the
        // build.
        let flags = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFL) };
        flags != -1 && matches!(flags & libc::O_ACCMODE, m if m == mode || m == libc::O_RDWR)
    }

    /// Whether `read` and `write` are the two ends of one pipe or FIFO, as
    /// far as the system shows it. Linux gives both ends of a pipe one inode.
    /// macOS and the BSDs give each end of a pipe its own inode, so there no
    /// check is possible, and any two ends pass.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn one_pipe(read: &OwnedFd, write: &OwnedFd) -> bool {
        let identity = |fd: &OwnedFd| {
            let mut stat = MaybeUninit::<libc::stat>::uninit();
            // SAFETY: `fstat` writes the `stat` when it returns 0.
            unsafe {
                (libc::fstat(fd.as_raw_fd(), stat.as_mut_ptr()) == 0).then(|| {
                    let stat = stat.assume_init();
                    (stat.st_dev, stat.st_ino)
                })
            }
        };
        identity(read).is_some_and(|ends| Some(ends) == identity(write))
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn one_pipe(_read: &OwnedFd, _write: &OwnedFd) -> bool {
        true
    }

    /// The jobserver of the build in the descriptors that a read received,
    /// if they are one: they came with the first read of the connection, are
    /// exactly two, all came (`incomplete` is false), both are pipes or
    /// FIFOs, the first is open for reading and the second for writing, and
    /// both are ends of one pipe (see [`one_pipe`]). Else all of them close
    /// here.
    fn keep(first_read: bool, fds: Vec<OwnedFd>, incomplete: bool) -> Option<BuildJobserver> {
        if !first_read || incomplete {
            return None;
        }
        let [read, write]: [OwnedFd; 2] = fds.try_into().ok()?;
        let pipes = [&read, &write]
            .into_iter()
            .all(|fd| crate::jobserver::is_fifo(std::os::fd::AsFd::as_fd(fd)));
        let modes = opened_for(&read, libc::O_RDONLY) && opened_for(&write, libc::O_WRONLY);
        (pipes && modes && one_pipe(&read, &write)).then(|| BuildJobserver::new(read, write))
    }

    /// A connection to the server on a Unix socket. It reads with `recvmsg`,
    /// so it can receive the jobserver of the build that the client sends
    /// with the first bytes of a compile request (see
    /// [`Connection::write_all_with_fds`]), and puts it into its slot.
    pub struct UnixServerStream {
        inner: tokio::net::UnixStream,
        /// No read of the connection has ended yet.
        first_read: bool,
        slot: BuildJobserverSlot,
    }

    impl UnixServerStream {
        pub fn new(inner: tokio::net::UnixStream) -> UnixServerStream {
            UnixServerStream {
                inner,
                first_read: true,
                slot: BuildJobserverSlot::default(),
            }
        }

        /// The slot of the jobserver of the build that came with the first
        /// bytes.
        pub fn build_jobserver_slot(&self) -> BuildJobserverSlot {
            self.slot.clone()
        }

        fn received(&mut self, fds: Vec<OwnedFd>, incomplete: bool) {
            let first_read = mem::replace(&mut self.first_read, false);
            if fds.is_empty() && !incomplete {
                return;
            }
            match keep(first_read, fds, incomplete) {
                Some(build) => self.slot.put(build),
                None => debug!("dropped descriptors that are not the jobserver of a build"),
            }
        }
    }

    impl AsyncRead for UnixServerStream {
        fn poll_read(
            self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &mut ReadBuf<'_>,
        ) -> Poll<io::Result<()>> {
            let this = self.get_mut();
            if buf.remaining() == 0 {
                return Poll::Ready(Ok(()));
            }
            loop {
                ready!(this.inner.poll_read_ready(cx))?;
                let socket = this.inner.as_raw_fd();
                // SAFETY: `recv_with_fds` writes only bytes, and only the
                // `len` bytes that it read are taken as initialized.
                let unfilled = unsafe { buf.unfilled_mut() };
                match this
                    .inner
                    .try_io(Interest::READABLE, || recv_with_fds(socket, unfilled))
                {
                    Ok(Received {
                        len,
                        fds,
                        incomplete,
                    }) => {
                        // SAFETY: `recvmsg` wrote `len` bytes.
                        unsafe { buf.assume_init(len) };
                        buf.advance(len);
                        this.received(fds, incomplete);
                        return Poll::Ready(Ok(()));
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
                    Err(e) => return Poll::Ready(Err(e)),
                }
            }
        }
    }

    impl AsyncWrite for UnixServerStream {
        fn poll_write(
            self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<io::Result<usize>> {
            Pin::new(&mut self.get_mut().inner).poll_write(cx, buf)
        }

        fn poll_write_vectored(
            self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            bufs: &[io::IoSlice<'_>],
        ) -> Poll<io::Result<usize>> {
            Pin::new(&mut self.get_mut().inner).poll_write_vectored(cx, bufs)
        }

        fn is_write_vectored(&self) -> bool {
            self.inner.is_write_vectored()
        }

        fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Pin::new(&mut self.get_mut().inner).poll_flush(cx)
        }

        fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Pin::new(&mut self.get_mut().inner).poll_shutdown(cx)
        }
    }

    impl Acceptor for tokio::net::UnixListener {
        type Socket = UnixServerStream;

        #[inline]
        fn accept(&self) -> impl Future<Output = tokio::io::Result<Self::Socket>> + Send {
            tokio::net::UnixListener::accept(self)
                .and_then(|(s, _)| futures::future::ok(UnixServerStream::new(s)))
        }

        fn build_jobserver_slot(socket: &UnixServerStream) -> Option<BuildJobserverSlot> {
            Some(socket.build_jobserver_slot())
        }

        #[inline]
        fn local_addr(&self) -> tokio::io::Result<Option<SocketAddr>> {
            let addr = tokio::net::UnixListener::local_addr(self)?;
            if let Some(p) = addr.as_pathname() {
                return Ok(Some(SocketAddr::Unix(p.to_path_buf())));
            }
            // TODO: support get addr from abstract socket.
            // tokio::net::SocketAddr needs to support `as_abstract_name`.
            // #[cfg(any(target_os = "linux", target_os = "android"))]
            // if let Some(p) = addr.0.as_abstract_name() {
            //     return Ok(SocketAddr::UnixAbstract(p.to_vec()));
            // }
            Ok(None)
        }
    }

    impl Connection for std::os::unix::net::UnixStream {
        #[inline]
        fn try_clone(&self) -> std::io::Result<Box<dyn Connection>> {
            let stream = std::os::unix::net::UnixStream::try_clone(self)?;
            Ok(Box::new(stream))
        }

        /// One `sendmsg` with the descriptors, then plain writes for the rest
        /// of `buf`. When `sendmsg` fails before it sends a byte, all of
        /// `buf` goes with no descriptors.
        fn write_all_with_fds(&mut self, buf: &[u8], fds: &[RawFd]) -> io::Result<bool> {
            if buf.is_empty() || fds.is_empty() || fds.len() > MAX_FDS {
                self.write_all(buf)?;
                return Ok(false);
            }
            let sent = loop {
                match send_with_fds(self.as_raw_fd(), buf, fds) {
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    sent => break sent,
                }
            };
            match sent {
                Ok(len) => {
                    self.write_all(&buf[len..])?;
                    Ok(true)
                }
                Err(e) => {
                    debug!("could not send descriptors to the server: {e}");
                    self.write_all(buf)?;
                    Ok(false)
                }
            }
        }
    }

    #[cfg(test)]
    mod test {
        use super::*;
        use crate::test::utils::{TestPool, pipe_identity};
        use std::os::unix::net::UnixStream;
        use tokio::io::AsyncReadExt;

        /// A frame much larger than the buffer of a Unix socket, so that the
        /// first `sendmsg` can send only a part of it.
        fn big_frame() -> Vec<u8> {
            (0..1 << 20).map(|i| (i % 251) as u8).collect()
        }

        fn runtime() -> tokio::runtime::Runtime {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
        }

        /// The server end of a socket pair, as the acceptor gives it. Call it
        /// in a runtime.
        fn server_stream(socket: UnixStream) -> UnixServerStream {
            socket.set_nonblocking(true).unwrap();
            UnixServerStream::new(tokio::net::UnixStream::from_std(socket).unwrap())
        }

        /// Sends `frame` with `fds` on a thread, so that a frame larger than
        /// the socket buffer does not block the reader.
        fn send_on_thread(
            mut client: UnixStream,
            frame: Vec<u8>,
            fds: [RawFd; 2],
        ) -> std::thread::JoinHandle<(bool, UnixStream)> {
            std::thread::spawn(move || {
                let sent = client.write_all_with_fds(&frame, &fds).unwrap();
                (sent, client)
            })
        }

        /// A reader that reads the frame with plain reads, as a server before
        /// this change does, gets the same bytes. Linux releases the
        /// descriptors when the bytes that carry them are read. macOS gives
        /// them to the process of the reader, where they stay open until it
        /// ends: so slicecache gives the socket of a server of this change a
        /// new name, and a new client never sends them to an older server.
        /// The reader is a shell in a child process, so the descriptors that
        /// macOS gives it do not stay in the test process.
        #[test]
        fn build_jobserver_plain_reader_releases_the_descriptors() {
            use std::io::BufRead;
            use std::os::fd::OwnedFd;
            use std::process::{Command, Stdio};
            use std::sync::mpsc;
            use std::time::Duration;
            let timeout = Duration::from_secs(30);
            let mut pool = TestPool::new(2);
            let (mut client, server) = UnixStream::pair().unwrap();
            // The shell reads its stdin, the socket, one byte at a time.
            let mut reader = Command::new("/bin/sh")
                .args(["-c", "read -r frame; echo \"$frame\"; read -r go"])
                .stdin(Stdio::from(OwnedFd::from(server)))
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let stdout = reader.stdout.take().unwrap();
            let frame = b"a compile request\n";
            assert!(client.write_all_with_fds(frame, &pool.raw_fds()).unwrap());
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || {
                let mut line = String::new();
                let read = io::BufReader::new(stdout).read_line(&mut line);
                drop(tx.send(read.map(|_| line)));
            });
            let line = rx.recv_timeout(timeout).expect("the reader wrote nothing");
            assert_eq!(line.unwrap().as_bytes(), frame, "the bytes changed");
            pool.close_write();
            pool.take(2);
            let released_at_the_read = pool.at_end_now();
            if cfg!(any(target_os = "linux", target_os = "android")) {
                assert!(released_at_the_read, "Linux keeps the descriptors");
            }
            if cfg!(target_os = "macos") {
                assert!(!released_at_the_read, "macOS released the descriptors");
            }
            client.write_all(b"go\n").unwrap();
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || drop(tx.send(reader.wait())));
            let status = rx.recv_timeout(timeout).expect("the reader did not end");
            assert!(status.unwrap().success());
            drop(client);
            pool.assert_closed(0);
        }

        /// The server stream keeps the two descriptors that come with the
        /// first bytes of a connection: they are the pipe of the client.
        #[test]
        fn build_jobserver_kept_from_the_first_read() {
            let pool = TestPool::new(2);
            let (client, server) = UnixStream::pair().unwrap();
            let frame = big_frame();
            let sender = send_on_thread(client, frame.clone(), pool.raw_fds());
            let build = runtime().block_on(async {
                let mut server = server_stream(server);
                let mut got = vec![0; frame.len()];
                server.read_exact(&mut got).await.unwrap();
                assert!(got == frame, "the bytes changed");
                server.build_jobserver_slot().take()
            });
            let (sent, client) = sender.join().unwrap();
            assert!(sent, "the descriptors did not go");
            let build = build.expect("the slot is empty");
            assert_eq!(pipe_identity(build.read_end()), pool.identity());
            assert_eq!(pipe_identity(build.write_end()), pool.write_identity());
            // A token through the write end that came reaches the pool.
            let mut write = std::fs::File::from(build.write_end().try_clone_to_owned().unwrap());
            io::Write::write_all(&mut write, b"|").unwrap();
            drop(write);
            assert_eq!(pool.available(), 3);
            drop((build, client));
            pool.assert_closed(3);
        }

        /// Sends `plain` with no descriptors, then `frame` with `fds`, reads
        /// all through a server stream, and returns whether its slot got a
        /// jobserver. The reader takes `plain` before `frame` goes.
        fn kept(plain: &[u8], frame: &[u8], fds: &[RawFd]) -> bool {
            let (mut client, server) = UnixStream::pair().unwrap();
            runtime().block_on(async {
                let mut server = server_stream(server);
                if !plain.is_empty() {
                    client.write_all(plain).unwrap();
                    let mut got = vec![0; plain.len()];
                    server.read_exact(&mut got).await.unwrap();
                }
                let sent = send_with_fds(client.as_raw_fd(), frame, fds).unwrap();
                assert_eq!(sent, frame.len());
                let mut got = vec![0; frame.len()];
                server.read_exact(&mut got).await.unwrap();
                assert_eq!(got, frame);
                server.build_jobserver_slot().take().is_some()
            })
        }

        /// The server stream closes at once all descriptors that are not the
        /// two ends of one pipe, in order, with the first bytes. The check of
        /// `assert_closed` also finds a copy of a read end that stays open.
        #[test]
        fn build_jobserver_other_descriptors_are_dropped() {
            let pool = TestPool::new(2);
            let [read, write] = pool.raw_fds();
            let file = tempfile::tempfile().unwrap();
            let file = [file.try_clone().unwrap(), file];
            let frame = b"frame";
            assert!(!kept(&[], frame, &[read]), "one descriptor");
            assert!(!kept(&[], frame, &[read, write, read]), "three descriptors");
            let files = [file[0].as_raw_fd(), file[1].as_raw_fd()];
            assert!(!kept(&[], frame, &files), "two descriptors of a file");
            assert!(
                !kept(&[], frame, &[write, read]),
                "the ends in the wrong order"
            );
            assert!(
                !kept(b"abc", frame, &[read, write]),
                "a pair with a later read"
            );
            // SAFETY: `F_GETFD` only reads the flags of a descriptor.
            let stdin_open = || unsafe { libc::fcntl(0, libc::F_GETFD) != -1 };
            let before = stdin_open();
            // Before, the control part of a read had room for 8 descriptors:
            // macOS cut the rest and kept them open in the server.
            for count in [9, 32] {
                let many: Vec<RawFd> = [read, write].into_iter().cycle().take(count).collect();
                assert!(!kept(&[], frame, &many), "{count} descriptors");
            }
            // A read past the numbers that came would take 0 and close it.
            assert_eq!(stdin_open(), before, "the read closed descriptor 0");
            let other = TestPool::new(1);
            let mixed = [read, other.raw_fds()[1]];
            assert_eq!(
                kept(&[], frame, &mixed),
                !cfg!(any(target_os = "linux", target_os = "android")),
                "the ends of two pipes: Linux can tell them, macOS cannot"
            );
            other.assert_closed(1);
            assert!(kept(&[], frame, &[read, write]), "the pair of the pipe");
            drop(file);
            pool.assert_closed(2);
        }
    }
}
