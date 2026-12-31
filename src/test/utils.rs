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

use crate::mock_command::*;
use fs::File;
use fs_err as fs;
use std::collections::HashMap;
use std::env;
use std::ffi::OsString;
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};

use std::sync::{Arc, Mutex};
use tempfile::TempDir;

use crate::errors::*;
use crate::jobserver::Client;

/// Return a `Vec` with each listed entry converted to an owned `String`.
macro_rules! stringvec {
    ( $( $x:expr ),* ) => {
        vec![$( $x.to_owned(), )*]
    };
}

/// Return a `Vec` with each listed entry converted to an owned `OsString`.
macro_rules! ovec {
    ( $( $x:expr ),* ) => {
        vec![$( ::std::ffi::OsString::from($x), )*]
    };
}

/// Return a `Vec` with each listed entry converted to an owned `PathBuf`.
macro_rules! pathvec {
    ( $( $x:expr ),* ) => {
        vec![$( ::std::path::PathBuf::from($x), )*]
    };
}

/// Assert that `left != right`.
macro_rules! assert_neq {
    ($left:expr , $right:expr) => {{
        match (&($left), &($right)) {
            (left_val, right_val) => {
                if !(*left_val != *right_val) {
                    panic!(
                        "assertion failed: `(left != right)` \
                         (left: `{:?}`, right: `{:?}`)",
                        left_val, right_val
                    )
                }
            }
        }
    }};
}

/// Assert that `map` contains all of the (`key`, `val`) pairs specified and only those keys.
macro_rules! assert_map_contains {
    ( $map:expr , $( ($key:expr, $val:expr) ),* ) => {
        let mut nelems = 0;
        $(
            nelems += 1;
            match $map.get(&$key) {
                Some(&ref v) =>
                    assert_eq!($val, *v, "{} key `{:?}` doesn't match expected! (expected `{:?}` != actual `{:?}`)", stringify!($map), $key, $val, v),
                None => panic!("{} missing key `{:?}`", stringify!($map), $key),
            }
         )*
        assert_eq!(nelems, $map.len(), "{} contains {} elements, expected {}", stringify!($map), $map.len(), nelems);
    }
}

pub fn new_creator() -> Arc<Mutex<MockCommandCreator>> {
    let client = Client::new();
    Arc::new(Mutex::new(MockCommandCreator::new(&client)))
}

pub fn next_command(creator: &Arc<Mutex<MockCommandCreator>>, child: Result<MockChild>) {
    creator.lock().unwrap().next_command_spawns(child);
}

/// Queue the answers to the two probes gcc/clang detection makes to identify the
/// assembler, in the order they are run: its version, then where it lives.
pub fn next_assembler(creator: &Arc<Mutex<MockCommandCreator>>, version: &str, path: &str) {
    for (probe, output) in [("-Wa,--version", version), ("-print-prog-name=as", path)] {
        let output = output.to_owned();
        next_command_calls(creator, move |args| {
            assert!(
                args.iter().any(|arg| arg == probe),
                "{} missing from assembler probe: {:?}",
                probe,
                args
            );
            Ok(MockChild::new(exit_status(0), &output, ""))
        });
    }
}

pub fn next_command_calls<C: Fn(&[OsString]) -> Result<MockChild> + Send + 'static>(
    creator: &Arc<Mutex<MockCommandCreator>>,
    call: C,
) {
    creator.lock().unwrap().next_command_calls(call);
}

pub struct TestFixture {
    /// Temp directory.
    pub tempdir: TempDir,
    /// $PATH
    pub paths: OsString,
    /// Binaries created in $PATH
    pub bins: Vec<PathBuf>,
}

pub const SUBDIRS: &[&str] = &["a", "b", "c"];
pub const BIN_NAME: &str = "bin";

pub fn create_file<F>(dir: &Path, path: &str, fill_contents: F) -> io::Result<PathBuf>
where
    F: FnOnce(File) -> io::Result<()>,
{
    let b = dir.join(path);
    let parent = b.parent().unwrap();
    fs::create_dir_all(parent)?;
    let f = fs::File::create(&b)?;
    fill_contents(f)?;
    b.canonicalize()
}

pub fn touch(dir: &Path, path: &str) -> io::Result<PathBuf> {
    create_file(dir, path, |_f| Ok(()))
}

#[cfg(unix)]
pub fn mk_bin_contents<F: FnOnce(File) -> io::Result<()>>(
    dir: &Path,
    path: &str,
    fill_contents: F,
) -> io::Result<PathBuf> {
    use fs_err::os::unix::fs::OpenOptionsExt;
    let bin = dir.join(path);
    let parent = bin.parent().unwrap();
    fs::create_dir_all(parent)?;
    #[allow(clippy::unnecessary_cast)]
    let f = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .mode(0o666 | (libc::S_IXUSR as u32))
        .open(&bin)?;
    fill_contents(f)?;
    bin.canonicalize()
}

#[cfg(unix)]
pub fn mk_bin(dir: &Path, path: &str) -> io::Result<PathBuf> {
    mk_bin_contents(dir, path, |_f| Ok(()))
}

#[cfg(not(unix))]
#[allow(dead_code)]
pub fn mk_bin_contents<F: FnOnce(File) -> io::Result<()>>(
    dir: &Path,
    path: &str,
    contents: F,
) -> io::Result<PathBuf> {
    create_file(
        dir,
        Path::new(path)
            .with_extension(env::consts::EXE_EXTENSION)
            .to_str()
            .unwrap(),
        contents,
    )
}

#[cfg(not(unix))]
pub fn mk_bin(dir: &Path, path: &str) -> io::Result<PathBuf> {
    touch(
        dir,
        Path::new(path)
            .with_extension(env::consts::EXE_EXTENSION)
            .to_str()
            .unwrap(),
    )
}

impl TestFixture {
    pub fn new() -> TestFixture {
        let tempdir = tempfile::Builder::new()
            .prefix("sccache_test")
            .tempdir()
            .unwrap();
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true);
        let mut paths = vec![];
        let mut bins = vec![];
        for d in SUBDIRS.iter() {
            let p = tempdir.path().join(d);
            builder.create(&p).unwrap();
            bins.push(mk_bin(&p, BIN_NAME).unwrap());
            paths.push(p);
        }
        TestFixture {
            tempdir,
            paths: env::join_paths(paths).unwrap(),
            bins,
        }
    }

    #[allow(dead_code)]
    pub fn touch(&self, path: &str) -> io::Result<PathBuf> {
        touch(self.tempdir.path(), path)
    }

    #[allow(dead_code)]
    pub fn mk_bin(&self, path: &str) -> io::Result<PathBuf> {
        mk_bin(self.tempdir.path(), path)
    }
}

/// A pipe of the test that stands for the jobserver of a build: it holds
/// one byte for each free token.
#[cfg(unix)]
pub struct TestPool {
    read: std::io::PipeReader,
    write: Option<std::io::PipeWriter>,
    /// `(dev, ino)` of the read end and of the write end (the same on Linux).
    ends: [(u64, u64); 2],
}

#[cfg(unix)]
impl TestPool {
    pub fn new(tokens: usize) -> TestPool {
        use std::io::Write;
        use std::os::fd::AsFd;
        let (read, mut write) = std::io::pipe().unwrap();
        write.write_all(&vec![b'|'; tokens]).unwrap();
        let ends = [pipe_identity(read.as_fd()), pipe_identity(write.as_fd())];
        TestPool {
            read,
            write: Some(write),
            ends,
        }
    }

    fn write(&self) -> &std::io::PipeWriter {
        self.write
            .as_ref()
            .expect("the write end of the test is open")
    }

    /// Closes the write end of the test.
    pub fn close_write(&mut self) {
        self.write = None;
    }

    /// Takes `tokens` tokens; they must be there.
    pub fn take(&mut self, tokens: usize) {
        use std::io::Read;
        assert!(self.available() >= tokens);
        self.read.read_exact(&mut vec![0; tokens]).unwrap();
    }

    /// Whether a read gives the end of the pipe now: the pipe is empty and no
    /// write end is open. It does not wait.
    pub fn at_end_now(&self) -> bool {
        use std::os::fd::AsRawFd;
        let mut poll = libc::pollfd {
            fd: self.read.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `poll` writes `revents` of the one `pollfd`.
        let ready = unsafe { libc::poll(&mut poll, 1, 0) };
        assert!(ready >= 0, "{}", io::Error::last_os_error());
        self.available() == 0 && poll.revents & (libc::POLLIN | libc::POLLHUP) != 0
    }

    /// New copies of the two ends, read end first, as the client of a build
    /// has them.
    pub fn fds(&self) -> [std::os::fd::OwnedFd; 2] {
        [
            self.read.try_clone().unwrap().into(),
            self.write().try_clone().unwrap().into(),
        ]
    }

    /// The descriptors of the two ends of the test, read end first.
    pub fn raw_fds(&self) -> [std::os::fd::RawFd; 2] {
        use std::os::fd::AsRawFd;
        [self.read.as_raw_fd(), self.write().as_raw_fd()]
    }

    /// How many tokens the pool has now. It takes none.
    pub fn available(&self) -> usize {
        use std::os::fd::AsRawFd;
        let mut len: libc::c_int = 0;
        // SAFETY: `FIONREAD` writes one `c_int`.
        let done = unsafe { libc::ioctl(self.read.as_raw_fd(), libc::FIONREAD, &mut len) };
        assert_eq!(done, 0, "{}", io::Error::last_os_error());
        len as usize
    }

    /// `(dev, ino)` of the read end of the pipe.
    pub fn identity(&self) -> (u64, u64) {
        use std::os::fd::AsFd;
        pipe_identity(self.read.as_fd())
    }

    /// `(dev, ino)` of the write end of the pipe. On macOS each end of a pipe
    /// has its own `ino`.
    pub fn write_identity(&self) -> (u64, u64) {
        use std::os::fd::AsFd;
        pipe_identity(self.write().as_fd())
    }

    /// Closes the write end of the test, takes `tokens` tokens and expects
    /// the end of the pipe: no other copy of the write end is open. A copy
    /// that stays open fails the test after 30 s. Then no descriptor of this
    /// process is an end of the pipe any more, also no copy of the read end,
    /// which the end of the pipe cannot show (see [`copies_of`]).
    pub fn assert_closed(self, tokens: usize) {
        use std::io::Read;
        let TestPool {
            mut read,
            write,
            ends,
        } = self;
        drop(write);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut taken = vec![0; tokens];
            let got = read
                .read_exact(&mut taken)
                .and_then(|()| read.read(&mut [0; 1]));
            drop(read);
            drop(tx.send(got));
        });
        match rx.recv_timeout(std::time::Duration::from_secs(30)) {
            Ok(Ok(0)) => {}
            Ok(Ok(_)) => panic!("the pool has more than {tokens} tokens"),
            Ok(Err(e)) => panic!("the pool has not {tokens} tokens: {e}"),
            Err(_) => panic!("a copy of the write end of the pool is open after 30 s"),
        }
        // The thread closed the read end of the test before it sent.
        let limit = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let open = copies_of(&ends);
            if open.is_empty() {
                return;
            }
            assert!(
                std::time::Instant::now() < limit,
                "descriptors {open:?} of this process are an end of the pool after 10 s"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }
}

/// The open descriptors of this process whose file has one of the
/// identities `ends` (`(dev, ino)`, see [`pipe_identity`]). Each test pipe
/// has its own identities, so the descriptors of tests that run at the same
/// time in other threads do not count.
#[cfg(unix)]
pub fn copies_of(ends: &[(u64, u64)]) -> Vec<std::os::fd::RawFd> {
    let folder = if cfg!(any(target_os = "linux", target_os = "android")) {
        "/proc/self/fd"
    } else {
        "/dev/fd"
    };
    let mut found = vec![];
    for entry in std::fs::read_dir(folder).unwrap() {
        let name = entry.unwrap().file_name();
        let Some(fd) = name.to_str().and_then(|n| n.parse().ok()) else {
            continue;
        };
        let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `fstat` only writes the `stat`, and only when it returns
        // 0. A descriptor that closed meanwhile fails with `EBADF`.
        if unsafe { libc::fstat(fd, stat.as_mut_ptr()) } != 0 {
            continue;
        }
        // SAFETY: `fstat` returned 0.
        let stat = unsafe { stat.assume_init() };
        // The types of the two fields differ between systems.
        #[allow(clippy::unnecessary_cast)]
        let identity = (stat.st_dev as u64, stat.st_ino as u64);
        if ends.contains(&identity) {
            found.push(fd);
        }
    }
    found
}

/// `(dev, ino)` of the file of `fd`.
#[cfg(unix)]
pub fn pipe_identity(fd: std::os::fd::BorrowedFd<'_>) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    let file = std::fs::File::from(fd.try_clone_to_owned().unwrap());
    let data = file.metadata().unwrap();
    (data.dev(), data.ino())
}

pub fn single_threaded_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .worker_threads(1)
        .build()
        .unwrap()
}

/// An add on trait, to allow calling `.wait()` for `futures::Future`
/// as it was possible for `futures` at `0.1`.
///
/// Intended for test only!
pub(crate) trait Waiter<R> {
    fn wait(self) -> R;
}

impl<T, O> Waiter<O> for T
where
    T: Future<Output = O>,
{
    fn wait(self) -> O {
        let rt = single_threaded_runtime();
        rt.block_on(self)
    }
}

#[test]
fn test_map_contains_ok() {
    let mut m = HashMap::new();
    m.insert("a", 1);
    m.insert("b", 2);
    assert_map_contains!(m, ("a", 1), ("b", 2));
}

#[test]
#[should_panic]
fn test_map_contains_extra_key() {
    let mut m = HashMap::new();
    m.insert("a", 1);
    m.insert("b", 2);
    assert_map_contains!(m, ("a", 1));
}

#[test]
#[should_panic]
fn test_map_contains_missing_key() {
    let mut m = HashMap::new();
    m.insert("a", 1);
    assert_map_contains!(m, ("a", 1), ("b", 2));
}

#[test]
#[should_panic]
fn test_map_contains_wrong_value() {
    let mut m = HashMap::new();
    m.insert("a", 1);
    m.insert("b", 3);
    assert_map_contains!(m, ("a", 1), ("b", 2));
}
