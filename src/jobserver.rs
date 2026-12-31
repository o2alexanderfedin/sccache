use std::io;
#[cfg(unix)]
use std::os::fd::{AsRawFd, BorrowedFd, OwnedFd, RawFd};
use std::process::Command;
use std::sync::Arc;

use futures::StreamExt;
use futures::channel::mpsc;
use futures::channel::oneshot;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};

use crate::errors::*;

// The execution model of sccache is that on the first run it spawns a server
// in the background and detaches it.
// When normally executing the rust compiler from either cargo or make, it
// will use cargo/make's jobserver and limit its resource usage accordingly.
// When executing the rust compiler through the sccache server, that jobserver
// is not available, and spawning as many rustc as there are CPUs can lead to
// a quadratic use of the CPU resources (each rustc spawning as many threads
// as there are CPUs).
// One way around this issue is to inherit the jobserver from cargo or make
// when the sccache server is spawned, but that means that in some cases, the
// cargo or make process can't terminate until the sccache server terminates
// after its idle timeout (which also never happens if SCCACHE_IDLE_TIMEOUT=0).
// Also, if the sccache server ends up shared between multiple runs of
// cargo/make, then which jobserver is used doesn't make sense anymore.
// So the sccache client gives the jobserver of the build to the server: on
// Unix, when its environment names a pipe jobserver (`--jobserver-auth=R,W`,
// as cargo gives it to a rustc wrapper), the client sends the two descriptors
// with the first bytes of its compile request (SCM_RIGHTS on the Unix socket;
// see `net`). The bytes of the request do not change. The server gives them
// to the rustc of that compile (see [`BuildJobserver`]), so that rustc uses
// the jobserver that it would have used without sccache: it gets the free
// jobs of the build, and the -j of the build holds, also when several builds
// use one server. The server cannot make a `jobserver::Client` from
// descriptors, and it never takes a token of the build itself. A client that
// is killed while its compile runs loses to its build the tokens that its
// rustc held, as when cargo's own rustc is killed with no cache.
// The server also has its own jobserver: a pool with one token for each CPU.
// Each child that the server spawns takes one token of that pool first, so
// the pool limits how many children run at once.
// A compiler that takes a jobserver (rustc) does not get that pool. When its
// client sent no jobserver (no pipe jobserver in its environment, a TCP
// connection, Windows, or an older client), it gets a jobserver of its own
// that holds no free token, so it runs on the one implicit job that each
// jobserver client has. The build that sent the compile already caps how many
// compiles run at once: cargo or make with -j N runs at most N wrappers, and
// each wrapper is one compile. So one job for each compile keeps each build
// within its -j. The build does not tell us its -j: cargo gives the wrapper
// `-j --jobserver-auth=R,W` with no number. When each rustc got the pool,
// each rustc could take up to one token for each CPU, so the -j of the build
// did not limit the CPU of the compiles of the server. The cost of one job: a
// crate that compiles when no other compile runs does not use the free jobs
// of the build for parallel code generation.
// A build that names its jobserver by path (`--jobserver-auth=fifo:`) is
// different: any process can open that jobserver, so the compiler gets it,
// as it would without sccache.
// Unfortunately, that doesn't absolve us from having to deal with the original
// jobserver, because make may give us file descriptors to its pipes, and the
// simple fact of keeping them open can block it. That is handled by closing
// every inherited descriptor when the server detaches; see
// `util::close_inherited_fds`.

#[derive(Clone)]
pub struct Client {
    fifo: Option<jobserver::Client>,
    current: Option<Arc<watch::Sender<Arc<Pool>>>>,
    // Caps how many children run at once: one permit for each child, in
    // addition to its pool token.
    slots: Option<Arc<Semaphore>>,
    // The pipe jobserver of the build that sent the compile, which its
    // client sent with the request (see [`BuildJobserver`]).
    build: Option<Arc<BuildJobserver>>,
}

/// The pipe jobserver of a build (`--jobserver-auth=R,W`), as the server
/// received its two descriptors from the client of a compile (SCM_RIGHTS,
/// see `net`). The server can not make a `jobserver::Client` from
/// descriptors: `jobserver` 0.1 makes one only from the environment of the
/// process, which the server must not change for each compile. So this does
/// for a child what `jobserver::Client::configure` does for a pipe. The
/// server never reads or writes the pipe: it takes no token and gives none
/// back. The descriptors close when the last owner drops this value.
pub struct BuildJobserver {
    #[cfg(unix)]
    read: OwnedFd,
    #[cfg(unix)]
    write: OwnedFd,
}

struct Pool {
    // Close the sender before joining a helper waiting for a request.
    tx: mpsc::UnboundedSender<oneshot::Sender<io::Result<jobserver::Acquired>>>,
    helper: jobserver::HelperThread,
    #[cfg(test)]
    inner: jobserver::Client,
}

pub struct Acquired {
    _token: Option<jobserver::Acquired>,
    pool: Option<Arc<Pool>>,
    client: Client,
    // The jobserver of the child; it must stay open while the child runs.
    _compile: Option<jobserver::Client>,
    _slot: Option<OwnedSemaphorePermit>,
}

impl Pool {
    fn new(num: usize) -> Result<Pool> {
        let inner = jobserver::Client::new(num).context("failed to create jobserver")?;
        let (tx, mut rx) = mpsc::unbounded::<oneshot::Sender<_>>();
        let helper = inner
            .clone()
            .into_helper_thread(move |token| {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .build()
                    .unwrap();
                rt.block_on(async {
                    if let Some(sender) = rx.next().await {
                        drop(sender.send(token));
                    }
                });
            })
            .context("failed to spawn jobserver helper thread")?;
        Ok(Pool {
            tx,
            helper,
            #[cfg(test)]
            inner,
        })
    }
}

impl Client {
    pub fn new() -> Client {
        Client::new_num(crate::util::num_cpus())
    }

    /// The jobserver of the build that ran us, if it is one opened by path
    /// (`--jobserver-auth=fifo:PATH`, GNU make 4.4 and later). The problems
    /// above are about inherited pipe descriptors; a path holds nothing of
    /// the build's open, so the client, which lives only as long as one
    /// compile, can use it and hand it on to what it runs. Whoever ran us
    /// already holds a token for this compile, so none is taken per spawn.
    pub fn from_env_fifo() -> Option<Client> {
        if !env_names_fifo() {
            return None;
        }
        // SAFETY: a `fifo:` jobserver is opened by path; no inherited file
        // descriptors are taken over.
        let inner = unsafe { jobserver::Client::from_env() }?;
        Some(Client {
            fifo: Some(inner),
            current: None,
            slots: None,
            build: None,
        })
    }

    pub fn new_num(num: usize) -> Client {
        let pool = Pool::new(num).expect("failed to create jobserver");
        Client {
            fifo: None,
            current: Some(Arc::new(watch::Sender::new(Arc::new(pool)))),
            slots: Some(Arc::new(Semaphore::new(num))),
            build: None,
        }
    }

    /// A clone of this client whose children that share the jobserver get
    /// `build`, the jobserver of the build that sent the compile, instead of
    /// a jobserver of their own with no free token. The server pool still
    /// limits how many children run at once.
    pub fn with_build_jobserver(&self, build: Arc<BuildJobserver>) -> Client {
        Client {
            build: Some(build),
            ..self.clone()
        }
    }

    /// Whether this is the build's own jobserver, opened by path (see
    /// [`Client::from_env_fifo`]), rather than a private pool.
    pub fn is_fifo(&self) -> bool {
        self.fifo.is_some()
    }

    /// Returns a future that represents an acquired jobserver token.
    ///
    /// This should be invoked before any "work" is spawned (for whatever the
    /// definition of "work" is) to ensure that the system is properly
    /// rate-limiting itself.
    pub async fn acquire(&self) -> Result<Acquired> {
        let (Some(current), Some(slots)) = (&self.current, &self.slots) else {
            return Ok(Acquired {
                _token: None,
                pool: None,
                client: self.clone(),
                _compile: None,
                _slot: None,
            });
        };
        let slot = slots
            .clone()
            .acquire_owned()
            .await
            .context("jobserver slots closed")?;
        let mut current = current.subscribe();
        loop {
            let pool = current.borrow_and_update().clone();
            let (mytx, myrx) = oneshot::channel();
            pool.tx.unbounded_send(mytx).unwrap();
            pool.helper.request_token();
            tokio::select! {
                acquired = myrx => {
                    let acquired = acquired
                        .context("jobserver helper panicked")?
                        .context("failed to acquire jobserver token")?;
                    if !Arc::ptr_eq(&pool, &current.borrow()) {
                        continue;
                    }
                    return Ok(Acquired {
                        _token: Some(acquired),
                        pool: Some(pool),
                        client: self.clone(),
                        _compile: None,
                        _slot: Some(slot),
                    });
                }
                // The pool is not replaced now; if it is, ask the new one.
                _ = current.changed() => {}
            }
        }
    }

    /// The jobserver of the current server pool.
    #[cfg(test)]
    pub(crate) fn pool_jobserver(&self) -> jobserver::Client {
        let current = self.current.as_ref().expect("private pool");
        current.borrow().inner.clone()
    }
}

impl Acquired {
    /// Gives `cmd` the jobserver of this compile. With a private pool, that
    /// is the jobserver of the build that the client sent (see
    /// [`Client::with_build_jobserver`]), else a new jobserver that holds no
    /// free token, so the child runs on its one implicit job. Either lives as
    /// long as this `Acquired`, so as long as the child. With the build's own
    /// jobserver opened by path (see [`Client::from_env_fifo`]), it is that
    /// jobserver.
    pub fn configure(&mut self, cmd: &mut Command) -> Result<()> {
        if self.pool.is_some() {
            match &self.client.build {
                #[cfg(unix)]
                Some(build) => build.configure(cmd),
                _ => {
                    let compile = jobserver::Client::new(0)?;
                    compile.configure(cmd);
                    self._compile = Some(compile);
                }
            }
        } else if let Some(fifo) = &self.client.fifo {
            fifo.configure(cmd);
        }
        Ok(())
    }

    /// The jobserver that `configure` gives to the child, if any.
    #[cfg(test)]
    pub(crate) fn jobserver_of_child(&self) -> Option<&jobserver::Client> {
        self._compile.as_ref().or(self.client.fifo.as_ref())
    }
}

#[cfg(unix)]
impl BuildJobserver {
    /// The jobserver of the pipe whose read end is `read` and whose write end
    /// is `write`.
    pub fn new(read: OwnedFd, write: OwnedFd) -> BuildJobserver {
        BuildJobserver { read, write }
    }

    /// Gives `cmd` this jobserver, as `jobserver::Client::configure` does for
    /// a pipe: `CARGO_MAKEFLAGS` names the descriptors of this process, and
    /// the child keeps them open across `exec`.
    pub fn configure(&self, cmd: &mut Command) {
        use std::os::unix::process::CommandExt;
        let read = self.read.as_raw_fd();
        let write = self.write.as_raw_fd();
        cmd.env(
            "CARGO_MAKEFLAGS",
            format!("-j --jobserver-fds={read},{write} --jobserver-auth={read},{write}"),
        );
        // SAFETY: the closure calls only `fcntl`, which is async-signal-safe.
        // The descriptors stay open until the spawn: the `Acquired` of the
        // spawn holds this value.
        unsafe {
            cmd.pre_exec(move || {
                keep_open_on_exec(read)?;
                keep_open_on_exec(write)
            });
        }
    }

    /// The read end of the pipe.
    #[cfg(test)]
    pub(crate) fn read_end(&self) -> BorrowedFd<'_> {
        use std::os::fd::AsFd;
        self.read.as_fd()
    }

    /// The write end of the pipe.
    #[cfg(test)]
    pub(crate) fn write_end(&self) -> BorrowedFd<'_> {
        use std::os::fd::AsFd;
        self.write.as_fd()
    }
}

/// Clears `FD_CLOEXEC` on `fd`.
#[cfg(unix)]
fn keep_open_on_exec(fd: RawFd) -> io::Result<()> {
    // SAFETY: `fcntl` with these commands only reads and sets the descriptor
    // flags.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFD);
        if flags == -1 || libc::fcntl(fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC) == -1 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Whether `fd` is a pipe or a FIFO.
#[cfg(unix)]
pub(crate) fn is_fifo(fd: BorrowedFd<'_>) -> bool {
    let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `fstat` writes the `stat` when it returns 0.
    unsafe {
        libc::fstat(fd.as_raw_fd(), stat.as_mut_ptr()) == 0
            && stat.assume_init().st_mode & libc::S_IFMT == libc::S_IFIFO
    }
}

/// The two descriptors of the pipe jobserver in our environment, read end
/// first, if both are open pipes that this process got from its parent. The
/// variable is the one that `jobserver::Client::from_env` reads. A jobserver
/// opened by path (`fifo:`) is not one: it has its own path (see
/// [`Client::from_env_fifo`]). The client of a compile sends these to the
/// server; it does not own them and never closes them.
#[cfg(unix)]
pub fn pipe_jobserver_of_env() -> Option<[RawFd; 2]> {
    pipe_jobserver_in(jobserver_flags(std::env::var_os)?.to_str()?)
}

/// The descriptors of the pipe jobserver that `flags` names, if both are
/// open pipes with no close-on-exec. The environment can name descriptors
/// that the build closed (GNU make 4.2 and 4.3 close them for a recipe with
/// no `+`), and then a pipe of this process can have their numbers. A
/// descriptor that came across `exec` never has close-on-exec, and Rust and
/// the `jobserver` crate make each descriptor with it, so close-on-exec
/// tells such a pipe from the jobserver of the build.
#[cfg(unix)]
fn pipe_jobserver_in(flags: &str) -> Option<[RawFd; 2]> {
    let fds = pipe_jobserver_auth(flags)?;
    let inherited_pipe = |fd: RawFd| {
        // SAFETY: `F_GETFD` only reads the flags; it fails for a descriptor
        // that is not open. The borrow ends before this returns.
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFD);
            flags != -1 && flags & libc::FD_CLOEXEC == 0 && is_fifo(BorrowedFd::borrow_raw(fd))
        }
    };
    fds.into_iter().all(inherited_pipe).then_some(fds)
}

/// The first of the variables that `jobserver::Client::from_env` reads that
/// `var` gives.
#[cfg(unix)]
fn jobserver_flags(
    var: impl Fn(&'static str) -> Option<std::ffi::OsString>,
) -> Option<std::ffi::OsString> {
    ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"]
        .into_iter()
        .find_map(var)
}

/// The value that names the jobserver in `flags`, with the rule of
/// `jobserver::Client::from_env`: the last `--jobserver-auth=` value, else
/// the last `--jobserver-fds=` value. The client, the server and the
/// `jobserver` crate must all pick the same one.
fn jobserver_auth(flags: &str) -> Option<&str> {
    ["--jobserver-auth=", "--jobserver-fds="]
        .iter()
        .find_map(|name| flags.rsplit_once(name).map(|(_, value)| value))
        .and_then(|value| value.split(' ').next())
}

/// The descriptors `R,W` of the jobserver in `flags` (see
/// [`jobserver_auth`]).
#[cfg(unix)]
fn pipe_jobserver_auth(flags: &str) -> Option<[RawFd; 2]> {
    let (read, write) = jobserver_auth(flags)?.split_once(',')?;
    let fds = [read.parse::<RawFd>().ok()?, write.parse::<RawFd>().ok()?];
    fds.iter().all(|fd| *fd >= 0).then_some(fds)
}

/// Whether the jobserver in our environment, as `jobserver::Client::from_env`
/// would pick it, is opened by path.
fn env_names_fifo() -> bool {
    ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"]
        .iter()
        .find_map(std::env::var_os)
        .is_some_and(|flags| flags.to_str().is_some_and(names_fifo))
}

/// Whether the jobserver in `flags`, as `jobserver::Client::from_env` picks
/// it (see [`jobserver_auth`]), is opened by path (`fifo:PATH`).
pub(crate) fn names_fifo(flags: &str) -> bool {
    jobserver_auth(flags).is_some_and(|value| value.starts_with("fifo:"))
}

#[cfg(test)]
mod test {
    use super::{Client, names_fifo};
    #[cfg(unix)]
    use super::{jobserver_flags, pipe_jobserver_auth, pipe_jobserver_in};

    #[test]
    fn fifo_jobserver_flags() {
        assert!(names_fifo("-j8 --jobserver-auth=fifo:/tmp/GMfifo1234"));
        assert!(names_fifo(" -j --jobserver-auth=fifo:/dev/steve"));
        assert!(!names_fifo("-j8 --jobserver-fds=3,4 --jobserver-auth=3,4"));
        assert!(!names_fifo("-j8"));
        assert!(!names_fifo(""));
        // The last value names the jobserver, as for `pipe_jobserver_auth`
        // and `jobserver::Client::from_env`.
        assert!(!names_fifo("--jobserver-auth=fifo:/x --jobserver-auth=3,4"));
        assert!(names_fifo("--jobserver-auth=3,4 --jobserver-auth=fifo:/x"));
        assert!(names_fifo("--jobserver-fds=fifo:/x"));
        assert!(!names_fifo("--jobserver-auth=3,4 --jobserver-fds=fifo:/x"));
    }

    #[test]
    fn private_pool_is_not_fifo() {
        assert!(!Client::new_num(1).is_fifo());
    }

    /// The pipe jobserver that the client of a compile finds, with the rule of
    /// `jobserver::Client::from_env`.
    #[test]
    #[cfg(unix)]
    fn build_jobserver_env_parse() {
        let auth = pipe_jobserver_auth;
        assert_eq!(
            auth("-j --jobserver-fds=3,4 --jobserver-auth=3,4"),
            Some([3, 4])
        );
        assert_eq!(
            auth("--jobserver-auth=3,4 --jobserver-auth=5,6"),
            Some([5, 6])
        );
        assert_eq!(
            auth("--jobserver-auth=3,4 --jobserver-fds=5,6"),
            Some([3, 4])
        );
        assert_eq!(auth("-j8 --jobserver-fds=7,8"), Some([7, 8]));
        assert_eq!(auth("-j8 --jobserver-fds=7,8 -l4"), Some([7, 8]));
        assert_eq!(auth("--jobserver-auth=fifo:/tmp/GMfifo1234"), None);
        assert_eq!(auth("--jobserver-auth=fifo:/a,b"), None);
        assert_eq!(auth("--jobserver-auth=3,4 --jobserver-auth=fifo:/x"), None);
        assert_eq!(auth("--jobserver-auth=-1,-1"), None);
        assert_eq!(auth("--jobserver-auth=3,-1"), None);
        assert_eq!(auth("--jobserver-auth=3"), None);
        assert_eq!(auth("-j8"), None);
        assert_eq!(auth(""), None);

        let flags = |vars: &[(&str, &str)]| {
            let found = jobserver_flags(|name| {
                vars.iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| value.into())
            });
            found.map(|flags| flags.into_string().unwrap())
        };
        let pipe = ("MFLAGS", "--jobserver-auth=5,6");
        assert_eq!(flags(&[pipe]).as_deref(), Some("--jobserver-auth=5,6"));
        let make = ("MAKEFLAGS", "--jobserver-auth=3,4");
        assert_eq!(
            flags(&[pipe, make]).as_deref(),
            Some("--jobserver-auth=3,4")
        );
        // The first variable that is set wins, also with no jobserver in it.
        let cargo = ("CARGO_MAKEFLAGS", "-j8");
        assert_eq!(flags(&[pipe, make, cargo]).as_deref(), Some("-j8"));
        assert_eq!(flags(&[]), None);
    }

    /// The client sends only descriptors that it got from its parent: those
    /// have no close-on-exec. A pipe of its own, such as the one of the
    /// private pool, can have the numbers that the environment names when
    /// the build closed those; it has close-on-exec, and is not sent.
    #[test]
    #[cfg(unix)]
    fn build_jobserver_env_names_only_inherited_pipes() {
        use std::os::fd::{AsRawFd, OwnedFd, RawFd};
        let set_cloexec = |fd: RawFd, on: bool| {
            // SAFETY: `fcntl` only reads and sets the descriptor flags of a
            // descriptor of this test.
            unsafe {
                let flags = libc::fcntl(fd, libc::F_GETFD);
                let flags = if on {
                    flags | libc::FD_CLOEXEC
                } else {
                    flags & !libc::FD_CLOEXEC
                };
                assert_ne!(libc::fcntl(fd, libc::F_SETFD, flags), -1);
            }
        };
        let (read, write) = std::io::pipe().unwrap();
        let (read, write) = (OwnedFd::from(read), OwnedFd::from(write));
        let fds = [read.as_raw_fd(), write.as_raw_fd()];
        let flags = format!("-j --jobserver-auth={},{}", fds[0], fds[1]);
        assert_eq!(pipe_jobserver_in(&flags), None, "a pipe of this process");
        // As the build gives them: no close-on-exec. Another thread can
        // spawn a child meanwhile, which then keeps a copy until it ends.
        fds.iter().for_each(|fd| set_cloexec(*fd, false));
        assert_eq!(pipe_jobserver_in(&flags), Some(fds), "inherited ends");
        set_cloexec(fds[1], true);
        assert_eq!(pipe_jobserver_in(&flags), None, "one end of this process");
        set_cloexec(fds[0], true);
        let file = tempfile::tempfile().unwrap();
        set_cloexec(file.as_raw_fd(), false);
        let not_pipe = format!("--jobserver-auth={},{}", file.as_raw_fd(), fds[1]);
        assert_eq!(pipe_jobserver_in(&not_pipe), None, "a file");
        drop((read, write));
        assert_eq!(pipe_jobserver_in(&flags), None, "closed descriptors");
    }
}
