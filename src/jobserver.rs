use std::io;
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
// Ideally, the sccache client would give a handle to the jobserver it has
// access to, so that the rust compiler would "just" use the jobserver it
// would have used if it had run without sccache, but that adds some extra
// complexity, and requires to use Unix domain sockets.
// What we do instead is to use our own jobserver: a pool with one token for
// each CPU. Each child that the server spawns takes one token of that pool
// first, so the pool limits how many children run at once.
// A compiler that takes a jobserver (rustc) does not get that pool. It gets a
// jobserver of its own that holds no free token, so it runs on the one
// implicit job that each jobserver client has. The build that sent the
// compile already caps how many compiles run at once: cargo or make with -j N
// runs at most N wrappers, and each wrapper is one compile. So one job for
// each compile keeps each build within its -j, also when several builds with
// a different -j use one server. The build does not tell us its -j: cargo
// gives the wrapper `-j --jobserver-auth=R,W` with no number. When each rustc
// got the pool, each rustc could take up to one token for each CPU, so the
// -j of the build did not limit the CPU of the compiles of the server.
// The cost: a crate that compiles when no other compile runs does not use the
// free jobs of the build for parallel code generation. So a cold build can
// take a little more wall time, and the rebuild of one large crate after an
// edit can take more.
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
        })
    }

    pub fn new_num(num: usize) -> Client {
        let pool = Pool::new(num).expect("failed to create jobserver");
        Client {
            fifo: None,
            current: Some(Arc::new(watch::Sender::new(Arc::new(pool)))),
            slots: Some(Arc::new(Semaphore::new(num))),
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
    /// is a new jobserver that holds no free token, so the child runs on its
    /// one implicit job; it lives as long as this `Acquired`, so as long as
    /// the child. With the build's own jobserver (see
    /// [`Client::from_env_fifo`]), it is that jobserver.
    pub fn configure(&mut self, cmd: &mut Command) -> Result<()> {
        if self.pool.is_some() {
            let compile = jobserver::Client::new(0)?;
            compile.configure(cmd);
            self._compile = Some(compile);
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

/// Whether the jobserver in our environment, as `jobserver::Client::from_env`
/// would pick it, is opened by path.
fn env_names_fifo() -> bool {
    ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"]
        .iter()
        .find_map(std::env::var_os)
        .is_some_and(|flags| flags.to_str().is_some_and(names_fifo))
}

fn names_fifo(flags: &str) -> bool {
    flags
        .split_ascii_whitespace()
        .any(|arg| arg.starts_with("--jobserver-auth=fifo:"))
}

#[cfg(test)]
mod test {
    use super::{Client, names_fifo};

    #[test]
    fn fifo_jobserver_flags() {
        assert!(names_fifo("-j8 --jobserver-auth=fifo:/tmp/GMfifo1234"));
        assert!(names_fifo(" -j --jobserver-auth=fifo:/dev/steve"));
        assert!(!names_fifo("-j8 --jobserver-fds=3,4 --jobserver-auth=3,4"));
        assert!(!names_fifo("-j8"));
        assert!(!names_fifo(""));
    }

    #[test]
    fn private_pool_is_not_fifo() {
        assert!(!Client::new_num(1).is_fifo());
    }
}
