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

//! Traits and types for mocking process execution.
//!
//! This module provides a set of traits and types that can be used
//! to write code that expects to execute processes using `std::process::Command`
//! in a way that can be mocked for tests.
//!
//! Instead of using `Command::new()`, make your code generic using
//! `CommandCreator` as a trait bound, and use its `new_command` method.
//! `new_command` returns an object implementing `CommandChild`, which
//! mirrors the methods of `Command`.
//!
//! For production use, you can then instantiate your code with
//! `ProcessCommandCreator`, which simply returns `Command::new()` from
//! its `new_command` method.
//!
//! For testing, you can instantiate your code with `MockCommandCreator`,
//! which creates `MockCommand` objects which in turn spawn `MockChild`
//! objects. You can use `MockCommand::next_command_spawns` to provide
//! the result of `spawn` from the next `MockCommand` that it creates.
//! `MockCommandCreator::new_command` will fail an `assert` if it attempts
//! to create a command and does not have any pending `MockChild` objects
//! to hand out, so your tests must provide enough outputs for all
//! expected process executions in the test.
//!
//! If your code under test needs to spawn processes across threads, you
//! can use `CommandCreatorSync` as a trait bound, which is implemented for
//! `ProcessCommandCreator` (since it has no state), and also for
//! `Arc<Mutex<CommandCreator>>`. `CommandCreatorSync` provides a
//! `new_command_sync` method which your code can call to create new
//! objects implementing `CommandChild` in a thread-safe way. Your tests can
//! then create an `Arc<Mutex<MockCommandCreator>>` and safely provide
//! `MockChild` outputs.

use crate::errors::*;
use crate::jobserver::{Acquired, BuildJobserver, Client};
use async_trait::async_trait;
use std::boxed::Box;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Output, Stdio};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::process::{ChildStderr, ChildStdin, ChildStdout};

/// A trait that provides a subset of the methods of `std::process::Child`.
#[async_trait]
pub trait CommandChild {
    /// The type of the process' standard input.
    type I: AsyncWrite + Unpin + Sync + Send + 'static;
    /// The type of the process' standard output.
    type O: AsyncRead + Unpin + Sync + Send + 'static;
    /// The type of the process' standard error.
    type E: AsyncRead + Unpin + Sync + Send + 'static;

    /// Take the stdin object from the process, if available.
    fn take_stdin(&mut self) -> Option<Self::I>;
    /// Take the stdout object from the process, if available.
    fn take_stdout(&mut self) -> Option<Self::O>;
    /// Take the stderr object from the process, if available.
    fn take_stderr(&mut self) -> Option<Self::E>;
    /// Wait for the process to complete and return its exit status.
    async fn wait(self) -> io::Result<ExitStatus>;
    /// Wait for the process to complete and return its output.
    async fn wait_with_output(self) -> io::Result<Output>;
}

/// A trait that provides a subset of the methods of `std::process::Command`.
#[async_trait]
pub trait RunCommand: fmt::Debug + Send {
    /// The type returned by `spawn`.
    type C: CommandChild + Send + 'static;

    /// Append `arg` to the process commandline.
    fn arg<S: AsRef<OsStr>>(&mut self, arg: S) -> &mut Self;
    /// Append `args` to the process commandline.
    fn args<S: AsRef<OsStr>>(&mut self, args: &[S]) -> &mut Self;
    /// Insert or update an environment variable mapping.
    fn env<K, V>(&mut self, key: K, val: V) -> &mut Self
    where
        K: AsRef<OsStr>,
        V: AsRef<OsStr>;
    /// Add or update multiple environment variable mappings.
    fn envs<I, K, V>(&mut self, vars: I) -> &mut Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>;
    /// Clears the entire environment map for the child process.
    fn env_clear(&mut self) -> &mut Self;
    /// Set the working directory of the process to `dir`.
    fn current_dir<P: AsRef<Path>>(&mut self, dir: P) -> &mut Self;
    /// Set the process' stdin from `cfg`.
    fn stdin(&mut self, cfg: Stdio) -> &mut Self;
    /// Set the process' stdout from `cfg`.
    fn stdout(&mut self, cfg: Stdio) -> &mut Self;
    /// Set the process' stderr from `cfg`.
    fn stderr(&mut self, cfg: Stdio) -> &mut Self;
    /// Give this child a jobserver: the jobserver of the build when the
    /// client sent its descriptors with the compile (see
    /// [`CommandCreatorSync::with_build_jobserver`]) or when the build named
    /// it by path (`fifo:`), else one of its own that holds no free token, so
    /// it runs on one job. The child never gets the server pool.
    ///
    /// Only worth doing for a child that implements the protocol -- in
    /// practice `rustc`, which reads `CARGO_MAKEFLAGS`. It is not free: see
    /// [`AsyncCommand::spawn`] for why sharing costs a `fork` instead of a
    /// `posix_spawn`.
    fn share_jobserver(&mut self) -> &mut Self {
        self
    }
    /// [`share_jobserver`](RunCommand::share_jobserver), but only if our
    /// jobserver is the build's own `fifo:` one, which costs no `pre_exec`
    /// to hand on.
    fn share_jobserver_if_fifo(&mut self) -> &mut Self {
        self
    }
    /// Execute the process and return a process object.
    async fn spawn(&mut self) -> Result<Self::C>;
}

/// A trait that provides a means to create objects implementing `RunCommand`.
///
/// This is provided so that `MockCommandCreator` can have state for testing.
/// For the non-testing scenario, `ProcessCommandCreator` is simply a unit
/// struct with a trivial implementation of this.
pub trait CommandCreator {
    /// The type returned by `new_command`.
    type Cmd: RunCommand;

    /// Create a new instance of this type.
    fn new(client: &Client) -> Self;
    /// Create a new object that implements `RunCommand` that can be used
    /// to create a new process.
    fn new_command<S: AsRef<OsStr>>(&mut self, program: S) -> Self::Cmd;
}

/// A trait for simplifying the normal case while still allowing the mock case requiring mutability.
pub trait CommandCreatorSync: Clone + Send + Sync + 'static {
    type Cmd: RunCommand;

    fn new(client: &Client) -> Self;

    fn new_command_sync<S: AsRef<OsStr>>(&mut self, program: S) -> Self::Cmd;

    /// Create a command that sees exactly `env`, rather than `env` layered
    /// over the server's own environment.
    fn new_command_with_env<S, I, K, V>(&mut self, program: S, env: I) -> Self::Cmd
    where
        S: AsRef<OsStr>,
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        let mut cmd = self.new_command_sync(program);
        cmd.env_clear().envs(env);
        cmd
    }

    /// A creator for one compile whose children that share the jobserver
    /// get `build`, the jobserver of the build that sent the compile. This
    /// default drops it and gives a clone of `self`.
    fn with_build_jobserver(&self, build: Arc<BuildJobserver>) -> Self {
        drop(build);
        self.clone()
    }
}

pub struct Child {
    inner: tokio::process::Child,
    token: Acquired,
}

/// Trivial implementation of `CommandChild` for `std::process::Child`.
#[async_trait]
impl CommandChild for Child {
    type I = ChildStdin;
    type O = ChildStdout;
    type E = ChildStderr;

    fn take_stdin(&mut self) -> Option<ChildStdin> {
        self.inner.stdin.take()
    }
    fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.inner.stdout.take()
    }
    fn take_stderr(&mut self) -> Option<ChildStderr> {
        self.inner.stderr.take()
    }

    async fn wait(self) -> io::Result<ExitStatus> {
        let Child { mut inner, token } = self;
        let ret = inner.wait().await;
        drop(token);
        ret
    }

    async fn wait_with_output(self) -> io::Result<Output> {
        let Child { inner, token } = self;
        let ret = inner.wait_with_output().await;
        drop(token);
        ret
    }
}

pub struct AsyncCommand {
    inner: Option<Command>,
    jobserver: Client,
    share_jobserver: bool,
}

/// Whether the environment set on `cmd` hands it a jobserver opened by path
/// (`--jobserver-auth=fifo:PATH`, as GNU make 4.4+ and Cargo pass on), which,
/// unlike inherited pipe descriptors, any process can reopen.
fn names_fifo_jobserver(cmd: &Command) -> bool {
    // The variables `jobserver::Client::from_env` reads, in its order.
    // `CARGO_MAKEFLAGS` never reaches the server: the client drops it from the
    // environment it sends, so in practice the fifo comes through `MAKEFLAGS`.
    ["CARGO_MAKEFLAGS", "MAKEFLAGS", "MFLAGS"]
        .iter()
        .find_map(|var| {
            cmd.get_envs()
                .find(|(key, _)| key == var)
                .and_then(|(_, value)| value)
        })
        .and_then(OsStr::to_str)
        .is_some_and(crate::jobserver::names_fifo)
}

impl AsyncCommand {
    pub fn new<S: AsRef<OsStr>>(program: S, jobserver: Client) -> AsyncCommand {
        AsyncCommand {
            inner: Some(Command::new(program)),
            jobserver,
            share_jobserver: false,
        }
    }

    fn inner(&mut self) -> &mut Command {
        self.inner.as_mut().expect("can't reuse commands")
    }
}

/// Trivial implementation of `RunCommand` for `std::process::Command`.
#[async_trait]
impl RunCommand for AsyncCommand {
    type C = Child;

    fn arg<S: AsRef<OsStr>>(&mut self, arg: S) -> &mut AsyncCommand {
        self.inner().arg(arg);
        self
    }
    fn args<S: AsRef<OsStr>>(&mut self, args: &[S]) -> &mut AsyncCommand {
        self.inner().args(args);
        self
    }
    fn env<K, V>(&mut self, key: K, val: V) -> &mut AsyncCommand
    where
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        self.inner().env(key, val);
        self
    }
    fn envs<I, K, V>(&mut self, vars: I) -> &mut Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        self.inner().envs(vars);
        self
    }
    fn env_clear(&mut self) -> &mut AsyncCommand {
        self.inner().env_clear();
        self
    }
    fn current_dir<P: AsRef<Path>>(&mut self, dir: P) -> &mut AsyncCommand {
        self.inner().current_dir(dir);
        self
    }

    fn stdin(&mut self, cfg: Stdio) -> &mut AsyncCommand {
        self.inner().stdin(cfg);
        self
    }
    fn stdout(&mut self, cfg: Stdio) -> &mut AsyncCommand {
        self.inner().stdout(cfg);
        self
    }
    fn stderr(&mut self, cfg: Stdio) -> &mut AsyncCommand {
        self.inner().stderr(cfg);
        self
    }
    fn share_jobserver(&mut self) -> &mut AsyncCommand {
        self.share_jobserver = true;
        self
    }
    fn share_jobserver_if_fifo(&mut self) -> &mut AsyncCommand {
        if self.jobserver.is_fifo() {
            self.share_jobserver = true;
        }
        self
    }
    async fn spawn(&mut self) -> Result<Child> {
        let mut inner = self.inner.take().unwrap();
        // The token rate-limits our children.
        let mut token = self.jobserver.acquire().await?;
        // If the build that asked for this compile named its jobserver by
        // path, the child keeps it and opens it the way it would have without
        // sccache, so it stays within that build's (or a system-wide) limit.
        if !(self.share_jobserver && names_fifo_jobserver(&inner)) {
            inner.env_remove("MAKEFLAGS");
            inner.env_remove("MFLAGS");
            inner.env_remove("CARGO_MAKEFLAGS");
            // `configure` registers a `pre_exec` closure to clear `CLOEXEC` on
            // the jobserver's file descriptors, and any `pre_exec` makes `std`
            // fall back from `posix_spawn` to `fork`+`exec`. Almost nothing
            // sccache spawns can use a jobserver -- preprocessors, version
            // probes and C/C++ compilers all ignore it -- so the default is
            // not to share, and the callers that spawn `rustc` ask for it.
            // Such a child gets the jobserver of the build when the client
            // sent it with the compile, else a jobserver of its own with no
            // free token, so it runs on the one job that the build gave to
            // this compile (see `jobserver` and `Acquired::configure`). If
            // that fails, the spawn fails: with the server pool, or with no
            // jobserver at all, rustc would use one thread for each CPU.
            if self.share_jobserver {
                token
                    .configure(&mut inner)
                    .context("failed to create the jobserver of the compiler")?;
            }
        }

        let mut inner = tokio::process::Command::from(inner);
        let child = inner
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("failed to spawn {:?}", inner))?;

        Ok(Child {
            inner: child,
            token,
        })
    }
}

impl fmt::Debug for AsyncCommand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

/// Struct to use `RunCommand` with `std::process::Command`.
#[derive(Clone)]
pub struct ProcessCommandCreator {
    jobserver: Client,
}

/// Trivial implementation of `CommandCreator` for `ProcessCommandCreator`.
impl CommandCreator for ProcessCommandCreator {
    type Cmd = AsyncCommand;

    fn new(client: &Client) -> ProcessCommandCreator {
        ProcessCommandCreator {
            jobserver: client.clone(),
        }
    }

    fn new_command<S: AsRef<OsStr>>(&mut self, program: S) -> AsyncCommand {
        AsyncCommand::new(program, self.jobserver.clone())
    }
}

/// Trivial implementation of `CommandCreatorSync` for `ProcessCommandCreator`.
impl CommandCreatorSync for ProcessCommandCreator {
    type Cmd = AsyncCommand;

    fn new(client: &Client) -> ProcessCommandCreator {
        CommandCreator::new(client)
    }

    fn new_command_sync<S: AsRef<OsStr>>(&mut self, program: S) -> AsyncCommand {
        // This doesn't actually use any mutable state.
        self.new_command(program)
    }

    fn with_build_jobserver(&self, build: Arc<BuildJobserver>) -> ProcessCommandCreator {
        ProcessCommandCreator {
            jobserver: self.jobserver.with_build_jobserver(build),
        }
    }
}

#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;
#[cfg(windows)]
use std::os::windows::process::ExitStatusExt;

#[cfg(unix)]
pub type ExitStatusValue = i32;
#[cfg(windows)]
pub type ExitStatusValue = u32;

#[allow(dead_code)]
pub fn exit_status(v: ExitStatusValue) -> ExitStatus {
    ExitStatus::from_raw(v)
}

/// A struct that mocks `std::process::Child`.
#[allow(dead_code)]
#[derive(Debug)]
pub struct MockChild {
    //TODO: this doesn't work to actually track writes...
    /// A `Cursor` to hand out as stdin.
    pub stdin: Option<io::Cursor<Vec<u8>>>,
    /// A `Cursor` to hand out as stdout.
    pub stdout: Option<io::Cursor<Vec<u8>>>,
    /// A `Cursor` to hand out as stderr.
    pub stderr: Option<io::Cursor<Vec<u8>>>,
    /// The `Result` to be handed out when `wait` is called.
    pub wait_result: Option<io::Result<ExitStatus>>,
}

/// A mocked child process that simply returns stored values for its status and output.
impl MockChild {
    /// Create a `MockChild` that will return the specified `status`, `stdout`, and `stderr` when waited upon.
    #[allow(dead_code)]
    pub fn new<T: AsRef<[u8]>, U: AsRef<[u8]>>(
        status: ExitStatus,
        stdout: T,
        stderr: U,
    ) -> MockChild {
        MockChild {
            stdin: Some(io::Cursor::new(vec![])),
            stdout: Some(io::Cursor::new(stdout.as_ref().to_vec())),
            stderr: Some(io::Cursor::new(stderr.as_ref().to_vec())),
            wait_result: Some(Ok(status)),
        }
    }

    /// Create a `MockChild` that will return the specified `err` when waited upon.
    #[allow(dead_code)]
    pub fn with_error(err: io::Error) -> MockChild {
        MockChild {
            stdin: None,
            stdout: None,
            stderr: None,
            wait_result: Some(Err(err)),
        }
    }
}

#[async_trait]
impl CommandChild for MockChild {
    type I = io::Cursor<Vec<u8>>;
    type O = io::Cursor<Vec<u8>>;
    type E = io::Cursor<Vec<u8>>;

    fn take_stdin(&mut self) -> Option<io::Cursor<Vec<u8>>> {
        self.stdin.take()
    }
    fn take_stdout(&mut self) -> Option<io::Cursor<Vec<u8>>> {
        self.stdout.take()
    }
    fn take_stderr(&mut self) -> Option<io::Cursor<Vec<u8>>> {
        self.stderr.take()
    }

    async fn wait(mut self) -> io::Result<ExitStatus> {
        self.wait_result.take().unwrap()
    }

    async fn wait_with_output(self) -> io::Result<Output> {
        let MockChild {
            stdout,
            stderr,
            wait_result,
            ..
        } = self;

        wait_result.unwrap().map(|status| Output {
            status,
            stdout: stdout.map(|c| c.into_inner()).unwrap_or_else(Vec::new),
            stderr: stderr.map(|c| c.into_inner()).unwrap_or_else(Vec::new),
        })
    }
}

pub enum ChildOrCall {
    Child(Result<MockChild>),
    #[allow(
        dead_code,
        reason = "Read in the async_trait below, but rustc doesn't see it as used"
    )]
    Call(Box<dyn Fn(&MockCommand) -> Result<MockChild> + Send>),
}

impl fmt::Debug for ChildOrCall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            ChildOrCall::Child(ref r) => write!(f, "ChildOrCall::Child({:?}", r),
            ChildOrCall::Call(_) => write!(f, "ChildOrCall::Call(...)"),
        }
    }
}

/// A mocked command that simply returns its `child` from `spawn`.
#[allow(dead_code)]
#[derive(Debug, Default)]
pub struct MockCommand {
    pub child: Option<ChildOrCall>,
    pub args: Vec<OsString>,
    /// Whether the command was cut off from the inherited environment.
    pub env_cleared: bool,
    pub env: Vec<(OsString, OsString)>,
    pub cwd: Option<PathBuf>,
}

impl MockCommand {
    #[allow(dead_code)]
    fn set_env(&mut self, key: &OsStr, val: &OsStr) {
        self.env.retain(|(k, _)| k != key);
        self.env.push((key.to_owned(), val.to_owned()));
    }
}

#[async_trait]
impl RunCommand for MockCommand {
    type C = MockChild;

    fn arg<S: AsRef<OsStr>>(&mut self, arg: S) -> &mut MockCommand {
        self.args.push(arg.as_ref().to_owned());
        self
    }
    fn args<S: AsRef<OsStr>>(&mut self, args: &[S]) -> &mut MockCommand {
        self.args.extend(args.iter().map(|a| a.as_ref().to_owned()));
        self
    }
    fn env<K, V>(&mut self, key: K, val: V) -> &mut MockCommand
    where
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        self.set_env(key.as_ref(), val.as_ref());
        self
    }
    fn envs<I, K, V>(&mut self, vars: I) -> &mut Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        for (key, val) in vars {
            self.set_env(key.as_ref(), val.as_ref());
        }
        self
    }
    fn env_clear(&mut self) -> &mut MockCommand {
        self.env_cleared = true;
        self.env.clear();
        self
    }
    fn current_dir<P: AsRef<Path>>(&mut self, dir: P) -> &mut MockCommand {
        self.cwd = Some(dir.as_ref().to_owned());
        self
    }
    fn stdin(&mut self, _cfg: Stdio) -> &mut MockCommand {
        self
    }
    fn stdout(&mut self, _cfg: Stdio) -> &mut MockCommand {
        self
    }
    fn stderr(&mut self, _cfg: Stdio) -> &mut MockCommand {
        self
    }
    async fn spawn(&mut self) -> Result<MockChild> {
        match self.child.take().unwrap() {
            ChildOrCall::Child(c) => c,
            ChildOrCall::Call(f) => f(self),
        }
    }
}

/// `MockCommandCreator` allows mocking out process creation by providing `MockChild` instances to be used in advance.
#[allow(dead_code)]
pub struct MockCommandCreator {
    /// Data to be used as the return value of `MockCommand::spawn`.
    pub children: Vec<ChildOrCall>,
}

impl MockCommandCreator {
    /// The next `MockCommand` created will return `child` from `RunCommand::spawn`.
    #[allow(dead_code)]
    pub fn next_command_spawns(&mut self, child: Result<MockChild>) {
        self.children.push(ChildOrCall::Child(child));
    }

    /// The next `MockCommand` created will call `call` with the command-line
    /// arguments passed to the command.
    #[allow(dead_code)]
    pub fn next_command_calls<C>(&mut self, call: C)
    where
        C: Fn(&[OsString]) -> Result<MockChild> + Send + 'static,
    {
        self.next_command_inspects(move |cmd| call(&cmd.args));
    }

    /// Like `next_command_calls`, but `call` sees the whole command, including
    /// its environment and working directory.
    #[allow(dead_code)]
    pub fn next_command_inspects<C>(&mut self, call: C)
    where
        C: Fn(&MockCommand) -> Result<MockChild> + Send + 'static,
    {
        self.children.push(ChildOrCall::Call(Box::new(call)));
    }
}

impl CommandCreator for MockCommandCreator {
    type Cmd = MockCommand;

    fn new(_client: &Client) -> MockCommandCreator {
        MockCommandCreator {
            children: Vec::new(),
        }
    }

    fn new_command<S: AsRef<OsStr>>(&mut self, _program: S) -> MockCommand {
        assert!(
            !self.children.is_empty(),
            "Too many calls to MockCommandCreator::new_command, or not enough to MockCommandCreator::new_command_spawns!"
        );
        //TODO: assert value of program
        MockCommand {
            child: Some(self.children.remove(0)),
            ..Default::default()
        }
    }
}

/// To simplify life for using a `CommandCreator` across multiple threads.
impl<T: CommandCreator + 'static + Send> CommandCreatorSync for Arc<Mutex<T>> {
    type Cmd = T::Cmd;

    fn new(client: &Client) -> Arc<Mutex<T>> {
        Arc::new(Mutex::new(T::new(client)))
    }

    fn new_command_sync<S: AsRef<OsStr>>(&mut self, program: S) -> T::Cmd {
        self.lock().unwrap().new_command(program)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::jobserver::Client;
    use crate::test::utils::*;
    use std::ffi::OsStr;
    use std::io;
    use std::process::{ExitStatus, Output};
    use std::sync::{Arc, Mutex};
    use std::thread;

    fn spawn_command<T: CommandCreator, S: AsRef<OsStr>>(
        creator: &mut T,
        program: S,
    ) -> Result<<<T as CommandCreator>::Cmd as RunCommand>::C> {
        creator.new_command(program).spawn().wait()
    }

    fn spawn_wait_command<T: CommandCreator, S: AsRef<OsStr>>(
        creator: &mut T,
        program: S,
    ) -> Result<ExitStatus> {
        Ok(spawn_command(creator, program)?.wait().wait()?)
    }

    fn spawn_output_command<T: CommandCreator, S: AsRef<OsStr>>(
        creator: &mut T,
        program: S,
    ) -> Result<Output> {
        Ok(spawn_command(creator, program)?.wait_with_output().wait()?)
    }

    fn spawn_on_thread<T: CommandCreatorSync + Send + 'static>(
        mut t: T,
        really: bool,
    ) -> ExitStatus {
        thread::spawn(move || {
            if really {
                t.new_command_sync("foo")
                    .spawn()
                    .wait()
                    .unwrap()
                    .wait()
                    .wait()
                    .unwrap()
            } else {
                exit_status(1)
            }
        })
        .join()
        .unwrap()
    }

    #[test]
    fn test_mock_command_wait() {
        let client = Client::new_num(1);
        let mut creator = MockCommandCreator::new(&client);
        creator.next_command_spawns(Ok(MockChild::new(exit_status(0), "hello", "error")));
        assert_eq!(
            0,
            spawn_wait_command(&mut creator, "foo")
                .unwrap()
                .code()
                .unwrap()
        );
    }

    #[test]
    #[should_panic]
    fn test_unexpected_new_command() {
        // If next_command_spawns hasn't been called enough times,
        // new_command should panic.
        let client = Client::new_num(1);
        let mut creator = MockCommandCreator::new(&client);
        creator.new_command("foo").spawn().wait().unwrap();
    }

    #[test]
    fn test_mock_command_output() {
        let client = Client::new_num(1);
        let mut creator = MockCommandCreator::new(&client);
        creator.next_command_spawns(Ok(MockChild::new(exit_status(0), "hello", "error")));
        let output = spawn_output_command(&mut creator, "foo").unwrap();
        assert_eq!(0, output.status.code().unwrap());
        assert_eq!(b"hello".to_vec(), output.stdout);
        assert_eq!(b"error".to_vec(), output.stderr);
    }

    #[test]
    fn test_mock_command_calls() {
        let client = Client::new_num(1);
        let mut creator = MockCommandCreator::new(&client);
        creator.next_command_calls(|_| Ok(MockChild::new(exit_status(0), "hello", "error")));
        let output = spawn_output_command(&mut creator, "foo").unwrap();
        assert_eq!(0, output.status.code().unwrap());
        assert_eq!(b"hello".to_vec(), output.stdout);
        assert_eq!(b"error".to_vec(), output.stderr);
    }

    #[test]
    fn test_mock_spawn_error() {
        let client = Client::new_num(1);
        let mut creator = MockCommandCreator::new(&client);
        creator.next_command_spawns(Err(anyhow!("error")));
        let e = spawn_command(&mut creator, "foo").err().unwrap();
        assert_eq!("error", e.to_string());
    }

    #[test]
    fn test_mock_wait_error() {
        let client = Client::new_num(1);
        let mut creator = MockCommandCreator::new(&client);
        creator.next_command_spawns(Ok(MockChild::with_error(io::Error::other("error"))));
        let e = spawn_wait_command(&mut creator, "foo").err().unwrap();
        assert_eq!("error", e.to_string());
    }

    #[test]
    fn test_mock_command_sync() {
        let client = Client::new_num(1);
        let creator = Arc::new(Mutex::new(MockCommandCreator::new(&client)));
        next_command(
            &creator,
            Ok(MockChild::new(exit_status(0), "hello", "error")),
        );
        assert_eq!(exit_status(0), spawn_on_thread(creator, true));
    }

    #[test]
    fn test_new_command_with_env_mock() {
        let client = Client::new_num(1);
        let mut creator = Arc::new(Mutex::new(MockCommandCreator::new(&client)));
        next_command(&creator, Ok(MockChild::new(exit_status(0), "", "")));
        let env = vec![
            (OsString::from("A"), OsString::from("1")),
            (OsString::from("B"), OsString::from("2")),
        ];
        let mut cmd = creator.new_command_with_env("foo", env.iter().cloned());
        assert!(cmd.env_cleared);
        assert_eq!(cmd.env, env);

        cmd.env("A", "3");
        assert_eq!(
            cmd.env,
            vec![
                (OsString::from("B"), OsString::from("2")),
                (OsString::from("A"), OsString::from("3")),
            ]
        );
    }

    /// The jobserver reaches a child through `CARGO_MAKEFLAGS`, so reading it
    /// back out of the child is what "did the child get the jobserver?" means.
    #[cfg(unix)]
    fn child_sees_cargo_makeflags(share: bool) -> bool {
        let client = Client::new_num(1);
        let mut creator = <ProcessCommandCreator as CommandCreator>::new(&client);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let mut cmd = creator.new_command("/bin/sh");
        cmd.args(&["-c", "printf %s \"$CARGO_MAKEFLAGS\""]);
        if share {
            cmd.share_jobserver();
        }
        let output: std::process::Output = runtime
            .block_on(async { crate::util::run_input_output(cmd, None).await })
            .unwrap();
        !output.stdout.is_empty()
    }

    #[test]
    #[cfg(unix)]
    fn jobserver_is_withheld_by_default() {
        assert!(
            !child_sees_cargo_makeflags(false),
            "a child should not inherit the jobserver unless it asks"
        );
    }

    #[test]
    #[cfg(unix)]
    fn share_jobserver_hands_it_over() {
        assert!(
            child_sees_cargo_makeflags(true),
            "share_jobserver() should give the child CARGO_MAKEFLAGS"
        );
    }

    /// `(CARGO_MAKEFLAGS, MAKEFLAGS)` as the child sees them, when the
    /// compile's own environment (as the server sets it from the client's)
    /// has `var` set to `flags`.
    #[cfg(unix)]
    fn child_makeflags_given(var: &str, flags: &str, share: bool) -> (String, String) {
        let client = Client::new_num(1);
        let mut creator = <ProcessCommandCreator as CommandCreator>::new(&client);
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let mut cmd = creator.new_command("/bin/sh");
        cmd.args(&["-c", "printf '%s\\n%s' \"$CARGO_MAKEFLAGS\" \"$MAKEFLAGS\""])
            .env_clear()
            .env(var, flags);
        if share {
            cmd.share_jobserver();
        }
        let output: std::process::Output = runtime
            .block_on(async { crate::util::run_input_output(cmd, None).await })
            .unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        let (cargo_makeflags, makeflags) = stdout.split_once('\n').unwrap();
        (cargo_makeflags.to_owned(), makeflags.to_owned())
    }

    #[test]
    #[cfg(unix)]
    fn share_jobserver_keeps_a_fifo_jobserver() {
        let flags = "-j8 --jobserver-auth=fifo:/tmp/GMfifo1234";
        // The client strips `CARGO_MAKEFLAGS`, so the fifo normally arrives
        // through `MAKEFLAGS`; both are honoured.
        assert_eq!(
            child_makeflags_given("MAKEFLAGS", flags, true),
            (String::new(), flags.to_owned())
        );
        assert_eq!(
            child_makeflags_given("CARGO_MAKEFLAGS", flags, true),
            (flags.to_owned(), String::new())
        );
        for var in ["MAKEFLAGS", "CARGO_MAKEFLAGS"] {
            assert_eq!(
                child_makeflags_given(var, flags, false),
                (String::new(), String::new()),
                "a child that doesn't ask for a jobserver still gets none"
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn share_jobserver_replaces_an_inherited_pipe_jobserver() {
        let flags = "-j8 --jobserver-fds=1000,1001 --jobserver-auth=1000,1001";
        for var in ["MAKEFLAGS", "CARGO_MAKEFLAGS"] {
            let (cargo_makeflags, makeflags) = child_makeflags_given(var, flags, true);
            assert_eq!(makeflags, "", "the inherited MAKEFLAGS is dropped");
            let auth = cargo_makeflags
                .split_ascii_whitespace()
                .find_map(|arg| arg.strip_prefix("--jobserver-auth="))
                .unwrap_or_else(|| panic!("no --jobserver-auth in {cargo_makeflags:?}"));
            assert_ne!(auth, "1000,1001", "the child gets our jobserver instead");
        }
    }

    /// The `--jobserver-auth=` value in `flags`.
    #[cfg(unix)]
    fn auth_of(flags: &str) -> String {
        flags
            .split_ascii_whitespace()
            .find_map(|arg| arg.strip_prefix("--jobserver-auth="))
            .unwrap_or_else(|| panic!("no --jobserver-auth in {flags:?}"))
            .to_owned()
    }

    /// The `--jobserver-auth=` value that `client` gives to a child.
    #[cfg(unix)]
    fn jobserver_auth(client: &jobserver::Client) -> String {
        let mut cmd = Command::new("true");
        client.configure(&mut cmd);
        let flags = cmd
            .get_envs()
            .find(|(key, _)| *key == "CARGO_MAKEFLAGS")
            .and_then(|(_, value)| value)
            .and_then(OsStr::to_str)
            .expect("configure sets CARGO_MAKEFLAGS")
            .to_owned();
        auth_of(&flags)
    }

    /// A compile that shares the jobserver gets one of its own with no free
    /// token, so it runs on the one job that the build gave to it. It never
    /// gets the server pool, which has a token for each CPU.
    #[test]
    #[cfg(unix)]
    fn shared_jobserver_has_no_free_token() {
        use tokio::io::{AsyncBufReadExt, BufReader};
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let timeout = std::time::Duration::from_secs(10);
            let client = Client::new_num(4);
            let mut creator = <ProcessCommandCreator as CommandCreator>::new(&client);
            let mut cmd = creator.new_command("/bin/sh");
            cmd.args(&["-c", "printf '%s\\n' \"$CARGO_MAKEFLAGS\"; read -r line"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped());
            cmd.share_jobserver();
            let mut child = cmd.spawn().await.unwrap();
            let stdin = child.take_stdin().unwrap();
            let mut stdout = BufReader::new(child.take_stdout().unwrap());
            let mut line = String::new();
            tokio::time::timeout(timeout, stdout.read_line(&mut line))
                .await
                .expect("the child wrote nothing")
                .unwrap();
            let auth = auth_of(line.trim_end());
            assert_ne!(
                auth,
                jobserver_auth(&client.pool_jobserver()),
                "the child got the server pool"
            );
            let own = child
                .token
                .jobserver_of_child()
                .expect("the child got no jobserver");
            assert_eq!(
                auth,
                jobserver_auth(own),
                "the child got an other jobserver"
            );
            // `available` counts the tokens in the pipe and takes none.
            assert_eq!(
                own.available().unwrap(),
                0,
                "the jobserver of the child has a free token"
            );
            let three = async {
                (
                    client.acquire().await,
                    client.acquire().await,
                    client.acquire().await,
                )
            };
            let (a, b, c) = tokio::time::timeout(timeout, three)
                .await
                .expect("the server pool does not give the 3 tokens that are free");
            drop((a.unwrap(), b.unwrap(), c.unwrap()));
            drop(stdin);
            tokio::time::timeout(timeout, child.wait())
                .await
                .expect("the child did not stop")
                .unwrap();
            let all = async {
                (
                    client.acquire().await,
                    client.acquire().await,
                    client.acquire().await,
                    client.acquire().await,
                )
            };
            let (a, b, c, d) = tokio::time::timeout(timeout, all)
                .await
                .expect("the server pool does not give all its tokens");
            drop((a.unwrap(), b.unwrap(), c.unwrap(), d.unwrap()));
        });
    }

    /// A creator for one compile whose children that share the jobserver get
    /// the jobserver of the build `pool`.
    #[cfg(unix)]
    fn creator_with_build_jobserver(client: &Client, pool: &TestPool) -> ProcessCommandCreator {
        let [read, write] = pool.fds();
        let build = Arc::new(BuildJobserver::new(read, write));
        <ProcessCommandCreator as CommandCreatorSync>::new(client).with_build_jobserver(build)
    }

    /// A child that shares the jobserver gets exactly the pool of the build:
    /// it can take all its tokens, and while it holds them the pool shows 0.
    /// The server pool still counts the child as one. When all is dropped,
    /// no copy of the pipe of the build stays open.
    #[test]
    #[cfg(unix)]
    fn build_jobserver_child_gets_the_pool_of_the_build() {
        use tokio::io::{AsyncBufReadExt, BufReader};
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let pool = TestPool::new(3);
        runtime.block_on(async {
            let timeout = std::time::Duration::from_secs(10);
            let client = Client::new_num(4);
            let mut creator = creator_with_build_jobserver(&client, &pool);
            let mut cmd = creator.new_command_sync("/bin/sh");
            // The redirections of dash take only descriptors 0 to 9, so the
            // child opens the ends of the pool through `/dev/fd`.
            let script = "auth=${CARGO_MAKEFLAGS##*--jobserver-auth=}; auth=${auth%% *}; \
                          r=${auth%,*}; w=${auth#*,}; \
                          dd if=/dev/fd/$r bs=1 count=3 >/dev/null 2>&1; \
                          echo taken; read -r line; \
                          printf '|||' >/dev/fd/$w";
            cmd.args(&["-c", script])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped());
            cmd.share_jobserver();
            let mut child = cmd.spawn().await.unwrap();
            drop(cmd);
            let stdin = child.take_stdin().unwrap();
            let mut stdout = BufReader::new(child.take_stdout().unwrap());
            let mut line = String::new();
            tokio::time::timeout(timeout, stdout.read_line(&mut line))
                .await
                .expect("the child wrote nothing")
                .unwrap();
            assert_eq!(line, "taken\n");
            assert_eq!(pool.available(), 0, "the child did not take the 3 tokens");
            let three = async {
                (
                    client.acquire().await,
                    client.acquire().await,
                    client.acquire().await,
                )
            };
            let (a, b, c) = tokio::time::timeout(timeout, three)
                .await
                .expect("the server pool does not give the 3 tokens that are free");
            drop((a.unwrap(), b.unwrap(), c.unwrap()));
            drop(stdin);
            tokio::time::timeout(timeout, child.wait())
                .await
                .expect("the child did not stop")
                .unwrap();
            assert_eq!(
                pool.available(),
                3,
                "the child did not give back the 3 tokens"
            );
            drop(creator);
        });
        pool.assert_closed(3);
    }

    /// A child that is killed keeps the tokens that it took, as with no cache,
    /// and no copy of the pipe of the build stays open.
    #[test]
    #[cfg(unix)]
    fn build_jobserver_closes_when_a_killed_child_ends() {
        use std::os::unix::process::ExitStatusExt;
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let pool = TestPool::new(3);
        runtime.block_on(async {
            let timeout = std::time::Duration::from_secs(10);
            let client = Client::new_num(2);
            let mut creator = creator_with_build_jobserver(&client, &pool);
            let mut cmd = creator.new_command_sync("/bin/sh");
            let script = "auth=${CARGO_MAKEFLAGS##*--jobserver-auth=}; auth=${auth%% *}; \
                          r=${auth%,*}; dd if=/dev/fd/$r bs=1 count=1 >/dev/null 2>&1; \
                          kill -9 $$";
            cmd.args(&["-c", script]);
            cmd.share_jobserver();
            let child = async { cmd.spawn().await.unwrap().wait().await.unwrap() };
            let status = tokio::time::timeout(timeout, child)
                .await
                .expect("the child did not stop");
            assert_eq!(status.signal(), Some(9));
            drop(cmd);
            drop(creator);
        });
        assert_eq!(pool.available(), 2, "the killed child took not one token");
        pool.assert_closed(2);
    }

    #[test]
    fn fifo_jobserver_detection() {
        let names = |vars: &[(&str, &str)]| {
            let mut cmd = Command::new("true");
            cmd.env_clear();
            for (key, value) in vars {
                cmd.env(key, value);
            }
            names_fifo_jobserver(&cmd)
        };
        assert!(names(&[(
            "CARGO_MAKEFLAGS",
            "--jobserver-auth=fifo:/dev/x"
        )]));
        assert!(names(&[("MAKEFLAGS", " -j8 --jobserver-auth=fifo:/dev/x")]));
        assert!(!names(&[("CARGO_MAKEFLAGS", "--jobserver-auth=3,4")]));
        // The last value names the jobserver, as for the pipe that the
        // client sends.
        assert!(!names(&[(
            "MAKEFLAGS",
            "--jobserver-auth=fifo:/dev/x --jobserver-auth=3,4"
        )]));
        assert!(!names(&[]));
        // `CARGO_MAKEFLAGS` wins, as in `jobserver::Client::from_env`.
        assert!(!names(&[
            ("CARGO_MAKEFLAGS", "--jobserver-auth=3,4"),
            ("MAKEFLAGS", "--jobserver-auth=fifo:/dev/x"),
        ]));
    }

    /// A child that shares the jobserver never sees the server pool, so it
    /// cannot take tokens from it, and a child that is killed leaves the
    /// pool whole.
    #[test]
    #[cfg(unix)]
    fn killed_child_leaves_the_pool_whole() {
        use std::os::unix::process::ExitStatusExt;
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let timeout = std::time::Duration::from_secs(10);
            let client = Client::new_num(2);
            let mut creator = <ProcessCommandCreator as CommandCreator>::new(&client);
            let mut cmd = creator.new_command("/bin/sh");
            cmd.args(&["-c", "kill -9 $$"]);
            cmd.share_jobserver();
            let child = async { cmd.spawn().await.unwrap().wait().await.unwrap() };
            let status = tokio::time::timeout(timeout, child)
                .await
                .expect("the child did not stop");
            assert_eq!(status.signal(), Some(9));
            let both = async { (client.acquire().await, client.acquire().await) };
            let (a, b) = tokio::time::timeout(timeout, both)
                .await
                .expect("the server pool does not give all its tokens");
            a.unwrap();
            b.unwrap();
        });
    }
}
