//! A hook that the program that links sccache gives to the client.
//!
//! The client calls it for each compile, before it connects to the server, so the server, the
//! client-side mode and the local fallback all see the changed command line. The hook can add
//! arguments and change the environment of the compile, for example to set the basedirs of one
//! compile. It holds no policy of sccache itself.
//!
//! An implementation must not fail and must not panic: no fault of the hook may stop a build.
//! When it cannot decide, it leaves the compile as it is.

use std::ffi::{OsStr, OsString};
use std::path::Path;

/// Changes one compile before the client sends it.
pub trait CompileHook: Send + Sync {
    /// `exe` is the compiler as written, `cmdline` its arguments, `env_vars` the environment of
    /// the compile, and `cwd` the folder of the compile.
    fn before_compile(
        &self,
        exe: &OsStr,
        cmdline: &mut Vec<OsString>,
        env_vars: &mut Vec<(OsString, OsString)>,
        cwd: &Path,
    );
}

/// The hook that changes nothing.
pub struct NoHook;

impl CompileHook for NoHook {
    fn before_compile(
        &self,
        _exe: &OsStr,
        _cmdline: &mut Vec<OsString>,
        _env_vars: &mut Vec<(OsString, OsString)>,
        _cwd: &Path,
    ) {
    }
}
