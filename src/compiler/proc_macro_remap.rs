//! The path remap of proc macros, when basedirs are set.
//!
//! sccache does not cache a proc macro, so each folder or machine compiles its own. A crate that
//! uses it hashes its output, and that output holds absolute paths, for example of a file that
//! the proc macro includes from its `OUT_DIR`. Then the crate gets another key in each folder,
//! and so does all that depends on it. With `--remap-path-prefix` for the cwd and the Cargo build
//! root, the proc macro is the same in each folder. Its own key does not change: it has none.

use crate::util::env_var_name_matches;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// The remap arguments to add to `cmdline`, or none. There are none when no basedirs are set,
/// when the compile is not of a proc macro, when the user remaps paths, or when no Cargo build
/// root holds the output folder.
pub fn arguments(
    env_vars: &[(OsString, OsString)],
    cmdline: &[OsString],
    cwd: &Path,
) -> Vec<OsString> {
    let basedirs = env_vars
        .iter()
        .any(|(k, v)| env_var_name_matches(k, "SCCACHE_BASEDIRS") && !v.is_empty());
    if !basedirs || !cwd.is_absolute() || cwd.to_str().is_none() {
        return vec![];
    }
    let (mut proc_macro, mut out_dir) = (false, None);
    let mut all = cmdline.iter();
    while let Some(arg) = all.next() {
        let Some(arg) = arg.to_str() else { continue };
        let (name, glued) = match arg.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name, Some(value.to_owned())),
            _ => (arg, None),
        };
        let value = match name {
            "-C" | "-Z" | "--crate-type" | "--out-dir" if glued.is_none() => {
                all.next().and_then(|v| v.to_str()).map(str::to_owned)
            }
            _ => glued,
        };
        // A remap of the user, or a limit on the scope of remaps: leave the compile as it is.
        let value_remaps = matches!(name, "-C" | "-Z")
            && value.as_deref().is_some_and(|v| v.starts_with("remap-"));
        if name.contains("remap-") || value_remaps {
            return vec![];
        }
        match name {
            "--crate-type" => proc_macro |= value.as_deref() == Some("proc-macro"),
            "--out-dir" => out_dir = value.map(PathBuf::from),
            _ => {}
        }
    }
    let Some(out_dir) = out_dir.filter(|_| proc_macro) else {
        return vec![];
    };
    let out_dir = cwd.join(out_dir);
    let Some(root) = super::rust::cargo_build_root(&out_dir) else {
        return vec![];
    };
    // rustc uses the last remap that matches, so a build root that holds the cwd would also
    // replace the cwd.
    if cwd.starts_with(root) || root.to_str().is_none() {
        return vec![];
    }
    let remap = |from: &Path, to: &str| {
        let mut value = from.as_os_str().to_owned();
        value.push("=");
        value.push(to);
        [OsString::from("--remap-path-prefix"), value]
    };
    remap(cwd, ".")
        .into_iter()
        .chain(remap(root, "target"))
        .collect()
}

#[cfg(test)]
mod test {
    use super::*;

    fn args(list: &[&str]) -> Vec<OsString> {
        list.iter().map(OsString::from).collect()
    }

    #[test]
    fn a_proc_macro_gets_the_remap_only_with_basedirs() {
        let dir = tempfile::tempdir().unwrap();
        let (cwd, root) = (dir.path().join("crate"), dir.path().join("ws/target"));
        std::fs::create_dir_all(root.join("debug/deps")).unwrap();
        std::fs::write(root.join("CACHEDIR.TAG"), "").unwrap();
        let out = root.join("debug/deps");
        let out = out.to_str().unwrap();
        let env = vec![(OsString::from("SCCACHE_BASEDIRS"), OsString::from("/x"))];
        let pm = args(&["--crate-type", "proc-macro", "--out-dir", out]);
        let got = arguments(&env, &pm, &cwd);
        let want = [
            "--remap-path-prefix".into(),
            format!("{}=.", cwd.display()),
            "--remap-path-prefix".into(),
            format!("{}=target", root.display()),
        ];
        assert_eq!(
            got,
            args(&want.iter().map(String::as_str).collect::<Vec<_>>())
        );
        // No basedirs, a library, a remap of the user, or no build root: nothing.
        assert!(arguments(&[], &pm, &cwd).is_empty());
        let lib = args(&["--crate-type", "lib", "--out-dir", out]);
        assert!(arguments(&env, &lib, &cwd).is_empty());
        for user in [
            &["--remap-path-prefix", "/a=b"][..],
            &["-Z", "remap-cwd-prefix=."],
            &["--remap-path-scope=object"],
        ] {
            let mut cmd = pm.clone();
            cmd.extend(args(user));
            assert!(arguments(&env, &cmd, &cwd).is_empty(), "{user:?}");
        }
        let nowhere = args(&["--crate-type", "proc-macro", "--out-dir", "/no/such/out"]);
        assert!(arguments(&env, &nowhere, &cwd).is_empty());
    }
}
