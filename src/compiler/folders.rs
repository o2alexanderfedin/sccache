//! Sharing of Rust cache entries between folders.
//!
//! rustc writes the folder of the project and the target folder into its outputs, for example
//! into debug info and panic messages. There they are only labels. With
//! `--remap-path-prefix` they are replaced by `.` and `target`, so the outputs are the same in
//! each folder, and both folders can leave the key. A folder that changes what the program
//! does, such as an `env!("CARGO_MANIFEST_DIR")`, stays in the key through dep-info.

use crate::util::env_var_name_matches;
use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};

/// The client must set this variable to `1`.
const SWITCH: &str = "SCCACHE_REMAP_FOLDERS";

/// The folders of a compile that the remap replaces.
#[derive(Debug, Clone)]
pub struct Folders {
    /// The cwd of the compile: the workspace, or the folder of a crate in the registry.
    project: PathBuf,
    /// The build root of cargo, which holds the output folder.
    target: PathBuf,
}

/// The folders of a compile, or `None` when the compile must key and run as without the remap.
///
/// `arguments` are the options of the compile with their values. With a remap of the user, or
/// a limit on the scope of remaps, the outputs could keep a path that the key leaves out.
pub fn find(
    env_vars: &[(OsString, OsString)],
    arguments: &[(OsString, Option<OsString>)],
    cwd: &Path,
    out_dir: &Path,
) -> Option<Folders> {
    let switch = env_vars
        .iter()
        .find(|(k, _)| env_var_name_matches(k, SWITCH));
    if !switch.is_some_and(|(_, v)| v == "1") {
        return None;
    }
    let remaps = |(arg, value): &(OsString, Option<OsString>)| {
        let arg = arg.as_encoded_bytes();
        let value = value.as_deref().map(OsStr::as_encoded_bytes);
        (arg.starts_with(b"-") && holds(arg, &[b"remap-"]))
            || (matches!(arg, b"-Z" | b"-C") && value.is_some_and(|v| v.starts_with(b"remap-")))
    };
    if arguments.iter().any(remaps) {
        return None;
    }
    if !cwd.is_absolute() || cwd.parent().is_none() {
        return None;
    }
    let out_dir = cwd.join(out_dir);
    let target = super::rust::cargo_build_root(&out_dir)?;
    // The last remap wins, so a target folder that holds the project would also replace the
    // project, which the key does not expect.
    if cwd.starts_with(target) {
        return None;
    }
    cwd.to_str()?;
    target.to_str()?;
    Some(Folders {
        project: cwd.to_owned(),
        target: target.to_owned(),
    })
}

/// The remap arguments for a rustc compile of a proc macro, or none.
///
/// sccache does not cache a proc macro, so the client runs it with its own arguments. But a
/// crate that uses it hashes its metadata, which holds the target folder when the proc macro
/// includes a file from its `OUT_DIR`. With the remap, that crate shares a key between folders.
/// The rules of [`find`] apply, so with no build root or with a remap of the user there is none.
pub fn proc_macro_arguments(
    env_vars: &[(OsString, OsString)],
    cmdline: &[OsString],
    cwd: &Path,
) -> Vec<OsString> {
    let mut arguments = Vec::new();
    let (mut proc_macro, mut out_dir) = (false, None);
    let mut all = cmdline.iter();
    while let Some(arg) = all.next() {
        let (name, glued) = match arg.to_str().and_then(|a| a.split_once('=')) {
            Some((name, value)) if name.starts_with("--") => (name, Some(OsString::from(value))),
            _ => (arg.to_str().unwrap_or_default(), None),
        };
        let value = match name {
            "-C" | "-Z" | "--crate-type" | "--out-dir" if glued.is_none() => all.next().cloned(),
            _ => glued,
        };
        match name {
            "--crate-type" => proc_macro |= value.as_ref().is_some_and(|v| v == "proc-macro"),
            "--out-dir" => out_dir = value.clone().map(PathBuf::from),
            _ => {}
        }
        arguments.push((arg.clone(), value));
    }
    match out_dir {
        Some(out_dir) if proc_macro => find(env_vars, &arguments, cwd, &out_dir)
            .map(|folders| folders.rustc_arguments())
            .unwrap_or_default(),
        _ => vec![],
    }
}

/// The folder of cargo: `CARGO_HOME`, else `.cargo` in `HOME`.
fn cargo_home(env_vars: &[(OsString, OsString)]) -> Option<PathBuf> {
    let var = |name| {
        let found = env_vars.iter().find(|(k, _)| env_var_name_matches(k, name));
        found
            .map(|(_, v)| PathBuf::from(v))
            .filter(|p| p.is_absolute())
    };
    var("CARGO_HOME").or_else(|| Some(var("HOME")?.join(".cargo")))
}

/// Whether `bytes` hold one of `texts`.
pub fn holds(bytes: &[u8], texts: &[impl AsRef<[u8]>]) -> bool {
    texts
        .iter()
        .any(|text| memchr::memmem::find(bytes, text.as_ref()).is_some())
}

/// Whether one of the files holds one of the `folders`. A file that cannot be read holds none.
pub fn outputs_hold(paths: &[PathBuf], folders: &[Vec<u8>]) -> bool {
    paths
        .iter()
        .any(|path| std::fs::read(path).is_ok_and(|bytes| holds(&bytes, folders)))
}

/// `folder` as a basedir: with a trailing `/`, and normalized on Windows.
pub fn basedir(folder: &str) -> Vec<u8> {
    let mut b = folder.as_bytes().to_vec();
    b.push(b'/');
    if cfg!(windows) {
        crate::util::normalize_win_path(&b)
    } else {
        b
    }
}

impl Folders {
    /// The arguments for the rustc that runs. rustc uses the last remap that matches, so a
    /// target folder in the project becomes `target`.
    pub fn rustc_arguments(&self) -> Vec<OsString> {
        let remap = |from: &Path, to: &str| {
            let mut value = from.as_os_str().to_owned();
            value.push("=");
            value.push(to);
            [OsStr::new("--remap-path-prefix").to_owned(), value]
        };
        let [a, b] = remap(&self.project, ".");
        let [c, d] = remap(&self.target, "target");
        vec![a, b, c, d]
    }

    /// The folders that an output must not hold when the key does not. The folder of a crate
    /// in the registry or in a git checkout of cargo is left out: cargo pins its files by their
    /// checksum or commit, so its path is only a label, which the C objects that `cc` builds
    /// there keep in their debug info. The project of a workspace and the target folder stay.
    pub fn paths(&self, env_vars: &[(OsString, OsString)]) -> Vec<Vec<u8>> {
        let pinned = cargo_home(env_vars).is_some_and(|home| {
            ["registry/src", "git/checkouts"].iter().any(|place| {
                let place = home.join(place);
                self.project.starts_with(&place) && self.project != place
            })
        });
        let folders = [(!pinned).then_some(&self.project), Some(&self.target)];
        let folders = folders.into_iter().flatten();
        folders
            .map(|p| p.as_os_str().as_encoded_bytes().to_vec())
            .collect()
    }

    /// The folder that the debug map of a program is made relative to, with `-oso_prefix`.
    ///
    /// It is the project when the target folder is in it. The build script of a crate in the
    /// registry has its cwd there, and its target folder in the workspace: then it is the folder
    /// above the target folder, when that holds a `Cargo.toml`. Else no project folder holds the
    /// target folder (an outside `CARGO_TARGET_DIR`), and the program keys and links as without
    /// the remap. In both found cases the target folder is in the program folder.
    pub fn program_folder(&self) -> Option<PathBuf> {
        // `starts_with` compares names: `<project>/../target` is not in the project.
        let plain = |c| {
            matches!(
                c,
                Component::RootDir | Component::Prefix(_) | Component::Normal(_)
            )
        };
        if !self.target.components().all(plain) {
            return None;
        }
        if self.target.starts_with(&self.project) {
            return Some(self.project.clone());
        }
        let parent = self.target.parent()?;
        parent
            .join("Cargo.toml")
            .is_file()
            .then(|| parent.to_owned())
    }

    /// Both folders, as basedirs for the key.
    pub fn basedirs(&self) -> [Vec<u8>; 2] {
        // `find` checked that both are valid UTF-8.
        let as_basedir = |p: &Path| basedir(p.to_str().unwrap_or_default());
        [as_basedir(&self.project), as_basedir(&self.target)]
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    #[cfg(unix)]
    fn rustc_arguments_end_with_the_target_folder() {
        let folders = Folders {
            project: "/a/p=q".into(),
            target: "/a/p=q/target".into(),
        };
        assert_eq!(
            folders.rustc_arguments(),
            [
                "--remap-path-prefix",
                "/a/p=q=.",
                "--remap-path-prefix",
                "/a/p=q/target=target"
            ]
        );
        assert_eq!(
            folders.basedirs(),
            [b"/a/p=q/".to_vec(), b"/a/p=q/target/".to_vec()]
        );
    }

    fn env(vars: &[(&str, &str)]) -> Vec<(OsString, OsString)> {
        vars.iter()
            .map(|(k, v)| ((*k).into(), (*v).into()))
            .collect()
    }

    #[test]
    #[cfg(unix)]
    fn a_crate_folder_of_cargo_is_only_a_label() {
        let folders = |project: &str| Folders {
            project: project.into(),
            target: "/w/target".into(),
        };
        let bytes = |p: &str| p.as_bytes().to_vec();
        let home = env(&[("HOME", "/h")]);
        let registry = "/h/.cargo/registry/src/index-1/blake3-1.8.0";
        assert_eq!(folders(registry).paths(&home), [bytes("/w/target")]);
        let git = "/c/git/checkouts/x-1/abc";
        let cargo_home = env(&[("HOME", "/h"), ("CARGO_HOME", "/c")]);
        assert_eq!(folders(git).paths(&cargo_home), [bytes("/w/target")]);
        assert_eq!(folders(registry).paths(&cargo_home).len(), 2);
        for project in ["/w", "/h/.cargo/registry/src", "/h/.cargo/registry/index/x"] {
            let both = [bytes(project), bytes("/w/target")];
            assert_eq!(folders(project).paths(&home), both, "{project}");
        }
        // A blake3-like output, with C debug info that names its registry folder, is stored;
        // one that names the target folder is not.
        let dir = tempfile::tempdir().unwrap();
        let output = |name: &str, text: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, format!("debug info {text}/c/blake3.c")).unwrap();
            path
        };
        let guarded = folders(registry).paths(&home);
        assert!(!outputs_hold(&[output("blake3", registry)], &guarded));
        assert!(outputs_hold(
            &[output("target", "/w/target/debug")],
            &guarded
        ));
    }

    #[test]
    fn a_proc_macro_gets_the_remap() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("target")).unwrap();
        std::fs::write(root.join("target/CACHEDIR.TAG"), "").unwrap();
        let on = env(&[("SCCACHE_REMAP_FOLDERS", "1")]);
        let args = |list: &[&str]| -> Vec<OsString> { list.iter().map(OsString::from).collect() };
        let out = root.join("target/debug/deps");
        let out = out.to_str().unwrap();
        let pm = args(&[
            "--crate-name",
            "pm",
            "--crate-type",
            "proc-macro",
            "--out-dir",
            out,
        ]);
        let expected = find(&on, &[], root, Path::new(out))
            .unwrap()
            .rustc_arguments();
        assert_eq!(proc_macro_arguments(&on, &pm, root), expected);
        let glued = format!("--out-dir={out}");
        let pm_glued = args(&["--crate-type=proc-macro", &glued, "src/lib.rs"]);
        assert_eq!(proc_macro_arguments(&on, &pm_glued, root), expected);
        // No proc macro, no switch, no build root, or a remap of the user: none.
        let lib = args(&["--crate-type", "lib", "--out-dir", out]);
        assert!(proc_macro_arguments(&on, &lib, root).is_empty());
        assert!(proc_macro_arguments(&[], &pm, root).is_empty());
        let other = tempfile::tempdir().unwrap();
        let elsewhere = other.path().join("out");
        let no_root = args(&["--crate-type", "proc-macro", "--out-dir"]);
        let no_root = [no_root, vec![elsewhere.into()]].concat();
        assert!(proc_macro_arguments(&on, &no_root, root).is_empty());
        for user in [
            &["-Z", "remap-cwd-prefix=."][..],
            &["--remap-path-prefix", "/a=b"],
        ] {
            let with = [pm.clone(), args(user)].concat();
            assert!(
                proc_macro_arguments(&on, &with, root).is_empty(),
                "{user:?}"
            );
        }
    }

    #[test]
    fn a_program_folder_holds_the_target_folder() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        let registry = dir.path().join("registry/crate-1.0");
        let folders = |project: &Path, target: PathBuf| Folders {
            project: project.to_owned(),
            target,
        };
        // A workspace member.
        let member = folders(&workspace, workspace.join("target"));
        assert_eq!(member.program_folder(), Some(workspace.clone()));
        // The build script of a crate in the registry, whose target folder is in the workspace.
        let script = folders(&registry, workspace.join("target"));
        assert_eq!(script.program_folder(), None);
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::write(workspace.join("Cargo.toml"), "").unwrap();
        assert_eq!(script.program_folder(), Some(workspace.clone()));
        // A target folder that no project folder holds.
        let outside = folders(&workspace, dir.path().join("outside/target"));
        assert_eq!(outside.program_folder(), None);
    }
}
