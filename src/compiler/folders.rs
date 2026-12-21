//! Sharing of Rust cache entries between folders.
//!
//! rustc writes the folder of the project and the target folder into its outputs, for example
//! into debug info and panic messages. There they are only labels. With
//! `--remap-path-prefix` they are replaced by `.` and `target`, so the outputs are the same in
//! each folder, and both folders can leave the key. A folder that changes what the program
//! does, such as an `env!("CARGO_MANIFEST_DIR")`, stays in the key through dep-info.

use crate::util::env_var_name_matches;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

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

    /// Both folders, as the bytes that an output must not hold when the key does not.
    pub fn paths(&self) -> Vec<Vec<u8>> {
        [&self.project, &self.target]
            .map(|p| p.as_os_str().as_encoded_bytes().to_vec())
            .to_vec()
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
}
