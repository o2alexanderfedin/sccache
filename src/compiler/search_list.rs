//! The built-in include folders of a compile, for the shadow check of preprocessor cache mode
//! (direct mode).
//!
//! The compiler prints its search list when it runs with `-E -v`: the folders of
//! `#include "..."` (`-iquote`), then the folders of `#include <...>` (`-I`, `-isystem`, the
//! built-in folders, `-idirafter`, and the framework folders last). Because the probe gets the
//! include flags of the compile, the list also holds the user folders that exist; the compiler
//! leaves out a folder that does not exist, so the user folders must come from the arguments.
//!
//! One run per compiler, language, include flags, working folder and key environment is kept in
//! a [`SearchListMemo`]: an owned, bounded value that the storage gives (see
//! `PreprocessorCacheStorage::search_lists`). It is only in memory. A failed run gives no
//! folders, and then a compile writes no direct entry; it never fails the build.

use crate::compiler::gcc::without_output_files;
use crate::compiler::preprocessor_cache::in_direct_key_env;
use crate::mock_command::{CommandCreatorSync, RunCommand};
use crate::util::run_input_output;
use std::collections::HashMap;
use std::ffi::OsString;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The usual bound of a [`SearchListMemo`]: the number of runs it keeps before it is cleared.
pub const MAX_SEARCH_LISTS: usize = 1024;

/// The line before the folders of `#include "..."`.
const QUOTE_START: &str = "#include \"...\" search starts here:";
/// The line before the folders of `#include <...>`.
const ANGLE_START: &str = "#include <...> search starts here:";
/// The line after the last folder.
const LIST_END: &str = "End of search list.";
/// What the compiler writes after a framework folder (macOS).
const FRAMEWORK_MARK: &str = " (framework directory)";

/// One folder of the search list, as the compiler spells it (a user folder can be relative to
/// the working folder).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuiltinFolder {
    pub path: PathBuf,
    /// A framework folder: a header `X/Y.h` is found there as `X.framework/Headers/Y.h`.
    pub framework: bool,
}

/// The search list of a compile, from its `-E -v` run, in the compiler's order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BuiltinFolders {
    /// The folders only `#include "..."` searches (`-iquote`), before the angle folders.
    pub quote: Vec<BuiltinFolder>,
    /// The folders `#include <...>` searches, and `#include "..."` after the quote folders.
    pub angle: Vec<BuiltinFolder>,
}

impl BuiltinFolders {
    /// The search list in the stderr text of a `-E -v` run. None when the text has no whole
    /// list (no start line, no `End of search list.`), or a line in the list is not a folder.
    pub fn parse(stderr: &[u8]) -> Option<BuiltinFolders> {
        enum Block {
            Before,
            Quote,
            Angle,
        }
        let mut block = Block::Before;
        let mut found = BuiltinFolders::default();
        for line in stderr.split(|&b| b == b'\n') {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            if line == QUOTE_START.as_bytes() {
                block = Block::Quote;
                continue;
            }
            if line == ANGLE_START.as_bytes() {
                block = Block::Angle;
                continue;
            }
            if line == LIST_END.as_bytes() {
                return match block {
                    Block::Before => None,
                    _ => Some(found),
                };
            }
            let list = match block {
                Block::Before => continue,
                Block::Quote => &mut found.quote,
                Block::Angle => &mut found.angle,
            };
            list.push(folder_line(line)?);
        }
        None
    }

    /// The folders in the order a quoted include searches them: the quote folders, then the
    /// angle folders.
    pub fn in_order(&self) -> impl Iterator<Item = &BuiltinFolder> {
        self.quote.iter().chain(self.angle.iter())
    }
}

/// A folder line of the list: one space, then the folder, maybe with the framework mark.
fn folder_line(line: &[u8]) -> Option<BuiltinFolder> {
    let line = line.strip_prefix(b" ")?;
    let (path, framework) = match line.strip_suffix(FRAMEWORK_MARK.as_bytes()) {
        Some(path) => (path, true),
        None => (line, false),
    };
    if path.is_empty() || path.starts_with(b" ") {
        return None;
    }
    Some(BuiltinFolder {
        path: path_of(path)?,
        framework,
    })
}

#[cfg(unix)]
fn path_of(bytes: &[u8]) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    Some(PathBuf::from(std::ffi::OsStr::from_bytes(bytes)))
}

#[cfg(not(unix))]
fn path_of(bytes: &[u8]) -> Option<PathBuf> {
    std::str::from_utf8(bytes).ok().map(PathBuf::from)
}

/// What decides the search list of a compile: the compiler (its digest), the language (the
/// argument of `-x`), the include-relevant arguments ([`include_args`]), the working folder (a
/// relative `-I` is found from it) and the variables of the direct key (`CPATH`, `SDKROOT`,
/// `DEVELOPER_DIR` and the others), sorted by name.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SearchListKey {
    compiler_digest: String,
    language: String,
    args: Vec<OsString>,
    cwd: PathBuf,
    env: Vec<(OsString, OsString)>,
}

impl SearchListKey {
    /// `env_vars` is the whole environment of the compile; only the variables of the direct
    /// key go into the key, but the probe runs with all of them.
    pub fn new(
        compiler_digest: &str,
        language: &str,
        args: Vec<OsString>,
        cwd: &Path,
        env_vars: &[(OsString, OsString)],
    ) -> Self {
        let mut env: Vec<_> = env_vars
            .iter()
            .filter(|(name, _)| in_direct_key_env(name))
            .cloned()
            .collect();
        env.sort();
        SearchListKey {
            compiler_digest: compiler_digest.to_owned(),
            language: language.to_owned(),
            args,
            cwd: cwd.to_owned(),
            env,
        }
    }
}

/// The arguments of a compile that the probe gets: the preprocessor, common and architecture
/// arguments of `ParsedArguments` (so not the input, the output or the dependency flags),
/// without any flag that makes the preprocessor write a file (`-Wp,-MD,...`,
/// `-Xpreprocessor -MF ...`, `--serialize-diagnostics`), so the probe cannot overwrite a file
/// of the compile.
pub fn include_args(
    preprocessor_args: &[OsString],
    common_args: &[OsString],
    arch_args: &[OsString],
) -> Vec<OsString> {
    let mut args = without_output_files(preprocessor_args);
    args.extend(without_output_files(common_args));
    args.extend(arch_args.iter().cloned());
    args
}

/// Run `<compiler> <key args> -x <language> -E -v /dev/null` in the working folder of the key,
/// with `env_vars` (the environment of the compile), through `creator`, and read the search
/// list from its stderr. Any failure (the compiler cannot start, exits with an error, or prints
/// no whole list) gives None.
pub async fn probe_builtin_folders<T: CommandCreatorSync>(
    creator: &T,
    executable: &Path,
    key: &SearchListKey,
    env_vars: &[(OsString, OsString)],
) -> Option<BuiltinFolders> {
    let mut cmd = creator
        .clone()
        .new_command_with_env(executable, env_vars.iter().cloned());
    let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
    cmd.args(&key.args)
        .arg("-x")
        .arg(&key.language)
        .args(&["-E", "-v", null])
        .current_dir(&key.cwd);
    match run_input_output(cmd, None).await {
        Ok(output) => BuiltinFolders::parse(&output.stderr),
        Err(e) => {
            debug!("search list probe of {executable:?} failed: {e}");
            None
        }
    }
}

/// The search lists of the `-E -v` runs, one per [`SearchListKey`]. A storage owns it (see
/// `PreprocessorCacheStorage::search_lists`); it is only in memory. When it holds `max` runs, it
/// is cleared. A failed run is not kept, so the next compile runs the probe again.
pub struct SearchListMemo {
    map: Mutex<HashMap<SearchListKey, Arc<BuiltinFolders>>>,
    max: usize,
}

impl SearchListMemo {
    pub fn new(max: usize) -> Self {
        SearchListMemo {
            map: Mutex::default(),
            max,
        }
    }

    /// The search list kept for `key`, or the result of `probe`, which is kept when it is Some.
    /// The lock is not held while `probe` runs: two compiles with a new key at the same time
    /// can both run it, and both get the same folders.
    pub async fn get_or_probe<F, Fut>(
        &self,
        key: SearchListKey,
        probe: F,
    ) -> Option<Arc<BuiltinFolders>>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Option<BuiltinFolders>>,
    {
        if let Some(found) = self.map.lock().unwrap().get(&key) {
            return Some(found.clone());
        }
        let found = Arc::new(probe().await?);
        let mut map = self.map.lock().unwrap();
        if map.len() >= self.max {
            map.clear();
        }
        map.insert(key, found.clone());
        Some(found)
    }

    /// The number of runs it keeps.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.map.lock().unwrap().len()
    }
}

impl std::fmt::Debug for SearchListMemo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SearchListMemo")
            .field("max", &self.max)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::errors::*;
    use crate::mock_command::{MockChild, exit_status};
    use crate::test::utils::{new_creator, next_command_calls, single_threaded_runtime};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// The `-E -v` text of `clang++ -iquote q -Iinc1 -x c++ -E -v /dev/null` on a Mac (as in
    /// experiment E8), with a `-iquote` folder that exists.
    const CLANG_VERBOSE: &str = "\
Apple clang version 21.0.0 (clang-2100.1.1.101)
Target: x86_64-apple-darwin25.2.0
Thread model: posix
InstalledDir: /Library/Developer/CommandLineTools/usr/bin
ignoring nonexistent directory \"/Library/Developer/CommandLineTools/usr/bin/../include/c++/v1\"
 \"/Library/Developer/CommandLineTools/usr/bin/clang\" -cc1 -triple x86_64-apple-macosx26.0.0 -iquote q -I inc1 -x c++ /dev/null
clang -cc1 version 21.0.0 (clang-2100.1.1.101) default target x86_64-apple-darwin25.2.0
ignoring nonexistent directory \"/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/local/include\"
#include \"...\" search starts here:
 q
#include <...> search starts here:
 inc1
 /usr/local/include
 /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include/c++/v1
 /Library/Developer/CommandLineTools/usr/lib/clang/21/include
 /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include
 /Library/Developer/CommandLineTools/usr/include
 /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/System/Library/Frameworks (framework directory)
 /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/System/Library/SubFrameworks (framework directory)
End of search list.
";

    fn folder(path: &str, framework: bool) -> BuiltinFolder {
        BuiltinFolder {
            path: PathBuf::from(path),
            framework,
        }
    }

    fn folders(angle: &[&str]) -> BuiltinFolders {
        BuiltinFolders {
            quote: vec![],
            angle: angle.iter().map(|path| folder(path, false)).collect(),
        }
    }

    fn key(digest: &str) -> SearchListKey {
        SearchListKey::new(digest, "c++", vec!["-Iinc".into()], Path::new("/w"), &[])
    }

    fn os(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    #[test]
    fn the_builtin_folders_are_read_from_the_verbose_output() {
        let parsed = BuiltinFolders::parse(CLANG_VERBOSE.as_bytes()).expect("a list");
        assert_eq!(parsed.quote, vec![folder("q", false)]);
        let sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk";
        assert_eq!(
            parsed.angle,
            vec![
                folder("inc1", false),
                folder("/usr/local/include", false),
                folder(&format!("{sdk}/usr/include/c++/v1"), false),
                folder(
                    "/Library/Developer/CommandLineTools/usr/lib/clang/21/include",
                    false
                ),
                folder(&format!("{sdk}/usr/include"), false),
                folder("/Library/Developer/CommandLineTools/usr/include", false),
                folder(&format!("{sdk}/System/Library/Frameworks"), true),
                folder(&format!("{sdk}/System/Library/SubFrameworks"), true),
            ]
        );
        // Quoted includes search the quote folders first, then the angle folders.
        let order: Vec<_> = parsed.in_order().map(|f| f.path.clone()).collect();
        assert_eq!(order.first(), Some(&PathBuf::from("q")));
        assert_eq!(order.len(), 9);
        // Windows line ends give the same list.
        let crlf = CLANG_VERBOSE.replace('\n', "\r\n");
        assert_eq!(BuiltinFolders::parse(crlf.as_bytes()), Some(parsed));
    }

    #[test]
    fn a_verbose_output_without_a_list_gives_no_folders() {
        assert_eq!(BuiltinFolders::parse(b""), None);
        // Cut before the end of the list (a compiler that died, or output that was cut).
        let cut = CLANG_VERBOSE
            .split("End of search list.")
            .next()
            .unwrap()
            .to_owned();
        assert_eq!(BuiltinFolders::parse(cut.as_bytes()), None);
        // An end line with no start line.
        assert_eq!(
            BuiltinFolders::parse(b" /usr/include\nEnd of search list.\n"),
            None
        );
        // A line in the list that is not a folder: the text is not modelled.
        let odd = CLANG_VERBOSE.replace(" /usr/local/include\n", "/usr/local/include\n");
        assert_eq!(BuiltinFolders::parse(odd.as_bytes()), None);
    }

    #[test]
    fn one_probe_per_key() {
        let memo = SearchListMemo::new(10);
        let runs = AtomicUsize::new(0);
        let probe = || async {
            runs.fetch_add(1, Ordering::SeqCst);
            Some(folders(&["/usr/include"]))
        };
        let runtime = single_threaded_runtime();
        let first = runtime.block_on(memo.get_or_probe(key("a"), probe));
        let second = runtime.block_on(memo.get_or_probe(key("a"), probe));
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert!(Arc::ptr_eq(&first.unwrap(), &second.unwrap()));
        runtime.block_on(memo.get_or_probe(key("b"), probe));
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_failed_probe_is_not_kept() {
        let memo = SearchListMemo::new(10);
        let runs = AtomicUsize::new(0);
        let failing = || async {
            runs.fetch_add(1, Ordering::SeqCst);
            None
        };
        let runtime = single_threaded_runtime();
        assert!(
            runtime
                .block_on(memo.get_or_probe(key("a"), failing))
                .is_none()
        );
        assert_eq!(memo.len(), 0);
        assert!(
            runtime
                .block_on(memo.get_or_probe(key("a"), failing))
                .is_none()
        );
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn the_memo_is_bounded() {
        let memo = SearchListMemo::new(2);
        let runtime = single_threaded_runtime();
        for digest in ["a", "b", "c"] {
            runtime.block_on(
                memo.get_or_probe(key(digest), || async { Some(folders(&["/usr/include"])) }),
            );
            assert!(memo.len() <= 2, "{} entries", memo.len());
        }
        assert_eq!(memo.len(), 1, "cleared when full, then the new run kept");
    }

    #[test]
    fn two_memos_share_nothing() {
        let one = SearchListMemo::new(10);
        let other = SearchListMemo::new(10);
        let runtime = single_threaded_runtime();
        runtime.block_on(one.get_or_probe(key("a"), || async { Some(folders(&["/usr/include"])) }));
        let runs = AtomicUsize::new(0);
        runtime.block_on(other.get_or_probe(key("a"), || async {
            runs.fetch_add(1, Ordering::SeqCst);
            Some(folders(&["/other"]))
        }));
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert_eq!((one.len(), other.len()), (1, 1));
    }

    #[test]
    fn the_key_holds_only_the_key_environment() {
        let env = |pairs: &[(&str, &str)]| -> Vec<(OsString, OsString)> {
            pairs
                .iter()
                .map(|(n, v)| ((*n).into(), (*v).into()))
                .collect()
        };
        let at = |vars: &[(OsString, OsString)]| {
            SearchListKey::new("d", "c", os(&["-Iinc"]), Path::new("/w"), vars)
        };
        let base = at(&env(&[("SDKROOT", "/sdk"), ("CPATH", "/c")]));
        // The order of the variables and a variable outside the key do not matter.
        assert_eq!(
            base,
            at(&env(&[
                ("HOME", "/h"),
                ("CPATH", "/c"),
                ("SDKROOT", "/sdk")
            ]))
        );
        // A key variable does, also one only the direct key hashes.
        assert_ne!(base, at(&env(&[("SDKROOT", "/other"), ("CPATH", "/c")])));
        assert_ne!(
            base,
            at(&env(&[
                ("SDKROOT", "/sdk"),
                ("CPATH", "/c"),
                ("DEVELOPER_DIR", "/x")
            ]))
        );
        // So do the language, the arguments and the working folder.
        let other_lang = SearchListKey::new("d", "c++", os(&["-Iinc"]), Path::new("/w"), &[]);
        let other_args = SearchListKey::new("d", "c", os(&["-Iother"]), Path::new("/w"), &[]);
        let other_cwd = SearchListKey::new("d", "c", os(&["-Iinc"]), Path::new("/v"), &[]);
        let plain = SearchListKey::new("d", "c", os(&["-Iinc"]), Path::new("/w"), &[]);
        assert_ne!(plain, other_lang);
        assert_ne!(plain, other_args);
        assert_ne!(plain, other_cwd);
    }

    #[test]
    fn the_probe_arguments_write_no_file() {
        let args = include_args(
            &os(&[
                "-DX",
                "-Wp,-MD,dep.d",
                "-Xpreprocessor",
                "-MF",
                "-Xpreprocessor",
                "f.d",
            ]),
            &os(&["-Iinc", "--serialize-diagnostics", "x.dia", "-std=c++20"]),
            &os(&["-arch", "arm64"]),
        );
        assert_eq!(args, os(&["-DX", "-Iinc", "-std=c++20", "-arch", "arm64"]));
    }

    #[test]
    fn the_probe_runs_the_compiler_with_e_v() {
        let creator = new_creator();
        let seen = Arc::new(std::sync::Mutex::new(vec![]));
        let seen_by_run = seen.clone();
        next_command_calls(&creator, move |args| {
            seen_by_run.lock().unwrap().push(args.to_vec());
            Ok(MockChild::new(
                exit_status(0),
                "# 1 \"/dev/null\"\n",
                CLANG_VERBOSE,
            ))
        });
        let key = SearchListKey::new("d", "c++", os(&["-Iinc1"]), Path::new("/w"), &[]);
        let found = single_threaded_runtime().block_on(probe_builtin_folders(
            &creator,
            Path::new("clang++"),
            &key,
            &[],
        ));
        assert_eq!(found, BuiltinFolders::parse(CLANG_VERBOSE.as_bytes()));
        let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
        assert_eq!(
            *seen.lock().unwrap(),
            vec![os(&["-Iinc1", "-x", "c++", "-E", "-v", null])]
        );
    }

    /// A storage gives the memo it was given, and none by default (then each compile probes).
    #[test]
    fn a_storage_gives_its_memo() {
        use crate::cache::PreprocessorCacheStorage;
        use crate::test::mock_storage::MockStorage;
        assert!(MockStorage::new(None, true).search_lists().is_none());
        let memo = Arc::new(SearchListMemo::new(10));
        let storage = MockStorage::new(None, true).with_search_lists(memo.clone());
        let given = storage.search_lists().expect("the storage gives its memo");
        assert!(std::ptr::eq(given, Arc::as_ptr(&memo)));
    }

    #[test]
    fn a_failed_compiler_run_gives_no_folders() {
        let creator = new_creator();
        next_command_calls(&creator, |_| {
            Ok(MockChild::new(exit_status(1), "", CLANG_VERBOSE))
        });
        next_command_calls(&creator, |_| {
            Ok(MockChild::new(exit_status(0), "", "no list here\n"))
        });
        next_command_calls(&creator, |_| Err(anyhow!("cannot start the compiler")));
        let key = key("d");
        let runtime = single_threaded_runtime();
        for _ in 0..3 {
            let found = runtime.block_on(probe_builtin_folders(
                &creator,
                Path::new("clang++"),
                &key,
                &[],
            ));
            assert_eq!(found, None);
        }
    }
}
