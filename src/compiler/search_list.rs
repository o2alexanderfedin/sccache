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

use crate::compiler::c::normalize_path;
use crate::compiler::direct_rules;
use crate::compiler::gcc::without_output_files;
use crate::compiler::preprocessor_cache::in_direct_key_env;
use crate::mock_command::{CommandCreatorSync, RunCommand};
use crate::util::{MetadataCtimeExt, Timestamp, run_input_output};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::future::Future;
use std::path::{Component, Path, PathBuf};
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
/// The line of a folder that the compiler leaves out of the list because it does not exist,
/// before the folder in quotes (GCC and Clang).
const MISSING_START: &str = "ignoring nonexistent directory \"";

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
    /// The folders that the compiler left out of the list because they did not exist
    /// (`ignoring nonexistent directory "..."`), in their order. A folder made later comes
    /// into the list in a place that is not known (review WR-04). A folder whose name ends in
    /// `Frameworks` is in it two times, as a framework folder and as a plain folder: the line
    /// does not tell which it is.
    pub missing: Vec<BuiltinFolder>,
    /// The names of the macros that the compiler defines for these flags (from `-dM` in the
    /// same run), sorted. Empty when the run wrote none: then no name is known to be free of
    /// macros.
    pub predefined: Vec<Vec<u8>>,
}

/// The names of the macros in the `-dM` text of a run (`#define NAME ...` or
/// `#define NAME(args) ...` lines), sorted, each once.
pub fn predefined_macros(stdout: &[u8]) -> Vec<Vec<u8>> {
    let mut names: Vec<Vec<u8>> = (stdout.split(|&b| b == b'\n'))
        .filter_map(|line| line.strip_prefix(b"#define "))
        .map(|rest| {
            let end = (rest.iter())
                .position(|b| matches!(b, b' ' | b'(' | b'\r' | b'\t'))
                .unwrap_or(rest.len());
            rest[..end].to_vec()
        })
        .filter(|name| !name.is_empty())
        .collect();
    names.sort_unstable();
    names.dedup();
    names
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
            if let Some(rest) = line.strip_prefix(MISSING_START.as_bytes()) {
                let path = rest.strip_suffix(b"\"").filter(|path| !path.is_empty());
                let path = path_of(path?)?;
                let framework = (path.file_name())
                    .is_some_and(|name| name.as_encoded_bytes().ends_with(b"Frameworks"));
                if framework {
                    found.missing.push(BuiltinFolder {
                        path: path.clone(),
                        framework: true,
                    });
                }
                found.missing.push(BuiltinFolder {
                    path,
                    framework: false,
                });
                continue;
            }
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

/// Run `<compiler> <key args> -x <language> -E -v -dM /dev/null` in the working folder of the
/// key, with `env_vars` (the environment of the compile), through `creator`, and read the search
/// list from its stderr and the predefined macros from its stdout. Any failure (the compiler cannot start, exits with an error, or prints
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
        .args(&["-E", "-v", "-dM", null])
        .current_dir(&key.cwd);
    match run_input_output(cmd, None).await {
        Ok(output) => BuiltinFolders::parse(&output.stderr).map(|folders| BuiltinFolders {
            predefined: predefined_macros(&output.stdout),
            ..folders
        }),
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

/// The flags whose value is an include folder, in the same argument (`-Iinc`) or the next one.
const FOLDER_FLAGS: [&str; 4] = ["-iquote", "-isystem", "-idirafter", "-I"];

/// The variables whose value is a list of include folders.
const FOLDER_VARS: [&str; 5] = [
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "OBJC_INCLUDE_PATH",
    "OBJCPLUS_INCLUDE_PATH",
];

/// The include folders that the compile names itself: the values of `-I`, `-iquote`,
/// `-isystem` and `-idirafter` in `args`, and the folders of `CPATH` and the other
/// `*_INCLUDE_PATH` variables (an empty element is the working folder). The compiler leaves a
/// folder that does not exist out of its `-E -v` list, so these come from the compile.
pub fn user_folders(args: &[OsString], env_vars: &[(OsString, OsString)]) -> Vec<PathBuf> {
    let mut folders = vec![];
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let bytes = arg.as_encoded_bytes();
        for flag in FOLDER_FLAGS {
            if bytes == flag.as_bytes() {
                folders.extend(args.next().map(PathBuf::from));
                break;
            }
            if let Some(folder) = bytes.strip_prefix(flag.as_bytes()).and_then(path_of) {
                folders.push(folder);
                break;
            }
        }
    }
    let separator = if cfg!(windows) { b';' } else { b':' };
    for (name, value) in env_vars {
        if !FOLDER_VARS.iter().any(|var| name == *var) {
            continue;
        }
        for folder in value.as_encoded_bytes().split(|&b| b == separator) {
            folders.extend(if folder.is_empty() {
                Some(PathBuf::from("."))
            } else {
                path_of(folder)
            });
        }
    }
    folders
}

/// One folder of the search list, as the shadow check uses it: as the compiler spells it
/// (relative to the working folder, or absolute).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SearchFolder {
    pub path: PathBuf,
    /// A framework folder: a header `X/Y` is found there as `X.framework/Headers/Y`.
    pub framework: bool,
}

/// The search list of a compile for the shadow check.
#[derive(Clone, Debug, Default)]
pub struct SearchList {
    /// The folders that did not exist at the `-E -v` run ([`BuiltinFolders::missing`]), and
    /// the folders of the compile ([`user_folders`]) that the list does not hold: they did not
    /// exist, or the compiler dropped them as another spelling of a folder. Their place is not
    /// known, so each is checked as if it came before every other folder, and every other
    /// folder as if it came before it. That can only add misses. A folder that still does not
    /// exist costs a hit one check (see `nothing_shadows`).
    unplaced: Vec<SearchFolder>,
    /// The quote folders, then the angle folders, in the order of the `-E -v` list.
    placed: Vec<SearchFolder>,
}

impl SearchList {
    pub fn new(builtin: &BuiltinFolders, user: Vec<PathBuf>) -> SearchList {
        let placed: Vec<SearchFolder> = builtin
            .in_order()
            .map(|folder| SearchFolder {
                path: folder.path.clone(),
                framework: folder.framework,
            })
            .collect();
        let mut unplaced: Vec<SearchFolder> = vec![];
        for folder in &builtin.missing {
            let folder = SearchFolder {
                path: folder.path.clone(),
                framework: folder.framework,
            };
            if !unplaced.contains(&folder) {
                unplaced.push(folder);
            }
        }
        for path in user {
            let spelled = trimmed(path.as_os_str().as_encoded_bytes()).to_vec();
            let known = |folder: &SearchFolder| {
                trimmed(folder.path.as_os_str().as_encoded_bytes()) == spelled.as_slice()
            };
            let plain = |folder: &SearchFolder| !folder.framework && known(folder);
            if !placed.iter().any(known) && !unplaced.iter().any(plain) {
                unplaced.push(SearchFolder {
                    path,
                    framework: false,
                });
            }
        }
        SearchList { unplaced, placed }
    }
}

/// `folder` without the separators at its end, unless it is only separators.
fn trimmed(folder: &[u8]) -> &[u8] {
    let end = folder.iter().rposition(|&b| b != b'/').map_or(0, |i| i + 1);
    if end == 0 && !folder.is_empty() {
        &folder[..1]
    } else {
        &folder[..end]
    }
}

/// A name such as `<built-in>` or `<command line>` in a line marker: no file.
pub fn is_pseudo_file(marker: &[u8]) -> bool {
    marker.len() >= 2 && marker[0] == b'<' && marker[marker.len() - 1] == b'>'
}

/// A file that the compiler entered (a line marker with the flag 1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entered {
    /// The path of the marker as the compiler wrote it: the search folder as spelled, a
    /// separator, and the spelling of the include (research experiment E7).
    pub marker: Vec<u8>,
    /// The folder of the file that includes it, as its marker spells it; the working folder
    /// (`.`) for a forced include (`-include`, `-imacros`), whose includer is `<built-in>`.
    pub includer_folder: PathBuf,
    /// The file, as the entry records it (absolute, see `remember_include_file` in c.rs).
    pub path: PathBuf,
}

/// The line markers of preprocessed text: the stack of the files the compiler is in, for the
/// folder of the includer of each file that it enters.
///
/// In direct mode the preprocessor also runs with `-dI`, which writes each include directive
/// that it runs, with its name after macro expansion, also an include that a guard skips and
/// that so has no marker (an `#include MACRO` too). See [`Markers::echo`].
#[derive(Debug, Default)]
pub struct Markers {
    /// The marker paths of the files the compiler is in, the main file first.
    stack: Vec<Vec<u8>>,
    /// The files the compiler entered, in order.
    pub entered: Vec<Entered>,
    /// The includes with a literal name of each file that the entry records, and the include
    /// directives that `-dI` wrote.
    pub directives: Vec<Directives>,
    /// An include directive of `-dI` came after the last file that the compiler entered.
    echo_pending: bool,
    /// A file that a real file includes was entered with no include directive of `-dI` before
    /// it: the text does not show every include that ran (no `-dI`, or a form that
    /// [`direct_rules::include_echo`] does not read), so no entry.
    pub unechoed: bool,
    /// The lines that were taken out of the text as include directives of `-dI`. They go into
    /// the key of the result (see `c::taken_digest`): a line of a raw string can look like such
    /// a line, and the text without it is not the whole text.
    pub taken: Vec<TakenLine>,
}

/// A line that was taken out of the preprocessed text as an include directive of `-dI` (see
/// `c::take_include_echoes`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TakenLine {
    /// The number of the line in the text, 0 for the first. A line number and not a byte
    /// offset: the line markers before the line hold the path of the source, so an offset would
    /// hold the length of the folder.
    pub line: usize,
    /// The line as it was.
    pub text: Vec<u8>,
    /// The next line that is not blank is the line marker with which the compiler enters the
    /// file that the line names, spelled the same (as for an absolute name): the include ran. A
    /// line of a raw string can look like an include line, but the text shows no such entry
    /// after it, so a basedir in it is a basedir in the text (the object holds the string).
    pub entered: bool,
}

/// The includes with a literal name (see `direct_rules::scan_text`) of the file `path`, the
/// literal `__has_include` probes of its `#if` and `#elif` lines, and the parts of probe names
/// that token pasting can use.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Directives {
    pub path: PathBuf,
    pub includes: Vec<direct_rules::IncludeDirective>,
    pub probes: Vec<direct_rules::Probe>,
    pub name_parts: Vec<Vec<u8>>,
    /// The angle probes in the bodies of `#define` (see [`direct_rules::MacroProbe`]).
    pub macro_probes: Vec<direct_rules::MacroProbe>,
    /// The names of the macros that the file defines.
    pub defined: Vec<Vec<u8>>,
    /// The aliases of probe names that the file defines (see [`direct_rules::Alias`]).
    pub aliases: Vec<direct_rules::Alias>,
    /// These come from a scan of the text of the file `path` (not from the include lines of
    /// `-dI`), so the entry write can scan it again with the aliases of the compile.
    pub scanned: bool,
}

/// The resolved places of files, from the resolved folder that holds them: `/tmp/x/a.h` and
/// `/private/tmp/x/a.h` are one place. A file that is a symbolic link keeps its name.
#[derive(Debug, Default)]
pub struct Places {
    folders: HashMap<PathBuf, Option<PathBuf>>,
}

impl Places {
    /// The resolved path of the folder `folder`, if it exists.
    fn folder(&mut self, folder: &Path) -> Option<PathBuf> {
        if let Some(found) = self.folders.get(folder) {
            return found.clone();
        }
        let found = std::fs::canonicalize(folder).ok();
        self.folders.insert(folder.to_owned(), found.clone());
        found
    }

    /// The place of the file `path` (absolute): its resolved folder and its name.
    fn file(&mut self, path: &Path) -> Option<PathBuf> {
        let path = normalize_path(path);
        let name = path.file_name()?;
        Some(self.folder(path.parent()?)?.join(name))
    }
}

impl Markers {
    /// Take the marker `marker` with the flags `flags` (the text after its closing quote). For
    /// the flag 1 (the compiler enters a file), the folder of the includer. The flag 2 returns
    /// to the file before. A marker with neither only changes the line, or the name that
    /// `#line` gives the file: the includes of that file are still found in its real folder, so
    /// that name is not taken, except the names `<built-in>` and `<command-line>` at the top
    /// (GCC goes from the main file to them and back with no flag).
    pub fn line(&mut self, marker: &[u8], flags: &[u8]) -> Option<PathBuf> {
        let (mut enter, mut leave) = (false, false);
        for flag in flags.split(|b| b.is_ascii_whitespace()) {
            enter |= flag == b"1";
            leave |= flag == b"2";
        }
        if enter {
            let real_includer = self.stack.last().is_some_and(|top| !is_pseudo_file(top));
            if real_includer && !is_pseudo_file(marker) && !self.echo_pending {
                self.unechoed = true;
            }
            self.echo_pending = false;
            let includer = self
                .stack
                .last()
                .map_or_else(|| PathBuf::from("."), |top| folder_of(top));
            self.stack.push(marker.to_vec());
            return Some(includer);
        }
        if leave {
            self.echo_pending = false;
            self.stack.pop();
        }
        let depth = self.stack.len();
        match self.stack.last_mut() {
            None => self.stack.push(marker.to_vec()),
            Some(top) if is_pseudo_file(top) || (depth == 1 && is_pseudo_file(marker)) => {
                *top = marker.to_vec();
            }
            Some(_) => {}
        }
        None
    }

    /// Take an include directive that `-dI` wrote (see [`direct_rules::include_echo`]): a
    /// directive of the file the compiler is in, with its name after macro expansion. A
    /// pseudo file (`<built-in>`, the forced includes) is in the working folder `cwd`.
    pub fn echo(&mut self, cwd: &Path, include: direct_rules::IncludeDirective) {
        self.echo_pending = true;
        let holder = match self.stack.last() {
            Some(top) if !is_pseudo_file(top) => match path_of(top) {
                Some(path) => cwd.join(path),
                None => return,
            },
            _ => cwd.join("<built-in>"),
        };
        self.directives.push(Directives {
            path: holder,
            includes: vec![include],
            ..Directives::default()
        });
    }

    /// True when the text came back to the main file: preprocessed text that ends inside an
    /// include (partial output) is not modelled.
    pub fn back_at_the_main_file(&self) -> bool {
        self.stack.len() <= 1
    }
}

/// The folder of the file at `marker`, as the marker spells it: `.` for a pseudo file or a name
/// with no folder (clang spells a header beside `x.c` as `./h.h`).
fn folder_of(marker: &[u8]) -> PathBuf {
    if is_pseudo_file(marker) {
        return PathBuf::from(".");
    }
    match marker.iter().rposition(|&b| b == b'/') {
        None => PathBuf::from("."),
        Some(0) => PathBuf::from("/"),
        Some(end) => path_of(&marker[..end]).unwrap_or_else(|| PathBuf::from(".")),
    }
}

/// What the entry write records for the shadow check (see `PreprocessorCacheEntry::add_result`).
#[derive(Debug, Default)]
pub struct Shadows {
    /// The folders that the absent candidates name.
    pub folders: Vec<SearchFolder>,
    /// Per include file (as [`Entered::path`]).
    pub includes: HashMap<PathBuf, IncludeShadows>,
    /// The places of the probes (D-17): `(folder, spelling, present)`, an index in
    /// [`Shadows::folders`], a probed name, and whether that folder had a file of the name.
    /// A hit needs each to be the same.
    pub probes: BTreeSet<(usize, PathBuf, bool)>,
}

/// The shadow check of one include file.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct IncludeShadows {
    /// `(folder, spelling)`: an index in [`Shadows::folders`], and a name that no file had in
    /// that folder when the entry was written. A file there later can shadow the include.
    pub absent: BTreeSet<(usize, PathBuf)>,
    /// A marker spelled the file with a relative path (the working folder found it).
    pub relative: bool,
}

/// What a candidate is at write time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Candidate {
    /// No file (nothing, or a folder): a file there later is a change.
    Absent,
    /// A file that the compiler did not take (`#include_next`, or an angle include with a file
    /// of the name beside the includer).
    Present,
    /// A file made after the compile started: the preprocessor may have seen it or not.
    TooNew,
}

/// The shadow check of the files in `entered` (D-06): for each, every split of its marker
/// into a folder of the list and a spelling, and for each split every earlier folder in which
/// no file of that spelling exists (research section 6). `Err` names the rule that refuses the
/// entry: a marker that no folder splits, a framework path that cannot be mapped
/// (`include_not_modelled`), or a candidate made after `start` (`too_new`).
///
/// An include that a guard skips (`#pragma once`, or an include guard) leaves no line marker.
/// So each include with a literal name in `directives` (the source and each recorded file) is
/// checked too: a folder whose candidate for its name is a file that the compile entered is a
/// split, and the earlier folders of each split are recorded for that file. An include in a
/// skipped branch can only add places to check.
pub fn shadows(
    list: &SearchList,
    entered: &[Entered],
    directives: &[Directives],
    cwd: &Path,
    start: std::time::SystemTime,
) -> Result<Shadows, &'static str> {
    let mut walk = Walk {
        start: start.into(),
        unplaced: list.unplaced.len(),
        found: Shadows::default(),
        ids: HashMap::new(),
        seen: HashMap::new(),
        places: Places::default(),
        next_start: HashMap::new(),
        first_folders: HashMap::new(),
    };
    for file in entered {
        let includer = SearchFolder {
            path: file.includer_folder.clone(),
            framework: false,
        };
        let folders: Vec<&SearchFolder> = (list.unplaced.iter())
            .chain(std::iter::once(&includer))
            .chain(list.placed.iter())
            .collect();
        let splits = splits(&file.marker, &file.path, &folders, cwd, &mut walk.places)?;
        let relative = path_of(&file.marker).is_some_and(|marker| marker.is_relative());
        let include = walk.found.includes.entry(file.path.clone()).or_default();
        include.relative |= relative;
        for (k, spelling) in splits {
            walk.found_at(&file.path, k);
            walk.record_earlier(&folders, k, &spelling, &file.path, cwd)?;
        }
    }
    let mut recorded: HashMap<PathBuf, PathBuf> = HashMap::new();
    for file in entered {
        if let Some(place) = walk.places.file(&file.path) {
            recorded.entry(place).or_insert_with(|| file.path.clone());
        }
    }
    // What an include adds depends only on its spelling and, for a quoted include, on the
    // folder of its includer. Most spellings come again in many files (`<__config>` in each
    // header of libc++), so each is looked at once.
    let mut looked_at: HashSet<(Option<PathBuf>, PathBuf)> = HashSet::new();
    for file in directives {
        let Some(holder) = normalize_path(&file.path).parent().map(Path::to_owned) else {
            continue;
        };
        let includer = SearchFolder {
            path: holder,
            framework: false,
        };
        for include in &file.includes {
            let Some(spelling) = path_of(&include.name) else {
                continue;
            };
            let quoted = include.form == direct_rules::ProbeForm::Quoted && !include.next;
            if !looked_at.insert((quoted.then(|| includer.path.clone()), spelling.clone())) {
                continue;
            }
            let folders: Vec<&SearchFolder> = (list.unplaced.iter())
                .chain(quoted.then_some(&includer))
                .chain(list.placed.iter())
                .collect();
            let mut splits = vec![];
            for (k, folder) in folders.iter().enumerate() {
                let folder_path = cwd.join(&folder.path);
                if walk.below_no_folder(&folder_path, folder.framework, &spelling) {
                    continue;
                }
                for path in candidate_paths(&folder_path, folder.framework, &spelling) {
                    let place = walk.places.file(&path);
                    if let Some(target) = place.and_then(|place| recorded.get(&place)) {
                        splits.push((k, target.clone()));
                    }
                }
            }
            for (k, target) in splits {
                // In the list of the unplaced folders, the includer's folder and the placed
                // folders.
                let at = if quoted {
                    k
                } else {
                    k + usize::from(k >= walk.unplaced)
                };
                walk.found_at(&target, at);
                walk.record_earlier(&folders, k, &spelling, &target, cwd)?;
            }
        }
    }
    for file in directives {
        if file.probes.is_empty() {
            continue;
        }
        let Some(holder) = normalize_path(&file.path).parent().map(Path::to_owned) else {
            continue;
        };
        let includer = SearchFolder {
            path: holder,
            framework: false,
        };
        // `__has_include_next` starts after the folder where the file was found. Of all the
        // places where the compile found the file, the first gives the most folders. A file
        // found through no folder of the list (the source, or a file beside its includer)
        // makes the compiler search from the start.
        let next_start = walk.next_start.get(&file.path).copied().unwrap_or(0);
        for probe in &file.probes {
            let Some(spelling) = path_of(&probe.name) else {
                continue;
            };
            let next = probe.kind == direct_rules::ProbeKind::IncludeNext;
            let quoted = probe.form == direct_rules::ProbeForm::Quoted;
            let placed = &list.placed[if next { next_start } else { 0 }..];
            let folders: Vec<&SearchFolder> = (list.unplaced.iter())
                .chain(quoted.then_some(&includer))
                .chain(placed.iter())
                .collect();
            walk.record_probe(&folders, &spelling, next, cwd)?;
        }
    }
    Ok(walk.found)
}

/// The state of [`shadows`]: what it found, and what it knows of the files and folders.
struct Walk {
    start: Timestamp,
    unplaced: usize,
    found: Shadows,
    ids: HashMap<SearchFolder, usize>,
    seen: HashMap<PathBuf, Candidate>,
    places: Places,
    /// Per entered file, the first placed folder after the first folder where the compile
    /// found it: where its `__has_include_next` starts.
    next_start: HashMap<PathBuf, usize>,
    /// Whether a first folder of a spelling is a folder (see [`first_part`]).
    first_folders: HashMap<PathBuf, bool>,
}

impl Walk {
    /// The file `path` was found at `folders[k]` of a list of the unplaced folders, the
    /// includer's folder and the placed folders: its `__has_include_next` starts at the placed
    /// folder after it, or at the start for an unplaced folder or the includer's folder.
    fn found_at(&mut self, path: &Path, k: usize) {
        let start = k.saturating_sub(self.unplaced);
        let entry = self.next_start.entry(path.to_owned()).or_insert(start);
        *entry = (*entry).min(start);
    }

    /// The index of `folder` in [`Shadows::folders`], added when new.
    fn folder_id(&mut self, folder: &SearchFolder) -> usize {
        if let Some(id) = self.ids.get(folder) {
            return *id;
        }
        self.found.folders.push(folder.clone());
        self.ids.insert(folder.clone(), self.ids.len());
        self.ids.len() - 1
    }

    /// Whether `folder` holds no file of `spelling` because the first folder of the spelling
    /// is not there in it (see [`first_part`]): one stat for all the spellings below it.
    fn below_no_folder(&mut self, folder: &Path, framework: bool, spelling: &Path) -> bool {
        let Some(first) = first_part(spelling) else {
            return false;
        };
        let path = first_folder(folder, framework, first);
        !*self
            .first_folders
            .entry(path)
            .or_insert_with_key(|path| is_folder(path))
    }

    /// What the file at `path` is, from the memo of this walk.
    fn state(&mut self, path: &Path) -> Candidate {
        match self.seen.get(path) {
            Some(state) => *state,
            None => {
                let state = candidate(path, self.start);
                self.seen.insert(path.to_owned(), state);
                state
            }
        }
    }

    /// A probe of `spelling` over `folders` in their order: each folder up to the first that
    /// has a file of the name is recorded with its answer (absent, or present for that last
    /// one). The answer of the probe is the same while these are. `all` records every folder:
    /// for `__has_include_next`, whose start is only known to be at or after the first folder.
    /// A candidate made after the compile started refuses the entry (`too_new`).
    fn record_probe(
        &mut self,
        folders: &[&SearchFolder],
        spelling: &Path,
        all: bool,
        cwd: &Path,
    ) -> Result<(), &'static str> {
        for folder in folders {
            let folder_path = cwd.join(&folder.path);
            let paths = candidate_paths(&folder_path, folder.framework, spelling);
            if paths.is_empty() {
                continue;
            }
            let mut present = false;
            // With no first folder, every candidate is absent.
            let paths = if self.below_no_folder(&folder_path, folder.framework, spelling) {
                vec![]
            } else {
                paths
            };
            for path in paths {
                match self.state(&path) {
                    Candidate::Absent => {}
                    Candidate::Present => present = true,
                    Candidate::TooNew => {
                        debug!("a probed file is too new: {spelling:?}");
                        return Err(direct_rules::TOO_NEW);
                    }
                }
            }
            let id = self.folder_id(folder);
            self.found.probes.insert((id, spelling.to_owned(), present));
            if present && !all {
                break;
            }
        }
        Ok(())
    }

    /// For the split at `folders[k]` of the spelling `spelling` of the include `include`, record
    /// each earlier folder that has no file of that name. An unplaced folder is earlier than
    /// every other folder, and every folder is earlier than it.
    fn record_earlier(
        &mut self,
        folders: &[&SearchFolder],
        k: usize,
        spelling: &Path,
        include: &Path,
        cwd: &Path,
    ) -> Result<(), &'static str> {
        let earlier: Vec<usize> = if k < self.unplaced {
            (0..folders.len()).filter(|&j| j != k).collect()
        } else {
            (0..k).collect()
        };
        for j in earlier {
            let folder = folders[j];
            let folder_path = cwd.join(&folder.path);
            let paths = candidate_paths(&folder_path, folder.framework, spelling);
            if paths.is_empty() {
                continue;
            }
            let mut absent = true;
            // With no first folder, every candidate is absent.
            let paths = if self.below_no_folder(&folder_path, folder.framework, spelling) {
                vec![]
            } else {
                paths
            };
            for path in paths {
                match self.state(&path) {
                    Candidate::Absent => {}
                    Candidate::Present => absent = false,
                    Candidate::TooNew => {
                        debug!("a file of the search list is too new: {spelling:?}");
                        return Err(direct_rules::TOO_NEW);
                    }
                }
            }
            if absent {
                let id = self.folder_id(folder);
                let shadows = self.found.includes.entry(include.to_owned()).or_default();
                shadows.absent.insert((id, spelling.to_owned()));
            }
        }
        Ok(())
    }
}

/// What the file at `path` is when the entry is written.
fn candidate(path: &Path, start: Timestamp) -> Candidate {
    match std::fs::metadata(path) {
        Ok(meta) if !meta.is_dir() => {
            let modified = meta.modified().ok().map(Timestamp::from);
            let changed = meta.ctime_or_creation().ok();
            if modified.is_some_and(|t| t >= start) || changed.is_some_and(|t| t >= start) {
                Candidate::TooNew
            } else {
                Candidate::Present
            }
        }
        _ => Candidate::Absent,
    }
}

/// Every way the marker `marker` of the file `path` can be a folder of `folders` and a
/// spelling: the marker is the folder as spelled, a separator and the spelling; or, for the
/// same file under another spelling (the compiler names a file by its first spelling), the
/// folder (from `cwd`, normalized, or resolved as in [`Places`]) holds `path`. A framework
/// folder gives the spelling `X/Y` for `X.framework/Headers/Y`. No split, or a framework path
/// of another form, is not modelled.
fn splits(
    marker: &[u8],
    path: &Path,
    folders: &[&SearchFolder],
    cwd: &Path,
    places: &mut Places,
) -> Result<Vec<(usize, PathBuf)>, &'static str> {
    let mut found = BTreeSet::new();
    let normalized = normalize_path(path);
    let place = places.file(&normalized);
    for (k, folder) in folders.iter().enumerate() {
        let mut rests = vec![];
        rests.extend(raw_rest(marker, &folder.path));
        let normal_folder = normalize_path(&cwd.join(&folder.path));
        let resolved_folder = places.folder(&normal_folder);
        let pairs = [
            (Some(&normalized), Some(&normal_folder)),
            (place.as_ref(), resolved_folder.as_ref()),
        ];
        for (file, holder) in pairs {
            if let (Some(file), Some(holder)) = (file, holder)
                && let Ok(rest) = file.strip_prefix(holder)
                && !rest.as_os_str().is_empty()
            {
                rests.push(rest.to_owned());
            }
        }
        for rest in rests {
            if !folder.framework {
                found.insert((k, rest));
                continue;
            }
            match framework_spelling(&rest) {
                Some(spelling) => found.insert((k, spelling)),
                None => {
                    debug!("{rest:?} in the framework folder {folder:?} is not modelled");
                    return Err(direct_rules::INCLUDE_NOT_MODELLED);
                }
            };
        }
    }
    if found.is_empty() {
        debug!(
            "no folder of the search list holds {}",
            String::from_utf8_lossy(marker)
        );
        return Err(direct_rules::INCLUDE_NOT_MODELLED);
    }
    Ok(found.into_iter().collect())
}

/// The rest of `marker` after the folder `folder` as spelled and a separator.
fn raw_rest(marker: &[u8], folder: &Path) -> Option<PathBuf> {
    let folder = trimmed(folder.as_os_str().as_encoded_bytes());
    let rest = if folder == b"/" {
        marker.strip_prefix(b"/")?
    } else {
        marker.strip_prefix(folder)?.strip_prefix(b"/")?
    };
    let start = rest.iter().position(|&b| b != b'/')?;
    path_of(&rest[start..])
}

/// `X/Y` for `X.framework/Headers/Y` or `X.framework/PrivateHeaders/Y`.
fn framework_spelling(rest: &Path) -> Option<PathBuf> {
    let mut parts = rest.components();
    let Some(Component::Normal(bundle)) = parts.next() else {
        return None;
    };
    let name = bundle.to_str()?.strip_suffix(".framework")?;
    match parts.next() {
        Some(Component::Normal(dir)) if dir == "Headers" || dir == "PrivateHeaders" => {}
        _ => return None,
    }
    let header = parts.as_path();
    if name.is_empty() || header.as_os_str().is_empty() {
        return None;
    }
    Some(Path::new(name).join(header))
}

/// The first part `X` of a spelling `X/...` of more than one part. A file of the spelling can
/// only be in a folder that holds a folder `X` (see [`first_folder`]): where that is not there,
/// no candidate of the spelling is a file, so one stat answers for all the spellings below it.
/// None for a spelling with a `..` part: Windows resolves `X/../y.h` with no folder `X`.
pub fn first_part(spelling: &Path) -> Option<&OsStr> {
    if spelling
        .components()
        .any(|part| part == Component::ParentDir)
    {
        return None;
    }
    let mut parts = spelling.components();
    match (parts.next(), parts.next()) {
        (Some(Component::Normal(first)), Some(_)) => Some(first),
        _ => None,
    }
}

/// The folder that `folder` must hold for a spelling whose first part is `first` (see
/// [`first_part`]): `folder/X`, or `folder/X.framework` for a framework folder (see
/// [`candidate_paths`]).
pub fn first_folder(folder: &Path, framework: bool, first: &OsStr) -> PathBuf {
    if framework {
        let mut bundle = first.to_owned();
        bundle.push(".framework");
        folder.join(bundle)
    } else {
        folder.join(first)
    }
}

/// Whether `path` is a folder now (a symbolic link to a folder is one).
pub fn is_folder(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| meta.is_dir())
}

/// The paths at which the folder `folder` holds the spelling `spelling`: `folder/spelling`, or
/// for a framework folder `folder/X.framework/Headers/Y` and `.../PrivateHeaders/Y` for the
/// spelling `X/Y` (none for a spelling of one part).
pub fn candidate_paths(folder: &Path, framework: bool, spelling: &Path) -> Vec<PathBuf> {
    if !framework {
        return vec![folder.join(spelling)];
    }
    let mut parts = spelling.components();
    let Some(Component::Normal(name)) = parts.next() else {
        return vec![];
    };
    let header = parts.as_path();
    if header.as_os_str().is_empty() {
        return vec![];
    }
    let mut bundle = name.to_owned();
    bundle.push(".framework");
    let bundle = folder.join(bundle);
    ["Headers", "PrivateHeaders"]
        .iter()
        .map(|dir| bundle.join(dir).join(header))
        .collect()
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
            missing: vec![],
            predefined: vec![],
        }
    }

    /// The `-E -v` text of `gcc -E -v -x c /dev/null` (GCC 13, Ubuntu 24.04).
    const GCC_VERBOSE: &str = "\
Using built-in specs.
COLLECT_GCC=gcc
Target: x86_64-linux-gnu
gcc version 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04)
 /usr/libexec/gcc/x86_64-linux-gnu/13/cc1 -E -quiet -v -imultiarch x86_64-linux-gnu /dev/null
ignoring nonexistent directory \"/usr/local/include/x86_64-linux-gnu\"
ignoring nonexistent directory \"/usr/lib/gcc/x86_64-linux-gnu/13/include-fixed/x86_64-linux-gnu\"
ignoring nonexistent directory \"/usr/lib/gcc/x86_64-linux-gnu/13/include-fixed\"
ignoring nonexistent directory \"/usr/lib/gcc/x86_64-linux-gnu/13/../../../../x86_64-linux-gnu/include\"
#include \"...\" search starts here:
#include <...> search starts here:
 /usr/lib/gcc/x86_64-linux-gnu/13/include
 /usr/local/include
 /usr/include/x86_64-linux-gnu
 /usr/include
End of search list.
";

    #[test]
    fn the_missing_folders_are_read_from_the_verbose_output() {
        let gcc = BuiltinFolders::parse(GCC_VERBOSE.as_bytes()).expect("a list");
        let gcc_lib = "/usr/lib/gcc/x86_64-linux-gnu/13";
        assert_eq!(
            gcc.missing,
            vec![
                folder("/usr/local/include/x86_64-linux-gnu", false),
                folder(&format!("{gcc_lib}/include-fixed/x86_64-linux-gnu"), false),
                folder(&format!("{gcc_lib}/include-fixed"), false),
                folder(
                    &format!("{gcc_lib}/../../../../x86_64-linux-gnu/include"),
                    false
                ),
            ]
        );
        assert_eq!(gcc.angle.len(), 4);
        let clang = CLANG_VERBOSE.replace(
            "ignoring nonexistent directory \"/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/local/include\"\n",
            "ignoring nonexistent directory \"/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/local/include\"\n\
             ignoring nonexistent directory \"/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/Library/Frameworks\"\n",
        );
        let clang = BuiltinFolders::parse(clang.as_bytes()).expect("a list");
        let sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk";
        assert_eq!(
            clang.missing,
            vec![
                folder(
                    "/Library/Developer/CommandLineTools/usr/bin/../include/c++/v1",
                    false
                ),
                folder(&format!("{sdk}/usr/local/include"), false),
                folder(&format!("{sdk}/Library/Frameworks"), true),
                folder(&format!("{sdk}/Library/Frameworks"), false),
            ]
        );
        // A missing folder is unplaced: a hit checks it before every folder. A user folder of
        // the same spelling is not there two times.
        let list = SearchList::new(&gcc, vec!["/usr/local/include/x86_64-linux-gnu/".into()]);
        assert_eq!(list.unplaced.len(), 4);
        assert_eq!(
            list.unplaced[0].path,
            Path::new("/usr/local/include/x86_64-linux-gnu")
        );
    }

    /// WR-04: a header made later in a folder that did not exist at the `-E -v` run is a place
    /// that the shadow check records.
    #[test]
    fn a_missing_builtin_folder_is_checked_for_shadows() {
        let dir = tempfile::TempDir::new().unwrap();
        let cwd = dir.path();
        std::fs::create_dir_all(cwd.join("inc")).unwrap();
        std::fs::write(cwd.join("inc/z.h"), "z").unwrap();
        let mut builtin = folders(&["inc"]);
        let missing = cwd.join("later");
        builtin.missing = vec![folder(missing.to_str().unwrap(), false)];
        let list = SearchList::new(&builtin, vec![]);
        let z = cwd.join("inc/z.h");
        let files = [entered("inc/z.h", "src", z.to_str().unwrap())];
        let found = shadows(&list, &files, &[], cwd, std::time::SystemTime::now()).unwrap();
        let absent = &found.includes[&z].absent;
        let folders: Vec<&Path> = (absent.iter())
            .map(|(k, _)| found.folders[*k].path.as_path())
            .collect();
        assert!(folders.contains(&missing.as_path()), "{folders:?}");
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
        for name in [
            "DEVELOPER_DIR",
            "TOOLCHAINS",
            "GCC_EXEC_PREFIX",
            "COMPILER_PATH",
        ] {
            assert_ne!(
                base,
                at(&env(&[("SDKROOT", "/sdk"), ("CPATH", "/c"), (name, "/x")])),
                "{name}"
            );
        }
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
    fn the_probe_runs_the_compiler_with_e_v_and_dm() {
        let creator = new_creator();
        let seen = Arc::new(std::sync::Mutex::new(vec![]));
        let seen_by_run = seen.clone();
        next_command_calls(&creator, move |args| {
            seen_by_run.lock().unwrap().push(args.to_vec());
            Ok(MockChild::new(
                exit_status(0),
                "#define __STDC__ 1\n#define unix 1\n#define __has_x(a) a\n#define __STDC__ 1\n",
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
        let found = found.expect("the run gives a search list");
        let parsed = BuiltinFolders::parse(CLANG_VERBOSE.as_bytes()).unwrap();
        assert_eq!(found.quote, parsed.quote);
        assert_eq!(found.angle, parsed.angle);
        let predefined: Vec<_> = (found.predefined.iter())
            .map(|name| String::from_utf8_lossy(name).into_owned())
            .collect();
        assert_eq!(predefined, ["__STDC__", "__has_x", "unix"]);
        let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
        assert_eq!(
            *seen.lock().unwrap(),
            vec![os(&["-Iinc1", "-x", "c++", "-E", "-v", "-dM", null])]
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

    fn placed(paths: &[&str]) -> SearchList {
        SearchList::new(&folders(paths), vec![])
    }

    fn entered(marker: &str, includer: &str, path: &str) -> Entered {
        Entered {
            marker: marker.as_bytes().to_vec(),
            includer_folder: PathBuf::from(includer),
            path: PathBuf::from(path),
        }
    }

    /// The splits of `marker` (the file `path`) in `list` for a file included from
    /// `includer`, as (folder, spelling) with the folder as spelled.
    fn splits_of(
        list: &SearchList,
        includer: &str,
        marker: &str,
        path: &str,
    ) -> Vec<(String, String)> {
        let includer = SearchFolder {
            path: PathBuf::from(includer),
            framework: false,
        };
        let folders: Vec<&SearchFolder> = (list.unplaced.iter())
            .chain(std::iter::once(&includer))
            .chain(list.placed.iter())
            .collect();
        let found = splits(
            marker.as_bytes(),
            Path::new(path),
            &folders,
            Path::new("/w"),
            &mut Places::default(),
        );
        found
            .unwrap()
            .into_iter()
            .map(|(k, spelling)| {
                let folder = folders[k].path.display().to_string();
                (folder, spelling.display().to_string())
            })
            .collect()
    }

    fn pairs(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect()
    }

    /// Every folder that prefixes a marker is a split (research section 6): a nested `-I`
    /// folder and its parent both hold `inc/sub/x.h`.
    #[test]
    fn every_folder_that_prefixes_a_marker_is_a_split() {
        let list = placed(&["inc", "inc/sub"]);
        let found = splits_of(&list, "src", "inc/sub/x.h", "/w/inc/sub/x.h");
        assert_eq!(found, pairs(&[("inc", "sub/x.h"), ("inc/sub", "x.h")]));
    }

    /// Clang spells a header found through `-I./inc2` as `./inc2/a.h` (experiment E7), and a
    /// quoted include with `..` from `src` as `src/../x/xx.h`.
    #[test]
    fn markers_split_as_the_compiler_spells_them() {
        let list = placed(&["inc1", "./inc2"]);
        let found = splits_of(&list, "src", "./inc2/a.h", "/w/inc2/a.h");
        assert_eq!(found, pairs(&[("./inc2", "a.h")]));

        let list = placed(&["x"]);
        let found = splits_of(&list, "src", "src/../x/xx.h", "/w/x/xx.h");
        assert_eq!(found, pairs(&[("src", "../x/xx.h"), ("x", "xx.h")]));
    }

    /// The compiler names a file by its first spelling, so a later include of the same file
    /// through another folder has the first marker: the folders that hold the file give a
    /// split too.
    #[test]
    fn a_folder_that_holds_the_file_is_a_split_for_any_marker() {
        let list = placed(&["inc0", "/w/inc"]);
        let found = splits_of(&list, "src", "src/../inc/g.h", "/w/src/../inc/g.h");
        assert_eq!(found, pairs(&[("src", "../inc/g.h"), ("/w/inc", "g.h")]));
    }

    #[test]
    fn an_include_with_no_split_is_not_modelled() {
        let list = placed(&["inc"]);
        let file = entered("/elsewhere/x.h", "src", "/elsewhere/x.h");
        let found = shadows(
            &list,
            &[file],
            &[],
            Path::new("/w"),
            std::time::SystemTime::now(),
        );
        assert_eq!(
            found.unwrap_err(),
            crate::compiler::direct_rules::INCLUDE_NOT_MODELLED
        );
    }

    /// The absent candidates of `file`, as (folder as spelled, spelling).
    fn absent_of(found: &Shadows, file: &Path) -> Vec<(String, String)> {
        let mut absent: Vec<_> = found.includes[file]
            .absent
            .iter()
            .map(|(id, spelling)| {
                let folder = found.folders[*id].path.display().to_string();
                (folder, spelling.display().to_string())
            })
            .collect();
        absent.sort();
        absent
    }

    /// A split earlier than which every folder is checked: `#3110` (`-Iinc1 -Iinc2`) and the
    /// includer's folder. A candidate that exists and is older than the compile is a file the
    /// compiler did not take (`#include_next`): not recorded. One made after the start of the
    /// compile refuses the entry.
    #[test]
    fn earlier_folders_without_the_file_are_recorded() {
        let dir = tempfile::TempDir::new().unwrap();
        let cwd = dir.path();
        for name in ["inc1", "inc2/v.h", "src/n.h", "inc2/n.h"] {
            let path = cwd.join(name);
            if name.ends_with(".h") {
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(&path, name).unwrap();
            } else {
                std::fs::create_dir_all(&path).unwrap();
            }
        }
        let list = placed(&["inc1", "inc2"]);
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        let v = cwd.join("inc2/v.h");
        let n = cwd.join("inc2/n.h");
        let files = [
            entered("inc2/v.h", "src", v.to_str().unwrap()),
            entered("inc2/n.h", "src", n.to_str().unwrap()),
        ];
        let found = shadows(&list, &files, &[], cwd, later).unwrap();
        assert_eq!(
            absent_of(&found, &v),
            pairs(&[("inc1", "v.h"), ("src", "v.h")])
        );
        assert_eq!(absent_of(&found, &n), pairs(&[("inc1", "n.h")]));
        assert!(found.includes[&v].relative);

        let earlier = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
        let found = shadows(&list, &files, &[], cwd, earlier);
        assert_eq!(found.unwrap_err(), crate::compiler::direct_rules::TOO_NEW);
    }

    fn tree(cwd: &Path, files: &[&str]) {
        for name in files {
            std::fs::create_dir_all(cwd.join(name).parent().unwrap()).unwrap();
            std::fs::write(cwd.join(name), name).unwrap();
        }
    }

    /// A folder spelled in another way than the working folder (`/tmp` and `/private/tmp`, or
    /// `/var` and `/private/var` for the temporary folder of a Mac) holds the file of a marker
    /// that has the first spelling, with a `..` in it.
    #[test]
    fn a_folder_resolved_another_way_holds_the_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let cwd = dir.path();
        tree(cwd, &["inc/g.h", "inc0/.keep"]);
        let inc = std::fs::canonicalize(cwd.join("inc")).unwrap();
        let list = placed(&["inc0", inc.to_str().unwrap()]);
        let g = cwd.join("src/../inc/g.h");
        let file = entered("src/../inc/g.h", "src", g.to_str().unwrap());
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        let found = shadows(&list, &[file], &[], cwd, later).unwrap();
        assert_eq!(
            absent_of(&found, &g),
            pairs(&[("inc0", "g.h"), ("src", "g.h")])
        );
    }

    /// An include that a guard skips has no marker: its directive gives the splits. Here
    /// `src/s.c` includes `a.h` and `val.h` (both in `inc`), and `inc/a.h` includes `val.h`
    /// first, so the only marker of `val.h` has the includer `inc`. The quoted include of the
    /// source checks `src/val.h`; an angle include does not check the includer's folder; an
    /// include of a file that the compile did not enter adds nothing.
    #[test]
    fn a_skipped_include_is_checked_from_its_directive() {
        use crate::compiler::direct_rules::{IncludeDirective, ProbeForm};
        let dir = tempfile::TempDir::new().unwrap();
        let cwd = dir.path();
        tree(
            cwd,
            &["inc/a.h", "inc/val.h", "inc/b.h", "src/s.c", "other/c.h"],
        );
        let list = placed(&["inc"]);
        let (a, val) = (cwd.join("inc/a.h"), cwd.join("inc/val.h"));
        let files = [
            entered("inc/a.h", "src", a.to_str().unwrap()),
            entered("inc/val.h", "inc", val.to_str().unwrap()),
        ];
        let include = |form, name: &str| IncludeDirective {
            next: false,
            form,
            name: name.as_bytes().to_vec(),
        };
        let directives = [
            Directives {
                path: cwd.join("src/s.c"),
                includes: vec![
                    include(ProbeForm::Quoted, "a.h"),
                    include(ProbeForm::Quoted, "val.h"),
                    include(ProbeForm::Angle, "val.h"),
                    include(ProbeForm::Quoted, "c.h"),
                ],
                ..Directives::default()
            },
            Directives {
                path: a.clone(),
                includes: vec![include(ProbeForm::Quoted, "val.h")],
                ..Directives::default()
            },
        ];
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        let found = shadows(&list, &files, &directives, cwd, later).unwrap();
        let src = normalize_path(&cwd.join("src")).display().to_string();
        assert_eq!(absent_of(&found, &val), pairs(&[(src.as_str(), "val.h")]));
        assert_eq!(
            absent_of(&found, &a),
            pairs(&[(src.as_str(), "a.h"), ("src", "a.h")])
        );
    }

    /// The probes of `found`, as (folder as spelled, spelling, present), sorted.
    fn probes_of(found: &Shadows) -> Vec<(String, String, bool)> {
        let mut probes: Vec<_> = (found.probes.iter())
            .map(|(id, spelling, present)| {
                let folder = found.folders[*id].path.display().to_string();
                (folder, spelling.display().to_string(), *present)
            })
            .collect();
        probes.sort();
        probes
    }

    fn probe(kind: direct_rules::ProbeKind, form: direct_rules::ProbeForm, name: &str) -> Probe {
        Probe {
            kind,
            form,
            name: name.as_bytes().to_vec(),
        }
    }

    use direct_rules::Probe;
    use direct_rules::ProbeForm::{Angle, Quoted};
    use direct_rules::ProbeKind::{Include, IncludeNext};

    /// D-17: a quoted probe looks in the folder of its file first, then in the list; an angle
    /// probe only in the list. A probe that finds nothing records every folder as absent. One
    /// that finds its name records the folders up to that one, and the found one as present.
    #[test]
    fn a_probe_records_the_folders_it_looked_at() {
        let dir = tempfile::TempDir::new().unwrap();
        let cwd = dir.path();
        tree(cwd, &["inc/a.h", "extra/found.h", "last/found.h"]);
        let list = placed(&["inc", "extra", "last"]);
        let a = cwd.join("inc/a.h");
        let files = [entered("inc/a.h", "src", a.to_str().unwrap())];
        let directives = [Directives {
            path: a.clone(),
            probes: vec![
                probe(Include, Quoted, "opt.h"),
                probe(Include, Angle, "sys/opt.h"),
                probe(Include, Angle, "found.h"),
            ],
            ..Directives::default()
        }];
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        let found = shadows(&list, &files, &directives, cwd, later).unwrap();
        let holder = normalize_path(&cwd.join("inc")).display().to_string();
        let wanted: Vec<(String, String, bool)> = [
            (holder.as_str(), "opt.h", false),
            ("extra", "found.h", true),
            ("extra", "opt.h", false),
            ("extra", "sys/opt.h", false),
            ("inc", "found.h", false),
            ("inc", "opt.h", false),
            ("inc", "sys/opt.h", false),
            ("last", "opt.h", false),
            ("last", "sys/opt.h", false),
        ]
        .iter()
        .map(|(f, s, p)| (f.to_string(), s.to_string(), *p))
        .collect();
        let mut wanted = wanted;
        wanted.sort();
        assert_eq!(probes_of(&found), wanted);
    }

    /// `__has_include_next` starts after the first folder where the compile found the file of
    /// the probe (`d`, where `d/sub/w.h` is `sub/w.h`, before `d/sub`), and records every
    /// folder from there, also after a found one. In the source (found through no folder), it
    /// starts at the first folder.
    #[test]
    fn has_include_next_starts_after_the_folder_of_its_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let cwd = dir.path();
        tree(cwd, &["d/sub/w.h", "e/w.h", "s.c"]);
        std::fs::create_dir_all(cwd.join("f")).unwrap();
        let list = placed(&["d", "d/sub", "e", "f"]);
        let w = cwd.join("d/sub/w.h");
        let files = [entered("d/sub/w.h", "src", w.to_str().unwrap())];
        let next = |path: PathBuf| Directives {
            path,
            probes: vec![probe(IncludeNext, Angle, "w.h")],
            ..Directives::default()
        };
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        let found = shadows(&list, &files, &[next(w.clone())], cwd, later).unwrap();
        let wanted = |rows: &[(&str, bool)]| -> Vec<(String, String, bool)> {
            (rows.iter())
                .map(|(f, p)| (f.to_string(), "w.h".to_string(), *p))
                .collect()
        };
        assert_eq!(
            probes_of(&found),
            wanted(&[("d/sub", true), ("e", true), ("f", false)])
        );

        let found = shadows(&list, &[], &[next(cwd.join("s.c"))], cwd, later).unwrap();
        assert_eq!(
            probes_of(&found),
            wanted(&[("d", false), ("d/sub", true), ("e", true), ("f", false)])
        );
    }

    /// A probed name made after the compile started: the preprocessor may have seen it or
    /// not, so no entry (`too_new`).
    #[test]
    fn a_probed_file_made_after_the_start_gives_no_entry() {
        let dir = tempfile::TempDir::new().unwrap();
        let cwd = dir.path();
        tree(cwd, &["inc/opt.h", "s.c"]);
        let list = placed(&["inc"]);
        let directives = [Directives {
            path: cwd.join("s.c"),
            probes: vec![probe(Include, Angle, "opt.h")],
            ..Directives::default()
        }];
        let earlier = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
        let found = shadows(&list, &[], &directives, cwd, earlier);
        assert_eq!(found.unwrap_err(), direct_rules::TOO_NEW);
    }

    /// `-dI`: an include directive before an entered file is its trace. A file that a real
    /// file includes with no such line before it means that `-dI` did not run; a forced include
    /// (from `<built-in>` or `<command-line>`) has none with GCC. Each directive belongs to the
    /// file that the compiler is in, a pseudo file to the working folder.
    #[test]
    fn each_include_needs_a_directive_of_dash_d_i() {
        use direct_rules::IncludeDirective;
        let include = |name: &str| IncludeDirective {
            next: false,
            form: Quoted,
            name: name.as_bytes().to_vec(),
        };
        let cwd = Path::new("/w");
        let mut markers = Markers::default();
        markers.line(b"src/x.c", b"");
        markers.line(b"<command-line>", b"1");
        markers.line(b"/usr/include/stdc-predef.h", b"1 3 4");
        markers.line(b"<command-line>", b"2");
        markers.line(b"src/x.c", b"");
        markers.echo(cwd, include("a.h"));
        markers.line(b"src/x.c", b"");
        markers.line(b"inc/a.h", b"1");
        markers.echo(cwd, include("val.h"));
        markers.line(b"inc/a.h", b"2");
        assert!(!markers.unechoed);
        let holders: Vec<_> = (markers.directives.iter())
            .map(|d| {
                (
                    d.path.clone(),
                    String::from_utf8_lossy(&d.includes[0].name).into_owned(),
                )
            })
            .collect();
        assert_eq!(
            holders,
            [
                (PathBuf::from("/w/src/x.c"), "a.h".to_owned()),
                (PathBuf::from("/w/inc/a.h"), "val.h".to_owned()),
            ]
        );
        markers.line(b"inc/b.h", b"1");
        assert!(markers.unechoed);
    }

    /// Two folders whose order is not known (in the arguments, not in the `-E -v` list) are
    /// each checked against the other, and against every placed folder.
    #[test]
    fn unplaced_folders_are_each_checked_against_the_other() {
        let dir = tempfile::TempDir::new().unwrap();
        let cwd = dir.path();
        for name in ["b/w.h", "c/v.h", "inc/u.h"] {
            std::fs::create_dir_all(cwd.join(name).parent().unwrap()).unwrap();
            std::fs::write(cwd.join(name), name).unwrap();
        }
        let list = SearchList::new(&folders(&["inc"]), vec!["b".into(), "c/".into()]);
        assert_eq!(list.unplaced.len(), 2);
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        let (v, w, u) = (cwd.join("c/v.h"), cwd.join("b/w.h"), cwd.join("inc/u.h"));
        let files = [
            entered("c/v.h", "src", v.to_str().unwrap()),
            entered("b/w.h", "src", w.to_str().unwrap()),
            entered("inc/u.h", "src", u.to_str().unwrap()),
        ];
        let found = shadows(&list, &files, &[], cwd, later).unwrap();
        let v_absent = pairs(&[("b", "v.h"), ("inc", "v.h"), ("src", "v.h")]);
        assert_eq!(absent_of(&found, &v), v_absent);
        let w_absent = pairs(&[("c/", "w.h"), ("inc", "w.h"), ("src", "w.h")]);
        assert_eq!(absent_of(&found, &w), w_absent);
        let u_absent = pairs(&[("b", "u.h"), ("c/", "u.h"), ("src", "u.h")]);
        assert_eq!(absent_of(&found, &u), u_absent);
    }

    #[test]
    fn the_folders_of_the_arguments_and_the_environment() {
        let args = os(&[
            "-Iinc",
            "-I",
            "dir2",
            "-isystem",
            "sys",
            "-iquote",
            "q",
            "-idirafter",
            "after",
            "-isystemsys2",
            "-include",
            "cfg.h",
            "-DX=1",
        ]);
        let env = [
            ("CPATH".into(), "a::b".into()),
            ("CPLUS_INCLUDE_PATH".into(), "cpp".into()),
            ("PATH".into(), "/bin".into()),
        ];
        let found: Vec<_> = user_folders(&args, &env)
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        let wanted = [
            "inc", "dir2", "sys", "q", "after", "sys2", "a", ".", "b", "cpp",
        ];
        assert_eq!(found, wanted);
    }

    /// The includer of each entered file, from the clang text of experiment E7 (a forced
    /// include from `<built-in>`, nested includes, and a `#line` name that is not a folder of
    /// the includes) and from a GCC preamble (`<built-in>` and `<command-line>` with no flag).
    #[test]
    fn the_includer_of_each_entered_file() {
        let clang = "\
# 1 \"src/x.c\"
# 1 \"<built-in>\" 1
# 1 \"<built-in>\" 3
# 445 \"<built-in>\" 3
# 1 \"<command line>\" 1
# 1 \"<built-in>\" 2
# 1 \"inc1/cfg.h\" 1
# 2 \"<built-in>\" 2
# 1 \"src/x.c\" 2
# 10 \"other/y.c\"
# 1 \"./inc2/val.h\" 1
# 11 \"other/y.c\" 2
# 1 \"./inc2/a.h\" 1
# 1 \"./inc2/sub/b.h\" 1 3
# 2 \"./inc2/a.h\" 2
# 1 \"x.h\" 1
# 1 \"./y.h\" 1
# 2 \"x.h\" 2
";
        let gcc = "\
# 0 \"x.c\"
# 0 \"<built-in>\"
# 0 \"<command-line>\"
# 1 \"/usr/include/stdc-predef.h\" 1 3 4
# 0 \"<command-line>\" 2
# 1 \"x.c\"
# 1 \"inc/a.h\" 1
# 2 \"x.c\" 2
";
        let wanted_clang = [
            ("<built-in>", "src"),
            ("<command line>", "."),
            ("inc1/cfg.h", "."),
            ("./inc2/val.h", "src"),
            ("./inc2/a.h", "src"),
            ("./inc2/sub/b.h", "./inc2"),
            ("x.h", "./inc2"),
            ("./y.h", "."),
        ];
        let wanted_gcc = [("/usr/include/stdc-predef.h", "."), ("inc/a.h", ".")];
        for (text, wanted, balanced) in [
            (clang, &wanted_clang[..], false),
            (gcc, &wanted_gcc[..], true),
        ] {
            let mut markers = Markers::default();
            let mut found = vec![];
            for line in text.lines() {
                let (_, rest) = line.split_once('"').unwrap();
                let (marker, flags) = rest.split_once('"').unwrap();
                if let Some(includer) = markers.line(marker.as_bytes(), flags.as_bytes()) {
                    found.push((marker.to_owned(), includer.display().to_string()));
                }
            }
            assert_eq!(found, pairs(wanted));
            // The clang text stops inside `./inc2/a.h`, as a partial output would.
            assert_eq!(markers.back_at_the_main_file(), balanced);
        }
    }

    /// A header under a framework folder has the spelling `X/Y`; an earlier framework folder
    /// is checked as `X.framework/Headers/Y` and `.../PrivateHeaders/Y`, an earlier plain
    /// folder as `X/Y`.
    #[test]
    fn a_framework_marker_has_the_spelling_x_slash_y() {
        let mut list = placed(&["/usr/local/include"]);
        list.placed.push(SearchFolder {
            path: "/F1".into(),
            framework: true,
        });
        list.placed.push(SearchFolder {
            path: "/F2".into(),
            framework: true,
        });
        let marker = "/F2/Foo.framework/Headers/Bar.h";
        let found = splits_of(&list, "src", marker, marker);
        assert_eq!(found, pairs(&[("/F2", "Foo/Bar.h")]));
        let private = "/F2/Foo.framework/PrivateHeaders/Bar.h";
        assert_eq!(
            splits_of(&list, "src", private, private),
            pairs(&[("/F2", "Foo/Bar.h")])
        );

        let spelling = Path::new("Foo/Bar.h");
        let framework = candidate_paths(Path::new("/F1"), true, spelling);
        let wanted: Vec<PathBuf> = vec![
            "/F1/Foo.framework/Headers/Bar.h".into(),
            "/F1/Foo.framework/PrivateHeaders/Bar.h".into(),
        ];
        assert_eq!(framework, wanted);
        let plain = candidate_paths(Path::new("/usr/local/include"), false, spelling);
        assert_eq!(plain, [PathBuf::from("/usr/local/include/Foo/Bar.h")]);
        assert!(candidate_paths(Path::new("/F1"), true, Path::new("Bar.h")).is_empty());
    }

    /// Each candidate of a spelling of more than one part is below the first folder of the
    /// spelling; a spelling of one part, or one that does not start with a name, has none.
    #[test]
    fn the_candidates_are_below_the_first_folder() {
        for (folder, framework) in [("/usr/local/include", false), ("/F1", true)] {
            let folder = Path::new(folder);
            for spelling in ["Foo/Bar.h", "Foo/sub/Bar.h"] {
                let spelling = Path::new(spelling);
                let first = first_part(spelling).unwrap();
                assert_eq!(first, "Foo");
                let below = first_folder(folder, framework, first);
                for path in candidate_paths(folder, framework, spelling) {
                    assert!(path.starts_with(&below), "{path:?} is not below {below:?}");
                }
            }
        }
        // A `..` part: Windows resolves `Foo/../Bar.h` with no folder `Foo`.
        for spelling in [
            "Bar.h",
            "./Foo/Bar.h",
            "../Foo/Bar.h",
            "/abs/Bar.h",
            "Foo/.",
            "Foo/../Bar.h",
            "Foo/sub/../Bar.h",
        ] {
            assert_eq!(first_part(Path::new(spelling)), None, "{spelling}");
        }
    }

    /// A path under a framework folder that is not `X.framework/Headers/Y` (here a versioned
    /// bundle) is not modelled.
    #[test]
    fn a_framework_path_of_another_form_is_not_modelled() {
        let mut list = placed(&[]);
        list.placed.push(SearchFolder {
            path: "/F".into(),
            framework: true,
        });
        let marker = "/F/Foo.framework/Versions/A/Headers/Bar.h";
        let file = entered(marker, "/F/Foo.framework/Versions/A/Headers", marker);
        let found = shadows(
            &list,
            &[file],
            &[],
            Path::new("/w"),
            std::time::SystemTime::now(),
        );
        assert_eq!(
            found.unwrap_err(),
            crate::compiler::direct_rules::INCLUDE_NOT_MODELLED
        );
    }
}
