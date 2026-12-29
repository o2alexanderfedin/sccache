// Copyright 2023 Mozilla Foundation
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

//! The preprocessor cache entry is a description of all information needed
//! to cache pre-processor output in C-family languages for a given input file.
//! The current implementation is very much inspired from the "manifest"
//! that `ccache` uses for its "direct mode", though the on-disk format is
//! different.

use std::{
    borrow::Cow,
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    fs::Metadata,
    hash::Hash,
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
    time::SystemTime,
};

use anyhow::Context;
use chrono::Datelike;
use serde::{Deserialize, Serialize};

use crate::{
    config::PreprocessorCacheModeConfig,
    util::{
        Digest, HashToDigest, MetadataCtimeExt, TimeMacroFinder, Timestamp, basedir_prefix_len,
        decode_path, encode_path, replace_basedirs, strip_basedirs,
    },
};

use super::Language;
use super::c::hash_arguments;

/// The current format is 1 header byte for the version + bincode encoding
/// of the [`PreprocessorCacheEntry`] struct.
///
/// 3: the direct key holds the working folder, the dependency flag names and the variables of
/// the normal key; entries hold no include timestamps.
const FORMAT_VERSION: u8 = 3;
/// The length of a result key: the lowercase hex of a BLAKE3 digest (see `Digest::finish`).
const RESULT_KEY_LEN: usize = 2 * blake3::OUT_LEN;
const MAX_PREPROCESSOR_CACHE_ENTRIES: usize = 100;
const MAX_PREPROCESSOR_CACHE_FILE_INFO_ENTRIES: usize = 10000;

#[derive(Clone, Deserialize, Serialize, Debug, Default, PartialEq, Eq)]
pub struct PreprocessorCacheEntry {
    /// A counter of the overall number of [`IncludeEntry`] in this
    /// preprocessor cache entry, as an optimization when checking
    /// we're not ballooning in size.
    number_of_entries: usize,
    /// The digest of a result is computed by hashing the output of the
    /// C preprocessor. Entries correspond to the included files during the
    /// preprocessing step.
    results: BTreeMap<String, ResultEntry>,
}

/// The included files of one result.
#[derive(Clone, Deserialize, Serialize, Debug, Default, PartialEq, Eq)]
struct ResultEntry {
    valid_for: ValidFor,
    includes: Vec<IncludeEntry>,
}

/// Which compilations a result may be used for.
///
/// A result is pinned to the tree root of the compilation that recorded it
/// when some of its absolute include paths lie under another basedir: a list
/// of basedirs does not say which other basedir belongs with which tree.
#[derive(Clone, Deserialize, Serialize, Debug, Default, PartialEq, Eq)]
enum ValidFor {
    #[default]
    AnyTree,
    /// A tree root as [`comparable_dir`] spells it.
    Tree(Vec<u8>),
    /// Compilations outside every basedir.
    NoTree,
}

impl ValidFor {
    fn pinned_to(tree_root: Option<&[u8]>) -> Self {
        match tree_root {
            Some(root) => Self::Tree(root.to_owned()),
            None => Self::NoTree,
        }
    }

    fn admits(&self, tree_root: Option<&[u8]>) -> bool {
        match (self, tree_root) {
            (Self::AnyTree, _) => true,
            (Self::Tree(pinned), Some(root)) => pinned == root,
            (Self::NoTree, None) => true,
            _ => false,
        }
    }
}

impl PreprocessorCacheEntry {
    pub fn new() -> Self {
        Default::default()
    }

    /// Tries to deserialize a preprocessor cache entry from `contents`
    pub fn read(contents: &[u8]) -> Result<Self, Error> {
        if contents.is_empty() {
            Ok(Self {
                number_of_entries: 0,
                results: Default::default(),
            })
        } else if contents[0] != FORMAT_VERSION {
            Err(Error::UnknownFormat(contents[0]))
        } else {
            let entry: Self = bincode::deserialize(&contents[1..])?;
            // A stored entry is untrusted bytes, and a hit hands its result key to the
            // storage as the name of an entry.
            match entry.results.keys().find(|key| !is_result_key(key)) {
                Some(key) => Err(Error::BadResultKey(key.clone())),
                None => Ok(entry),
            }
        }
    }

    /// Serialize the preprocessor cache entry to `buf`
    pub fn serialize_to(&self, mut buf: impl Write) -> Result<(), Error> {
        // Add the starting byte for version check since `bincode` doesn't
        // support it.
        buf.write_all(&[FORMAT_VERSION])?;
        bincode::serialize_into(buf, self)?;
        Ok(())
    }

    /// The result keys that this entry names. A storage keeps a new entry back until each of
    /// them is stored, so that a direct hit never names a result that is not there.
    pub fn result_keys(&self) -> impl Iterator<Item = &str> {
        self.results.keys().map(String::as_str)
    }

    /// Insert the full compilation key and included files for a given source file.
    ///
    /// There can be more than one result at once for a source file if one
    /// or more of the include files has changed but not the source file.
    ///
    /// The entry holds no timestamps of the included files, so two entries of the same files
    /// have the same bytes on any machine and at any time.
    pub fn add_result(
        &mut self,
        result_key: &str,
        included_files: impl IntoIterator<Item = (String, PathBuf)>,
        basedirs: &[Vec<u8>],
        tree_root: Option<&Path>,
    ) {
        if self.results.len() > MAX_PREPROCESSOR_CACHE_ENTRIES {
            // Normally, there shouldn't be many result entries in the
            // preprocessor cache entry since new entries are added only if
            // an include file has changed but not the source file, and you
            // typically change source files more often than header files.
            // However, it's certainly possible to imagine cases where the
            // preprocessor cache entry will grow large (for instance,
            // a generated header file that changes for every build), and this
            // must be taken care of since processing an ever growing
            // preprocessor cache entry eventually will take too much time.
            // A good way of solving this would be to maintain the
            // result entries in LRU order and discarding the old ones.
            // An easy way is to throw away all entries when there are too many.
            // Let's do that for now.
            debug!(
                "Too many entries in preprocessor cache entry file ({}/{}), starting over",
                self.results.len(),
                MAX_PREPROCESSOR_CACHE_ENTRIES
            );
            self.results.clear();
            self.number_of_entries = 0;
        }
        let tree_root = match tree_root.map(comparable_dir).transpose() {
            Ok(tree_root) => tree_root,
            Err(e) => {
                debug!("Could not add result key {result_key} to preprocessor cache entry: {e}");
                return;
            }
        };
        let tree_root = tree_root.as_deref();
        let mut pinned = false;
        let includes: Result<Vec<_>, std::io::Error> = included_files
            .into_iter()
            .map(|(digest, path)| {
                let meta = std::fs::symlink_metadata(&path)?;
                let (path, is_pinned) = relativize_include(&path, basedirs, tree_root)?;
                pinned |= is_pinned;
                Ok(IncludeEntry {
                    path,
                    digest,
                    file_size: meta.len(),
                    mtime: None,
                    ctime: None,
                })
            })
            .collect();
        match includes {
            Ok(includes) => {
                let includes = ResultEntry {
                    valid_for: if pinned {
                        ValidFor::pinned_to(tree_root)
                    } else {
                        ValidFor::AnyTree
                    },
                    includes,
                };
                let new_number_of_entries = includes.includes.len() + self.number_of_entries;
                if new_number_of_entries > MAX_PREPROCESSOR_CACHE_FILE_INFO_ENTRIES {
                    // Rarely, entries can grow large in pathological cases
                    // where many included files change, but the main file
                    // does not. This also puts an upper bound on the number
                    // of entries.
                    debug!(
                        "Too many include entries in preprocessor cache entry file ({}/{}), starting over",
                        new_number_of_entries, MAX_PREPROCESSOR_CACHE_FILE_INFO_ENTRIES
                    );
                    self.results.clear();
                }
                match self.results.entry(result_key.to_string()) {
                    std::collections::btree_map::Entry::Occupied(mut entry) => {
                        self.number_of_entries -= entry.get().includes.len();
                        self.number_of_entries += includes.includes.len();
                        *entry.get_mut() = includes;
                    }
                    std::collections::btree_map::Entry::Vacant(vacant) => {
                        self.number_of_entries += includes.includes.len();
                        vacant.insert(includes);
                    }
                }
                debug!("Added result key {result_key} to preprocessor cache entry");
            }
            Err(e) => {
                debug!("Could not add result key {result_key} to preprocessor cache entry: {e}");
            }
        }
    }

    /// Returns the digest of the first result whose expected included files
    /// are already on disk and have not changed.
    /// `file_digests` remembers the digests of files that have not changed; with none, every
    /// file is hashed.
    pub fn lookup_result_digest(
        &self,
        config: PreprocessorCacheModeConfig,
        tree_root: Option<&Path>,
        file_digests: Option<&FileDigests>,
    ) -> Option<String> {
        let comparable_root = match tree_root.map(comparable_dir).transpose() {
            Ok(root) => root,
            Err(e) => {
                debug!("Cannot look up preprocessor cache entry: {e}");
                return None;
            }
        };
        // Check newest result first since it's more likely to match.
        for (digest, result) in self.results.iter().rev() {
            if !result.valid_for.admits(comparable_root.as_deref()) {
                debug!("{digest} was recorded for another tree than this compilation's");
                continue;
            }
            if Self::result_matches(&result.includes, config, tree_root, file_digests) {
                return Some(digest.clone());
            }
        }
        None
    }

    /// A result matches if all of its include files exist on disk and have not changed.
    fn result_matches(
        includes: &[IncludeEntry],
        config: PreprocessorCacheModeConfig,
        tree_root: Option<&Path>,
        file_digests: Option<&FileDigests>,
    ) -> bool {
        for include in includes {
            let Some(path_buf) = include.path_in(tree_root) else {
                debug!(
                    "{} was recorded relative to a tree and this compilation is in none",
                    Path::new(include.path.as_os_str()).display()
                );
                return false;
            };
            let path: &Path = &path_buf;
            let meta = match std::fs::symlink_metadata(path) {
                Ok(meta) => {
                    if meta.len() != include.file_size {
                        return false;
                    }
                    meta
                }
                Err(e) => {
                    debug!(
                        "{} is in a preprocessor cache entry but can't be read ({})",
                        path.display(),
                        e
                    );
                    return false;
                }
            };

            if config.file_stat_matches {
                match (include.mtime, include.ctime) {
                    (Some(mtime), Some(ctime)) if config.use_ctime_for_stat => {
                        let mtime_matches = meta.modified().map(Into::into).ok() == Some(mtime);
                        let ctime_matches = meta.ctime_or_creation().ok() == Some(ctime);
                        if mtime_matches && ctime_matches {
                            trace!("mtime+ctime hit for {}", path.display());
                            continue;
                        } else {
                            trace!("mtime+ctime miss for {}", path.display());
                        }
                    }
                    (Some(mtime), None) => {
                        let mtime_matches = meta.modified().map(Into::into).ok() == Some(mtime);
                        if mtime_matches {
                            trace!("mtime hit for {}", path.display());
                            continue;
                        } else {
                            trace!("mtime miss for {}", path.display());
                        }
                    }
                    _ => { /* Nothing was recorded, fall back to contents comparison */ }
                }
            }

            let (new_digest, finder) = match file_digest(path, Some(&meta), file_digests) {
                Ok(digest) => digest,
                Err(e) => {
                    debug!(
                        "{} is in a preprocessor cache entry but can't be read ({:#})",
                        path.display(),
                        e
                    );
                    return false;
                }
            };

            if config.ignore_time_macros {
                if include.digest != new_digest {
                    return false;
                }
            } else {
                if finder.found_time() {
                    // We don't know for sure that the program actually uses the __TIME__ macro,
                    // but we have to assume it anyway and hash the time stamp. However, that's
                    // not very useful since the chance that we get a cache hit later the same
                    // second should be quite slim... So, just signal back to the caller that
                    // __TIME__ has been found so that the preprocessor cache mode can be disabled.
                    debug!("Found __TIME__ in {}", path.display());
                    return false;
                }
                let mtime = timestamp_mtime(&finder, path);
                if time_macro_adjusted_digest(new_digest, &finder, path, mtime).as_ref()
                    != Some(&include.digest)
                {
                    return false;
                }
            }
        }
        true
    }
}

/// The environment variables of the normal key (see `HashKeyParams::compute` in c.rs). A direct
/// hit hands back a result key of the normal key, so the direct key hashes each of them too: one
/// list for both keys, so that the two cannot drift apart again.
pub(super) const KEY_ENV_VARS: [&str; 13] = [
    // SCCACHE_C_CUSTOM_CACHE_BUSTER has no particular meaning behind it,
    // serving as a way for the user to factor custom data into the hash.
    // One can set it to different values for different invocations
    // to prevent cache reuse between them.
    "SCCACHE_C_CUSTOM_CACHE_BUSTER",
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "OBJC_INCLUDE_PATH",
    "OBJCPLUS_INCLUDE_PATH",
    "MACOSX_DEPLOYMENT_TARGET",
    "IPHONEOS_DEPLOYMENT_TARGET",
    "TVOS_DEPLOYMENT_TARGET",
    "WATCHOS_DEPLOYMENT_TARGET",
    "SDKROOT",
    "CCC_OVERRIDE_OPTIONS",
    crate::dtlto::INPUTS_DIGEST_VAR,
];

/// Variables that the direct key hashes on top of [`KEY_ENV_VARS`]. They change what the
/// preprocessor writes, which the normal key hashes, but a direct hit skips the preprocessor:
/// `DEVELOPER_DIR` picks the toolchain of the `xcrun` shims, and `SOURCE_DATE_EPOCH` sets
/// `__DATE__`.
const DIRECT_KEY_ONLY_ENV_VARS: [&str; 2] = ["DEVELOPER_DIR", "SOURCE_DATE_EPOCH"];

/// True when the normal key hashes the variable `name`.
pub(super) fn in_key_env(name: &OsStr) -> bool {
    KEY_ENV_VARS.iter().any(|var| OsStr::new(var) == name)
}

/// True when the direct key hashes the variable `name`.
fn in_direct_key_env(name: &OsStr) -> bool {
    in_key_env(name)
        || DIRECT_KEY_ONLY_ENV_VARS
            .iter()
            .any(|var| OsStr::new(var) == name)
}

/// The dependency flags whose names go into the direct key: the flags themselves, and for the
/// last three whether they are given. Their values do not go in: a direct hit writes the `.d`
/// with the target of this compile (see `with_depfile_target`).
const DEPENDENCY_FLAGS: [&str; 7] = ["-MD", "-MMD", "-MP", "-MG", "-MF", "-MT", "-MQ"];

/// Hash which of [`DEPENDENCY_FLAGS`] `dependency_args` holds, one byte each, so that the order
/// of the flags and the values of `-MF`, `-MT` and `-MQ` do not change the key.
fn hash_dependency_flags(m: &mut Digest, dependency_args: &[OsString]) {
    let mut given = [0u8; DEPENDENCY_FLAGS.len()];
    let mut args = dependency_args.iter();
    while let Some(arg) = args.next() {
        let Some(i) = DEPENDENCY_FLAGS
            .iter()
            .position(|flag| OsStr::new(flag) == arg)
        else {
            continue;
        };
        given[i] = 1;
        if matches!(DEPENDENCY_FLAGS[i], "-MF" | "-MT" | "-MQ") {
            // The value, which may look like a flag.
            args.next();
        }
    }
    m.delimiter(b"dependency-flags");
    m.update(&given);
}

/// The digest to store and compare for the file at `path`: `content_digest`, with
/// the current date hashed in if the file uses `__DATE__` and its mtime if it uses
/// `__TIMESTAMP__`. `mtime` is the file's, as the caller read it; `None` if the
/// file uses `__TIMESTAMP__` and there is none.
pub fn time_macro_adjusted_digest(
    content_digest: String,
    finder: &TimeMacroFinder,
    path: &Path,
    mtime: Option<Timestamp>,
) -> Option<String> {
    if !finder.found_date() && !finder.found_timestamp() {
        return Some(content_digest);
    }
    let mut m = Digest::new();
    m.update(content_digest.as_bytes());
    if finder.found_date() {
        debug!("found __DATE__ in {}", path.display());
        m.delimiter(b"date");
        let date = chrono::Local::now().date_naive();
        m.update(&date.year().to_le_bytes());
        m.update(&date.month().to_le_bytes());
        m.update(&date.day().to_le_bytes());
        // Hash both SOURCE_DATE_EPOCH and the date: the compiler may not honor the former.
        if let Ok(source_date_epoch) = std::env::var("SOURCE_DATE_EPOCH") {
            m.update(source_date_epoch.as_bytes());
        }
    }
    if finder.found_timestamp() {
        debug!("found __TIMESTAMP__ in {}", path.display());
        m.delimiter(b"timestamp");
        let Some(mtime) =
            mtime.and_then(|mtime| chrono::DateTime::from_timestamp(mtime.seconds(), 0))
        else {
            debug!(
                "Couldn't get mtime of {} which contains __TIMESTAMP__",
                path.display()
            );
            return None;
        };
        let mtime = mtime.with_timezone(&chrono::Local);
        m.update(&mtime.naive_local().and_utc().timestamp().to_le_bytes());
    }
    Some(m.finish())
}

/// The mtime of the file at `path` if it uses `__TIMESTAMP__`, following symlinks
/// as the compiler does.
fn timestamp_mtime(finder: &TimeMacroFinder, path: &Path) -> Option<Timestamp> {
    if !finder.found_timestamp() {
        return None;
    }
    let mtime = std::fs::metadata(path).and_then(|meta| meta.modified());
    mtime.ok().map(Into::into)
}

/// Compute the hash key of compiler preprocessing `input` with `args`.
#[allow(clippy::too_many_arguments)]
pub fn preprocessor_cache_entry_hash_key(
    compiler_digest: &str,
    language: Language,
    arguments: &[OsString],
    extra_hashes: &[String],
    assembler_digest: Option<&str>,
    env_vars: &[(OsString, OsString)],
    input_file: &Path,
    cwd: &Path,
    dependency_args: &[OsString],
    plusplus: bool,
    multiarch: bool,
    config: PreprocessorCacheModeConfig,
    basedirs: &[Vec<u8>],
    file_digests: Option<&FileDigests>,
) -> anyhow::Result<Option<String>> {
    // If you change any of the inputs to the hash, you should change `FORMAT_VERSION`, and the
    // golden key of `a_direct_key_of_fixed_inputs_does_not_change`.
    let mut m = Digest::new();
    m.update(compiler_digest.as_bytes());
    // clang and clang++ have different behavior despite being byte-for-byte identical binaries, so
    // we have to incorporate that into the hash as well.
    m.update(&[plusplus as u8]);
    m.update(&[FORMAT_VERSION]);
    m.update(language.as_str().as_bytes());
    // Multi-arch compilations used to be preprocessed in a single pass that
    // missed the code only one architecture sees: don't reuse those entries.
    if multiarch {
        m.update(b"multiarch-per-pass");
    }
    hash_arguments(&mut m, arguments, basedirs);
    for hash in extra_hashes {
        m.update(hash.as_bytes());
    }
    // A hit on a preprocessor cache entry hands back the object cache key that
    // was stored in it, so everything the object key is made of has to be here
    // too or the assembler would be forgotten on that path.
    if let Some(assembler_digest) = assembler_digest {
        m.update(assembler_digest.as_bytes());
    }

    for (var, val) in env_vars.iter() {
        if in_direct_key_env(var) {
            var.hash(&mut HashToDigest { digest: &mut m });
            m.update(&b"="[..]);
            val.hash(&mut HashToDigest { digest: &mut m });
        }
    }

    // A relative path in the arguments (`-I.`) finds other files from another working folder,
    // and the arguments are hashed as written. So the key holds where the working folder is.
    m.delimiter(b"cwd");
    let tree_root = compilation_tree_root(input_file, cwd, basedirs)?;
    m.update(&working_folder_in_key(cwd, tree_root.as_deref())?);

    hash_dependency_flags(&mut m, dependency_args);

    // Hash the input file otherwise:
    // - a/r.h exists.
    // - a/x.c has #include "r.h".
    // - b/x.c is identical to a/x.c.
    // - Compiling a/x.c records a/r.h in the preprocessor cache entry.
    // - Compiling b/x.c results in a false cache hit since a/x.c and b/x.c
    // share preprocessor cache entries and a/r.h exists.
    let mut buf = vec![];
    encode_path(&mut buf, input_file)?;

    // Strip basedirs from the input file path if configured
    let buf_to_hash = strip_basedirs(&buf, basedirs);
    m.update(&buf_to_hash);
    let (digest, finder) = file_digest(input_file, None, file_digests)
        .with_context(|| format!("while hashing the input file '{}'", input_file.display()))?;
    if !config.ignore_time_macros && finder.found_time() {
        // Disable preprocessor cache mode
        debug!("Found __TIME__ in {}", input_file.display());
        return Ok(None);
    }
    let digest = if config.ignore_time_macros {
        digest
    } else {
        let mtime = timestamp_mtime(&finder, input_file);
        match time_macro_adjusted_digest(digest, &finder, input_file, mtime) {
            Some(digest) => digest,
            None => return Ok(None),
        }
    };
    m.update(digest.as_bytes());
    Ok(Some(m.finish()))
}

/// The working folder as the direct key holds it: the path from the tree root to `cwd`
/// (`src`, or `../build` for a build folder next to the tree), so that the same folder of
/// another clone of the tree keeps the key. Both are resolved first, because the input can
/// spell the root in another way than the working folder (`/tmp` and `/private/tmp`). With no
/// tree root, or a folder that cannot be resolved, the whole path.
///
/// Stripping the basedirs off `cwd` is not enough: a build folder outside the tree is a basedir
/// itself, so two build folders of one tree would both become empty.
fn working_folder_in_key(cwd: &Path, tree_root: Option<&Path>) -> std::io::Result<Vec<u8>> {
    let mut bytes = vec![];
    let resolved = tree_root.and_then(|root| {
        let root = std::fs::canonicalize(root).ok()?;
        let cwd = std::fs::canonicalize(cwd).ok()?;
        Some(path_from(&root, &cwd))
    });
    match resolved {
        Some(relative) => {
            bytes.push(b'r');
            encode_path(&mut bytes, &relative)?;
        }
        None => {
            bytes.push(b'a');
            encode_path(&mut bytes, cwd)?;
        }
    }
    Ok(bytes)
}

/// The path from the folder `from` to `to`, both absolute and with no `..`: `..` for each
/// component of `from` after the common start, then the rest of `to`.
fn path_from(from: &Path, to: &Path) -> PathBuf {
    let (from, to): (Vec<_>, Vec<_>) = (from.components().collect(), to.components().collect());
    let common = from.iter().zip(&to).take_while(|(a, b)| a == b).count();
    let mut path = PathBuf::new();
    for _ in common..from.len() {
        path.push("..");
    }
    for component in &to[common..] {
        path.push(component);
    }
    path
}

/// The clock of a [`FileDigests`]: it decides whether a file is old enough for its digest to be
/// remembered, and when a compile starts (an include changed after that is too new). It must
/// be wall time, because it is compared with the times of files.
pub trait FileClock: Send + Sync {
    fn now(&self) -> SystemTime;
}

/// The wall clock: the [`FileClock`] of production.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemFileClock;

impl FileClock for SystemFileClock {
    fn now(&self) -> SystemTime {
        SystemTime::now()
    }
}

/// The usual bound of a [`FileDigests`]: the number of files it remembers before it is cleared.
pub const MAX_FILE_DIGESTS: usize = 100_000;

/// Digests of the files hashed for the preprocessor cache, so that a direct-mode hit does not
/// read and hash every header again. The storage owns it (see
/// `PreprocessorCacheStorage::file_digests`); it is only in memory. When it holds `max` files,
/// it is cleared. On Windows it remembers nothing: there is no inode number, and the creation
/// time that stands in for the ctime does not change when a file is rewritten.
pub struct FileDigests {
    #[cfg(unix)]
    map: std::sync::Mutex<std::collections::HashMap<PathBuf, digest_cache::CachedFileDigest>>,
    #[cfg_attr(not(unix), allow(dead_code))]
    max: usize,
    clock: Arc<dyn FileClock>,
}

impl FileDigests {
    pub fn new(max: usize, clock: Arc<dyn FileClock>) -> Self {
        FileDigests {
            #[cfg(unix)]
            map: std::sync::Mutex::default(),
            max,
            clock,
        }
    }

    /// The time of its clock.
    pub fn now(&self) -> SystemTime {
        self.clock.now()
    }

    /// Digest of the contents of `path`, and the time macros found in it. `lstat` is the
    /// caller's `symlink_metadata` of `path`, if it has one: unless `path` is a symlink, it
    /// saves stat-ing the file again.
    pub fn file_digest(
        &self,
        path: &Path,
        lstat: Option<&Metadata>,
    ) -> anyhow::Result<(String, TimeMacroFinder)> {
        #[cfg(unix)]
        {
            digest_cache::file_digest(self, path, lstat)
        }
        #[cfg(not(unix))]
        {
            let _ = lstat;
            Digest::reader_sync_time_macros(std::fs::File::open(path)?)
        }
    }

    /// The number of files it remembers.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        #[cfg(unix)]
        {
            self.map.lock().unwrap().len()
        }
        #[cfg(not(unix))]
        {
            0
        }
    }

    /// Whether it remembers a digest for `path`.
    #[cfg(all(test, unix))]
    pub(crate) fn remembers(&self, path: &Path) -> bool {
        self.map.lock().unwrap().contains_key(path)
    }
}

impl std::fmt::Debug for FileDigests {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileDigests")
            .field("max", &self.max)
            .finish_non_exhaustive()
    }
}

/// Digest of the contents of `path`, and the time macros found in it, through `file_digests`
/// if there is one. With none, the file is hashed.
fn file_digest(
    path: &Path,
    lstat: Option<&Metadata>,
    file_digests: Option<&FileDigests>,
) -> anyhow::Result<(String, TimeMacroFinder)> {
    match file_digests {
        Some(digests) => digests.file_digest(path, lstat),
        None => Digest::reader_sync_time_macros(std::fs::File::open(path)?),
    }
}

#[cfg(unix)]
mod digest_cache {
    use super::*;
    use std::os::unix::fs::MetadataExt;
    use std::time::Duration;

    /// How old a file's mtime and ctime must be for its digest to be remembered.
    /// File timestamps come from a coarse clock, so a file rewritten right after
    /// being hashed can keep the timestamps it was hashed with.
    const MIN_CACHED_FILE_AGE: Duration = Duration::from_secs(2);

    /// What has to be unchanged for a remembered digest to be reused.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct FileStat {
        len: u64,
        mtime: Option<Timestamp>,
        ctime: Option<Timestamp>,
        dev: u64,
        ino: u64,
    }

    impl FileStat {
        fn new(meta: &Metadata) -> Self {
            FileStat {
                len: meta.len(),
                mtime: meta.modified().ok().map(Into::into),
                ctime: meta.ctime_or_creation().ok(),
                dev: meta.dev(),
                ino: meta.ino(),
            }
        }

        /// Whether the file was last changed long enough before `now` for its
        /// timestamps to tell any later change apart.
        fn is_settled(&self, now: SystemTime) -> bool {
            let Some(limit) = now.checked_sub(MIN_CACHED_FILE_AGE) else {
                return false;
            };
            matches!((self.mtime, self.ctime), (Some(mtime), Some(ctime)) if mtime.max(ctime) < limit.into())
        }
    }

    #[derive(Debug)]
    pub(super) struct CachedFileDigest {
        stat: FileStat,
        digest: String,
        found_date: bool,
        found_time: bool,
        found_timestamp: bool,
    }

    /// The digest remembered for `path`, if the file has not changed since.
    fn remembered_file_digest(
        digests: &FileDigests,
        path: &Path,
        lstat: Option<&Metadata>,
    ) -> Option<(String, TimeMacroFinder)> {
        // A stat of the path is enough to reuse a digest: it describes the file as
        // it is now, which is what the digest has to match.
        let target_meta;
        let meta = match lstat {
            Some(meta) if !meta.file_type().is_symlink() => meta,
            _ => {
                target_meta = std::fs::metadata(path).ok()?;
                &target_meta
            }
        };
        let stat = FileStat::new(meta);
        let map = digests.map.lock().unwrap_or_else(|e| e.into_inner());
        let cached = map.get(path).filter(|cached| cached.stat == stat)?;
        let finder = TimeMacroFinder::with_found(
            cached.found_date,
            cached.found_time,
            cached.found_timestamp,
        );
        Some((cached.digest.clone(), finder))
    }

    /// [`FileDigests::file_digest`]: the clock of `digests` decides whether the file is old
    /// enough to be remembered.
    pub(super) fn file_digest(
        digests: &FileDigests,
        path: &Path,
        lstat: Option<&Metadata>,
    ) -> anyhow::Result<(String, TimeMacroFinder)> {
        // Before the read: a file changed after this time is not settled.
        let now = digests.now();
        if let Some(cached) = remembered_file_digest(digests, path, lstat) {
            return Ok(cached);
        }

        let file = std::fs::File::open(path)?;
        // From the open file rather than the path, so that it describes what is read.
        let stat = FileStat::new(&file.metadata()?);
        let (digest, finder) = Digest::reader_sync_time_macros(&file)?;
        // Not remembered if it changed while being read.
        if stat.is_settled(now) && FileStat::new(&file.metadata()?) == stat {
            let mut map = digests.map.lock().unwrap_or_else(|e| e.into_inner());
            if map.len() >= digests.max {
                map.clear();
            }
            map.insert(
                path.to_owned(),
                CachedFileDigest {
                    stat,
                    digest: digest.clone(),
                    found_date: finder.found_date(),
                    found_time: finder.found_time(),
                    found_timestamp: finder.found_timestamp(),
                },
            );
        }
        Ok((digest, finder))
    }
}

/// Corresponds to a cached include file used in the pre-processor stage
#[derive(Clone, Deserialize, Serialize, Debug, PartialEq, Eq)]
pub struct IncludeEntry {
    /// Its absolute path, or, if relative, its path relative to the tree root
    /// of the compilation
    #[serde(deserialize_with = "deserialize_os_string")]
    path: OsString,
    /// The hash of its contents, and of what `__DATE__` and `__TIMESTAMP__` expand to if it uses them
    digest: String,
    /// Its file size, in bytes
    file_size: u64,
    /// Its modification time, `None` if not recorded.
    mtime: Option<Timestamp>,
    /// Its status change time, `None` if not recorded.
    ctime: Option<Timestamp>,
}

/// Reads an `OsString` in serde's encoding of it, but its bytes as one buffer
/// rather than one at a time: bincode encodes both the same way.
fn deserialize_os_string<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<OsString, D::Error> {
    // The other platform's variant is only read to be rejected.
    #[allow(dead_code)]
    #[derive(Deserialize)]
    enum OsStringRepr {
        Unix(Bytes),
        Windows(Vec<u16>),
    }

    match OsStringRepr::deserialize(deserializer)? {
        #[cfg(unix)]
        OsStringRepr::Unix(Bytes(bytes)) => Ok(std::os::unix::ffi::OsStringExt::from_vec(bytes)),
        #[cfg(windows)]
        OsStringRepr::Windows(wide) => Ok(std::os::windows::ffi::OsStringExt::from_wide(&wide)),
        _ => Err(serde::de::Error::custom(
            "cannot deserialize an OsString from another platform",
        )),
    }
}

/// A `Vec<u8>` read as a byte buffer rather than as a sequence of bytes.
// Only `Unix` paths are made of bytes; elsewhere they are only read to be rejected.
#[cfg_attr(not(unix), allow(dead_code))]
struct Bytes(Vec<u8>);

impl<'de> Deserialize<'de> for Bytes {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BytesVisitor;

        impl<'de> serde::de::Visitor<'de> for BytesVisitor {
            type Value = Bytes;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("bytes")
            }

            fn visit_bytes<E>(self, v: &[u8]) -> Result<Bytes, E> {
                Ok(Bytes(v.to_vec()))
            }

            fn visit_byte_buf<E>(self, v: Vec<u8>) -> Result<Bytes, E> {
                Ok(Bytes(v))
            }
        }

        deserializer.deserialize_byte_buf(BytesVisitor)
    }
}

impl IncludeEntry {
    /// Where this entry's file lives for the compilation being looked up.
    ///
    /// `None` when the entry was recorded relative to a tree and this
    /// compilation is in none.
    fn path_in(&self, tree_root: Option<&Path>) -> Option<Cow<'_, Path>> {
        // Included files are recorded as absolute paths, so a relative one was
        // made relative to its tree.
        let path = Path::new(self.path.as_os_str());
        if path.is_relative() {
            Some(Cow::Owned(tree_root?.join(path)))
        } else {
            Some(Cow::Borrowed(path))
        }
    }
}

/// The basedir the compilation is being run in, which is the tree its
/// [`IncludeEntry`] paths are re-rooted at.
///
/// The input file decides, since that is the tree being compiled; the working
/// directory is a fallback for a source file that lives outside every basedir.
pub fn compilation_tree_root(
    input_file: &Path,
    cwd: &Path,
    basedirs: &[Vec<u8>],
) -> std::io::Result<Option<PathBuf>> {
    if basedirs.is_empty() {
        return Ok(None);
    }
    for path in [input_file, cwd] {
        let encoded = encode_dir(path)?;
        if let Some(len) = basedir_prefix_len(&encoded, basedirs) {
            return Ok(Some(decode_path(&encoded[..len])?));
        }
    }
    Ok(None)
}

/// Stands for the tree root in a dependency file stored in the cache. A NUL
/// cannot occur in a path, so this never collides with one.
const DEPFILE_ROOT_MARKER: &[u8] = b"\0SCCACHE_BASEDIR\0";

/// Replace `tree_root` in a dependency file with a marker, so that a checkout
/// restoring it from the cache can put its own root back.
pub fn mangle_depfile<'a>(depfile: &'a [u8], tree_root: &Path) -> std::io::Result<Cow<'a, [u8]>> {
    let root = comparable_dir(tree_root)?;
    Ok(replace_basedirs(
        depfile,
        std::slice::from_ref(&root),
        DEPFILE_ROOT_MARKER,
    ))
}

/// `tree_root` as [`mangle_depfile`] looks for it, when make needs it escaped
/// (a space, a tab, `#` or `$`). A compiler writes such a root escaped, and the
/// escaping differs between compilers, so the stored dependency file keeps the
/// root, and only a compilation in the same root may restore it.
pub fn root_kept_in_depfile(tree_root: &Path) -> std::io::Result<Option<Vec<u8>>> {
    let root = comparable_dir(tree_root)?;
    Ok(root.iter().any(|b| b" \t#$".contains(b)).then_some(root))
}

/// Undo [`mangle_depfile`] for a compilation in `tree_root`. `None` if the
/// dependency file names a tree root but the compilation has none, or has one
/// that make would need escaped: the escaping differs between compilers, so
/// leave writing it to the compiler.
pub fn unmangle_depfile<'a>(
    depfile: &'a [u8],
    tree_root: Option<&Path>,
) -> std::io::Result<Option<Cow<'a, [u8]>>> {
    if memchr::memmem::find(depfile, DEPFILE_ROOT_MARKER).is_none() {
        return Ok(Some(Cow::Borrowed(depfile)));
    }
    let Some(tree_root) = tree_root else {
        return Ok(None);
    };
    // Not encode_dir(), whose separator is for comparing: this one is written
    // out and must match the rest of the path on Windows.
    let mut root = vec![];
    encode_path(&mut root, tree_root)?;
    if !matches!(root.last(), Some(b'/') | Some(b'\\')) {
        root.extend_from_slice(std::path::MAIN_SEPARATOR_STR.as_bytes());
    }
    if root.iter().any(|b| b" \t#$".contains(b)) {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(depfile.len());
    let mut rest = depfile;
    while let Some(pos) = memchr::memmem::find(rest, DEPFILE_ROOT_MARKER) {
        out.extend_from_slice(&rest[..pos]);
        out.extend_from_slice(&root);
        rest = &rest[pos + DEPFILE_ROOT_MARKER.len()..];
    }
    out.extend_from_slice(rest);
    Ok(Some(Cow::Owned(out)))
}

/// Encode `path` with a trailing separator, the way basedirs are spelled so
/// that they only match whole path components.
fn encode_dir(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut encoded = vec![];
    encode_path(&mut encoded, path)?;
    if !matches!(encoded.last(), Some(b'/') | Some(b'\\')) {
        encoded.push(b'/');
    }
    Ok(encoded)
}

/// Split an included file's absolute path at the basedir it lies under, if
/// that is `tree_root`, and tell whether it lies under another basedir.
fn relativize_include(
    path: &Path,
    basedirs: &[Vec<u8>],
    tree_root: Option<&[u8]>,
) -> std::io::Result<(OsString, bool)> {
    let absolute = || path.to_path_buf().into_os_string();
    if basedirs.is_empty() {
        return Ok((absolute(), false));
    }
    let mut encoded = vec![];
    encode_path(&mut encoded, path)?;
    let Some(len) = basedir_prefix_len(&encoded, basedirs) else {
        return Ok((absolute(), false));
    };
    if tree_root.is_some_and(|root| normalize_dir(&encoded[..len]) == root) {
        Ok((decode_path(&encoded[len..])?.into_os_string(), false))
    } else {
        Ok((absolute(), true))
    }
}

/// `dir` spelled so that two spellings of the same directory compare equal.
fn comparable_dir(dir: &Path) -> std::io::Result<Vec<u8>> {
    Ok(normalize_dir(&encode_dir(dir)?).into_owned())
}

fn normalize_dir(encoded: &[u8]) -> Cow<'_, [u8]> {
    if cfg!(target_os = "windows") {
        Cow::Owned(crate::util::normalize_win_path(encoded))
    } else {
        Cow::Borrowed(encoded)
    }
}

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Deserialization(bincode::Error),
    UnknownFormat(u8),
    BadResultKey(String),
}

/// True when `key` can be a result key of the fork: [`RESULT_KEY_LEN`] lowercase hex digits.
fn is_result_key(key: &str) -> bool {
    key.len() == RESULT_KEY_LEN && key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<bincode::Error> for Error {
    fn from(e: bincode::Error) -> Self {
        Self::Deserialization(e)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => e.fmt(f),
            Error::Deserialization(e) => e.fmt(f),
            Error::UnknownFormat(format) => f.write_fmt(format_args!(
                "Unknown preprocessor cache entry format {:x}",
                format
            )),
            Error::BadResultKey(key) => f.write_fmt(format_args!(
                "Preprocessor cache entry names a result key that is not one: {key:?}"
            )),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod test {
    use crate::util::{HASH_BUFFER_SIZE, MAX_TIME_MACRO_HAYSTACK_LEN};

    use super::*;
    #[cfg(unix)]
    use std::time::Duration;

    #[test]
    fn test_find_time_macros_empty_file() {
        let buf: Vec<u8> = vec![];
        let hash = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().0;
        assert_eq!(hash, Digest::new().finish());
    }

    #[test]
    fn test_find_time_macros_small_file_no_match() {
        let buf = b"This is a small file, which doesn't contain any time macros.";
        let finder = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().1;
        assert!(!finder.found_time_macros());
    }

    #[test]
    fn test_find_time_macros_small_file_match() {
        let buf = b"__TIME__";
        let finder = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().1;
        assert!(finder.found_time_macros());
        assert!(finder.found_time());
        assert!(!finder.found_timestamp());
        assert!(!finder.found_date());
        let buf = b"__DATE__";
        let finder = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().1;
        assert!(finder.found_time_macros());
        assert!(!finder.found_time());
        assert!(!finder.found_timestamp());
        assert!(finder.found_date());
        let buf = b"__TIMESTAMP__";
        let finder = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().1;
        assert!(finder.found_time_macros());
        assert!(!finder.found_time());
        assert!(finder.found_timestamp());
        assert!(!finder.found_date());
    }

    #[test]
    fn test_find_time_macros_small_file_match_multiple() {
        let buf = b"__TIMESTAMP____DATE____TIME__";
        let finder = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().1;
        assert!(finder.found_time_macros());
        assert!(finder.found_time());
        assert!(finder.found_timestamp());
        assert!(finder.found_date());
    }

    #[test]
    fn test_find_time_macros_large_file_no_match() {
        let buf = vec![0; HASH_BUFFER_SIZE * 2];
        let finder = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().1;
        assert!(!finder.found_time_macros());
        assert!(!finder.found_time());
        assert!(!finder.found_timestamp());
        assert!(!finder.found_date());
    }

    #[test]
    fn test_find_time_macros_large_file_match_no_overlap() {
        let mut buf = vec![0; HASH_BUFFER_SIZE * 2];
        buf.extend(b"__TIMESTAMP____DATE____TIME__");
        let finder = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().1;
        assert!(finder.found_time_macros());
        assert!(finder.found_time());
        assert!(finder.found_timestamp());
        assert!(finder.found_date());
    }
    #[test]
    fn test_find_time_macros_large_file_match_overlap() {
        let mut buf = vec![0; HASH_BUFFER_SIZE * 2];
        // Make the pattern overlap two buffer chunks to make sure we account for this
        let start = HASH_BUFFER_SIZE - MAX_TIME_MACRO_HAYSTACK_LEN / 2;
        buf[start..][..b"__TIMESTAMP__".len()].copy_from_slice(b"__TIMESTAMP__");
        let finder = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().1;
        assert!(finder.found_time_macros());
        assert!(!finder.found_time());
        assert!(finder.found_timestamp());
        assert!(!finder.found_date());

        let mut buf = vec![0; HASH_BUFFER_SIZE * 2];
        // Make the pattern overlap two buffer chunks to make sure we account for this
        let start = HASH_BUFFER_SIZE - MAX_TIME_MACRO_HAYSTACK_LEN / 2;
        buf[start..][..b"__TIME__".len()].copy_from_slice(b"__TIME__");
        let finder = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().1;
        assert!(finder.found_time_macros());
        assert!(finder.found_time());
        assert!(!finder.found_timestamp());
        assert!(!finder.found_date());

        let mut buf = vec![0; HASH_BUFFER_SIZE * 2];
        // Make the pattern overlap two buffer chunks to make sure we account for this
        let start = HASH_BUFFER_SIZE - MAX_TIME_MACRO_HAYSTACK_LEN / 2;
        buf[start..][..b"__DATE__".len()].copy_from_slice(b"__DATE__");
        let finder = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().1;
        assert!(finder.found_time_macros());
        assert!(!finder.found_time());
        assert!(!finder.found_timestamp());
        assert!(finder.found_date());
    }

    #[test]
    fn test_find_time_macros_large_file_match_overlap_multiple_pages() {
        let mut buf = vec![0; HASH_BUFFER_SIZE * 3];
        // Make the patterns overlap buffer chunks twice to make sure we account for this
        let start = HASH_BUFFER_SIZE - MAX_TIME_MACRO_HAYSTACK_LEN / 2;
        buf[start..][..b"__TIME__".len()].copy_from_slice(b"__TIME__");
        let start = HASH_BUFFER_SIZE * 2 - MAX_TIME_MACRO_HAYSTACK_LEN / 2;
        buf[start..][..b"__DATE__".len()].copy_from_slice(b"__DATE__");
        let finder = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().1;
        assert!(finder.found_time_macros());
        assert!(finder.found_time());
        assert!(!finder.found_timestamp());
        assert!(finder.found_date());
    }

    #[test]
    fn test_find_time_macros_large_file_match_overlap_multiple_pages_tiny() {
        let mut buf = vec![0; HASH_BUFFER_SIZE * 3];
        // Make the patterns overlap buffer chunks twice to make sure we account for this
        let start = HASH_BUFFER_SIZE - MAX_TIME_MACRO_HAYSTACK_LEN / 2;
        buf[start..][..b"__TIME__".len()].copy_from_slice(b"__TIME__");
        let start = HASH_BUFFER_SIZE * 2 - MAX_TIME_MACRO_HAYSTACK_LEN / 2;
        buf[start..][..b"__DATE__".len()].copy_from_slice(b"__DATE__");
        // Test overlap with the last chunk being less than the haystack
        buf.extend([0; MAX_TIME_MACRO_HAYSTACK_LEN / 2 + 1]);
        let start = HASH_BUFFER_SIZE * 3 - MAX_TIME_MACRO_HAYSTACK_LEN / 2;
        buf[start..][..b"__TIMESTAMP__".len()].copy_from_slice(b"__TIMESTAMP__");
        let finder = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().1;
        assert!(finder.found_time_macros());
        assert!(finder.found_time());
        assert!(finder.found_timestamp());
        assert!(finder.found_date());
    }

    #[test]
    fn test_find_time_macros_ghost_pattern() {
        // Check the (unlikely) case of a pattern being spread between the
        // start of a chunk and its end.
        let mut buf = vec![0; HASH_BUFFER_SIZE * 3];
        buf[HASH_BUFFER_SIZE..HASH_BUFFER_SIZE + b"__TI".len()].copy_from_slice(b"__TI");
        buf[HASH_BUFFER_SIZE * 2 - "ME__".len()..HASH_BUFFER_SIZE * 2].copy_from_slice(b"ME__");
        let finder = Digest::reader_sync_time_macros(buf.as_slice()).unwrap().1;
        assert!(!finder.found_time_macros());
        assert!(!finder.found_time());
        assert!(!finder.found_timestamp());
        assert!(!finder.found_date());
    }

    /// Bytes of a basedir as [`crate::config::Config`] normalizes them: with a
    /// trailing separator, and lowercased slashes on Windows.
    fn basedir_bytes(dir: &Path) -> Vec<u8> {
        let bytes = format!("{}/", dir.display()).into_bytes();
        #[cfg(target_os = "windows")]
        return crate::util::normalize_win_path(&bytes);
        #[cfg(not(target_os = "windows"))]
        bytes
    }

    /// A dependency file written in one checkout names the other checkout's
    /// files once restored there.
    #[test]
    fn test_depfile_moves_between_trees() {
        let tree_a = std::env::temp_dir().join("tree_a");
        let tree_b = std::env::temp_dir().join("tree_b");
        let depfile = |tree: &Path| {
            let (a, b) = (
                tree.join("src").join("foo.c"),
                tree.join("inc").join("foo.h"),
            );
            format!("foo.o: {} \\\n  {}\n", a.display(), b.display()).into_bytes()
        };

        let original = depfile(&tree_a);
        let mangled = mangle_depfile(&original, &tree_a).unwrap();
        let root = format!("{}{}", tree_a.display(), std::path::MAIN_SEPARATOR);
        assert!(memchr::memmem::find(&mangled, root.as_bytes()).is_none());

        let restored = unmangle_depfile(&mangled, Some(&tree_b)).unwrap().unwrap();
        assert_eq!(&*restored, &depfile(&tree_b)[..]);
    }

    /// Only a path starting with the tree root is rewritten, not one that
    /// merely contains it.
    #[test]
    fn test_depfile_root_only_at_path_start() {
        let tree = std::env::temp_dir().join("tree");
        let elsewhere = format!("../build{}", tree.join("foo.h").display());
        let depfile = format!("foo.o: {} {elsewhere}\n", tree.join("foo.c").display());

        let mangled = mangle_depfile(depfile.as_bytes(), &tree).unwrap();
        let expected = format!(
            "foo.o: {}foo.c {elsewhere}\n",
            String::from_utf8_lossy(DEPFILE_ROOT_MARKER),
        );
        assert_eq!(&*mangled, expected.as_bytes());
    }

    /// A dependency file that names no tree root is restored as is, and one
    /// that does cannot be restored outside every basedir.
    #[test]
    fn test_unmangle_depfile_without_root() {
        let tree = std::env::temp_dir().join("tree");
        let plain = b"foo.o: /usr/include/stdio.h foo.c\n";
        assert!(matches!(
            unmangle_depfile(plain, None).unwrap(),
            Some(Cow::Borrowed(d)) if d == plain
        ));
        assert!(matches!(
            unmangle_depfile(plain, Some(&tree)).unwrap(),
            Some(Cow::Borrowed(d)) if d == plain
        ));

        let depfile = format!("foo.o: {}\n", tree.join("foo.c").display());
        let mangled = mangle_depfile(depfile.as_bytes(), &tree).unwrap();
        assert!(unmangle_depfile(&mangled, None).unwrap().is_none());
    }

    #[test]
    fn test_unmangle_depfile_root_needing_escaping() {
        let tree_a = std::env::temp_dir().join("tree_a");
        let depfile = format!("foo.o: {}\n", tree_a.join("foo.c").display());
        let mangled = mangle_depfile(depfile.as_bytes(), &tree_a).unwrap();
        for name in ["tree b", "tree\tb", "tree#b", "tree$b"] {
            let tree_b = std::env::temp_dir().join(name);
            assert!(
                unmangle_depfile(&mangled, Some(&tree_b)).unwrap().is_none(),
                "{name}"
            );
        }
    }

    fn contents_digest(path: &Path) -> String {
        Digest::reader_sync(std::fs::File::open(path).unwrap()).unwrap()
    }

    fn entry_with_header(
        header: &Path,
        basedirs: &[Vec<u8>],
        tree_root: Option<&Path>,
    ) -> PreprocessorCacheEntry {
        let mut entry = PreprocessorCacheEntry::new();
        entry.add_result(
            "object_key",
            [(contents_digest(header), header.to_path_buf())],
            basedirs,
            tree_root,
        );
        entry
    }

    fn hits(entry: &PreprocessorCacheEntry, tree_root: Option<&Path>) -> bool {
        let digest =
            entry.lookup_result_digest(PreprocessorCacheModeConfig::activated(), tree_root, None);
        digest.as_deref() == Some("object_key")
    }

    /// Two checkouts listed as basedirs share a preprocessor cache entry, so an
    /// entry written by one must be validated against the other's headers, not
    /// against the ones that wrote it. See issue #2863.
    #[test]
    fn test_result_matches_checks_the_tree_being_compiled() {
        use tempfile::TempDir;

        let root = TempDir::new().unwrap();
        let tree_a = root.path().join("treea");
        let tree_b = root.path().join("treeb");
        for (tree, contents) in [
            (&tree_a, "struct S { int a; int b; };"),
            (&tree_b, "struct S { int a; int pad; int b; };"),
        ] {
            std::fs::create_dir_all(tree.join("inc")).unwrap();
            std::fs::write(tree.join("inc").join("cfg.h"), contents).unwrap();
        }
        let basedirs = vec![basedir_bytes(&tree_a), basedir_bytes(&tree_b)];

        let entry = entry_with_header(&tree_a.join("inc").join("cfg.h"), &basedirs, Some(&tree_a));

        assert!(hits(&entry, Some(&tree_a)));
        assert!(!hits(&entry, Some(&tree_b)), "treeb has a different cfg.h");
        assert!(!hits(&entry, None), "nothing to re-root the entry against");
    }

    /// The trees are interchangeable when they do agree, which is what makes
    /// the shared entry worth having.
    #[test]
    fn test_result_matches_across_identical_trees() {
        use tempfile::TempDir;

        let root = TempDir::new().unwrap();
        let tree_a = root.path().join("treea");
        let tree_b = root.path().join("treeb");
        for tree in [&tree_a, &tree_b] {
            std::fs::create_dir_all(tree.join("inc")).unwrap();
            std::fs::write(tree.join("inc").join("cfg.h"), "struct S { int a; };").unwrap();
        }
        let basedirs = vec![basedir_bytes(&tree_a), basedir_bytes(&tree_b)];

        let entry = entry_with_header(&tree_a.join("inc").join("cfg.h"), &basedirs, Some(&tree_a));

        assert!(hits(&entry, Some(&tree_b)));
    }

    /// An include outside every basedir, a system header say, is not part of
    /// any checkout and stays absolute.
    #[test]
    fn test_include_outside_basedirs_stays_absolute() {
        use tempfile::TempDir;

        let root = TempDir::new().unwrap();
        let tree = root.path().join("tree");
        std::fs::create_dir_all(&tree).unwrap();
        let outside = root.path().join("outside.h");
        std::fs::write(&outside, "struct S { int a; };").unwrap();
        let basedirs = vec![basedir_bytes(&tree)];

        let entry = entry_with_header(&outside, &basedirs, Some(&tree));

        assert!(hits(&entry, Some(&tree)));
    }

    /// A header found in a basedir other than the one holding the source, a
    /// separate build tree say, has no counterpart in another checkout that a
    /// list of basedirs could name, so it is only checked for the tree that
    /// recorded it. Re-rooting it at the source's basedir would check a file
    /// the compiler never opened.
    #[test]
    fn test_include_from_another_basedir_is_pinned_to_its_tree() {
        use tempfile::TempDir;

        let root = TempDir::new().unwrap();
        let src = root.path().join("src");
        let build = root.path().join("build");
        let other = root.path().join("other");
        for dir in [&src, &build, &other] {
            std::fs::create_dir_all(dir.join("gen")).unwrap();
        }
        let header = build.join("gen").join("config.h");
        std::fs::write(&header, "#define CONFIG_VALUE 111").unwrap();
        // Where re-rooting at the source's basedir would look.
        std::fs::write(src.join("gen").join("config.h"), "#define CONFIG_VALUE 111").unwrap();
        let basedirs = vec![
            basedir_bytes(&src),
            basedir_bytes(&build),
            basedir_bytes(&other),
        ];

        let tree_root = |dir: &Path| {
            compilation_tree_root(&dir.join("main.c"), root.path(), &basedirs)
                .unwrap()
                .unwrap()
        };
        let src_root = tree_root(&src);

        let entry = entry_with_header(&header, &basedirs, Some(&src_root));

        assert!(hits(&entry, Some(&src_root)));
        assert!(!hits(&entry, Some(&tree_root(&other))));
        assert!(!hits(&entry, None));

        // A compilation outside every basedir pins its result to no tree.
        let outside = entry_with_header(&header, &basedirs, None);
        assert!(hits(&outside, None));
        assert!(!hits(&outside, Some(&src_root)));

        std::fs::write(&header, "#define CONFIG_VALUE 222").unwrap();
        assert!(
            !hits(&entry, Some(&src_root)),
            "the header the compiler read has changed"
        );
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn test_pinned_tree_matches_another_spelling_of_it() {
        use tempfile::TempDir;

        let root = TempDir::new().unwrap();
        let src = root.path().join("src");
        let build = root.path().join("build");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&build).unwrap();
        let header = build.join("config.h");
        std::fs::write(&header, "#define CONFIG_VALUE 111").unwrap();
        let basedirs = vec![basedir_bytes(&src), basedir_bytes(&build)];

        let entry = entry_with_header(&header, &basedirs, Some(&src));

        let respelled = PathBuf::from(src.display().to_string().to_uppercase().replace('\\', "/"));
        assert!(hits(&entry, Some(&respelled)));
    }

    #[test]
    fn test_compilation_tree_root() {
        use tempfile::TempDir;

        let root = TempDir::new().unwrap();
        let tree = root.path().join("tree");
        let basedirs = vec![basedir_bytes(&tree)];
        let outside = root.path().join("elsewhere");

        let source = tree.join("src").join("main.c");
        assert_eq!(
            compilation_tree_root(&source, &outside, &basedirs).unwrap(),
            Some(PathBuf::from(format!("{}/", tree.display())))
        );
        // The working directory stands in for a source file outside the trees.
        assert_eq!(
            compilation_tree_root(&outside.join("main.c"), &tree, &basedirs).unwrap(),
            Some(PathBuf::from(format!("{}/", tree.display())))
        );
        assert_eq!(
            compilation_tree_root(&outside.join("main.c"), &outside, &basedirs).unwrap(),
            None
        );
        assert_eq!(compilation_tree_root(&source, &tree, &[]).unwrap(), None);
    }

    #[test]
    fn test_preprocessor_cache_result_checks_all_includes_when_ignoring_time_macros() {
        use std::fs;

        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let first_path = dir.path().join("first.h");
        let second_path = dir.path().join("second.h");
        let first_contents = b"first\n";
        let second_contents = b"old2\n";

        fs::write(&first_path, first_contents).unwrap();
        fs::write(&second_path, second_contents).unwrap();

        let includes = vec![
            IncludeEntry {
                path: first_path.into_os_string(),
                digest: Digest::reader_sync(first_contents.as_slice()).unwrap(),
                file_size: first_contents.len() as u64,
                mtime: None,
                ctime: None,
            },
            IncludeEntry {
                path: second_path.clone().into_os_string(),
                digest: Digest::reader_sync(second_contents.as_slice()).unwrap(),
                file_size: second_contents.len() as u64,
                mtime: None,
                ctime: None,
            },
        ];

        fs::write(second_path, b"new2\n").unwrap();

        let config = PreprocessorCacheModeConfig {
            ignore_time_macros: true,
            ..PreprocessorCacheModeConfig::activated()
        };

        assert!(!PreprocessorCacheEntry::result_matches(
            &includes, config, None, None
        ));
    }

    /// The parameters of [`preprocessor_cache_entry_hash_key`] that tests vary;
    /// the rest are fixed to a plain C compile.
    #[derive(Default)]
    struct EntryKey<'a> {
        arguments: &'a [&'a str],
        env_vars: &'a [(OsString, OsString)],
        multiarch: bool,
        basedirs: &'a [Vec<u8>],
        /// The working folder; `/work` when `None`.
        cwd: Option<&'a Path>,
        dependency_args: &'a [&'a str],
    }

    impl EntryKey<'_> {
        fn of(&self, input: &Path) -> String {
            let arguments: Vec<_> = self.arguments.iter().map(OsString::from).collect();
            let dependency_args: Vec<_> = self.dependency_args.iter().map(OsString::from).collect();
            preprocessor_cache_entry_hash_key(
                "test_digest",
                Language::C,
                &arguments,
                &[],
                None,
                self.env_vars,
                input,
                self.cwd.unwrap_or(Path::new("/work")),
                &dependency_args,
                false,
                self.multiarch,
                PreprocessorCacheModeConfig::activated(),
                self.basedirs,
                None,
            )
            .unwrap()
            .expect("no time macros in the input")
        }
    }

    fn remembered(path: &Path, contents: &[u8]) -> IncludeEntry {
        let (content_digest, finder) = Digest::reader_sync_time_macros(contents).unwrap();
        IncludeEntry {
            path: path.to_owned().into_os_string(),
            digest: time_macro_adjusted_digest(
                content_digest,
                &finder,
                path,
                timestamp_mtime(&finder, path),
            )
            .unwrap(),
            file_size: contents.len() as u64,
            mtime: None,
            ctime: None,
        }
    }

    #[test]
    fn test_preprocessor_cache_result_detects_an_edit_to_a_date_header() {
        use std::fs;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let path = dir.path().join("date.h");
        let before = b"#define VAL 1\nstatic const char *bd = __DATE__;\n";
        let after = b"#define VAL 2\nstatic const char *bd = __DATE__;\n";
        assert_eq!(before.len(), after.len());

        fs::write(&path, before).unwrap();
        let includes = vec![remembered(&path, before)];
        let config = PreprocessorCacheModeConfig::activated();
        assert!(
            PreprocessorCacheEntry::result_matches(&includes, config, None, None),
            "an unchanged header must still match"
        );

        fs::write(&path, after).unwrap();
        assert!(
            !PreprocessorCacheEntry::result_matches(&includes, config, None, None),
            "a same-size edit to a header containing __DATE__ must not match"
        );
    }

    #[test]
    fn test_preprocessor_cache_result_detects_a_new_mtime_on_a_timestamp_header() {
        use std::fs;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let path = dir.path().join("stamp.h");
        let contents = b"static const char *bt = __TIMESTAMP__;\n";
        fs::write(&path, contents).unwrap();
        let config = PreprocessorCacheModeConfig::activated();

        let includes = vec![remembered(&path, contents)];
        assert!(
            PreprocessorCacheEntry::result_matches(&includes, config, None, None),
            "a header whose mtime has not moved must still match"
        );

        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(std::time::UNIX_EPOCH))
            .unwrap();
        assert!(
            !PreprocessorCacheEntry::result_matches(&includes, config, None, None),
            "a header containing __TIMESTAMP__ must not match across an mtime change"
        );
    }

    #[test]
    fn test_preprocessor_cache_entry_hash_key_follows_the_input_files_timestamp() {
        use std::fs;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let path = dir.path().join("input.c");
        fs::write(&path, b"const char *s(void) { return __TIMESTAMP__; }\n").unwrap();
        let config = PreprocessorCacheModeConfig::activated();
        let key = |path: &Path| {
            preprocessor_cache_entry_hash_key(
                "compiler-digest",
                Language::C,
                &[],
                &[],
                None,
                &[],
                path,
                Path::new("/work"),
                &[],
                false,
                false,
                config,
                &[],
                None,
            )
            .unwrap()
            .unwrap()
        };

        let before = key(&path);
        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(std::time::UNIX_EPOCH))
            .unwrap();
        assert_ne!(
            before,
            key(&path),
            "the key must follow the input file's mtime when it contains __TIMESTAMP__"
        );
    }

    #[test]
    fn test_preprocessor_cache_entry_hash_key_basedirs() {
        #[cfg(target_os = "windows")]
        use crate::util::normalize_win_path;
        use std::fs;
        use tempfile::TempDir;

        // Create two different base directories
        let dir1 = TempDir::new().unwrap();
        let dir2 = TempDir::new().unwrap();
        let dirs = [&dir1, &dir2]
            .iter()
            .map(|dir| {
                let bytes = dir.path().to_string_lossy().into_owned().into_bytes();
                #[cfg(target_os = "windows")]
                return normalize_win_path(&bytes);
                #[cfg(not(target_os = "windows"))]
                bytes
            })
            .collect::<Vec<_>>();

        // Create identical files with the same relative path in each directory
        let file1_path = dir1.path().join("test.c");
        let file2_path = dir2.path().join("test.c");

        let content = b"int main() { return 0; }";
        fs::write(&file1_path, content).unwrap();
        fs::write(&file2_path, content).unwrap();

        let key = |input: &Path, basedirs: &[Vec<u8>]| {
            EntryKey {
                basedirs,
                ..Default::default()
            }
            .of(input)
        };

        // Test 1: With basedirs, hashes should be the same
        assert_eq!(
            key(&file1_path, &dirs),
            key(&file2_path, &dirs),
            "Hashes should be equal when using basedirs with identical files in different directories"
        );

        // Test 2: With basedir1 for first, and basedir2 for second, hashes should be the same
        assert_eq!(
            key(&file1_path, &dirs[..1]),
            key(&file2_path, &dirs[1..]),
            "Hashes should be equal when using basedirs with identical files in different directories"
        );

        // Test 3: Without basedirs, hashes should be different
        assert_ne!(
            key(&file1_path, &[]),
            key(&file2_path, &[]),
            "Hashes should be different without basedirs for files in different directories"
        );
    }

    #[test]
    fn test_preprocessor_cache_entry_hash_key_multiarch() {
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let file = dir.path().join("test.c");
        std::fs::write(&file, b"int main() { return 0; }").unwrap();
        let basedir = dir.path().to_string_lossy().into_owned().into_bytes();
        #[cfg(target_os = "windows")]
        let basedir = crate::util::normalize_win_path(&basedir);
        let key = |arguments: &[&str], multiarch: bool| {
            EntryKey {
                arguments,
                multiarch,
                basedirs: std::slice::from_ref(&basedir),
                ..Default::default()
            }
            .of(&file)
        };

        let fat = ["-arch", "x86_64", "-arch", "arm64"];
        assert_ne!(key(&fat, true), key(&fat, false));
    }

    #[test]
    fn test_preprocessor_cache_entry_hash_key_dtlto_inputs() {
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let file = dir.path().join("test.c");
        std::fs::write(&file, b"int main() { return 0; }").unwrap();
        let key = |digest: Option<&str>| {
            let env_vars: Vec<_> = digest
                .map(|d| (crate::dtlto::INPUTS_DIGEST_VAR.into(), d.into()))
                .into_iter()
                .collect();
            EntryKey {
                env_vars: &env_vars,
                ..Default::default()
            }
            .of(&file)
        };

        assert_ne!(key(None), key(Some("a")));
        assert_ne!(key(Some("a")), key(Some("b")));
    }

    /// A direct hit hands back a result key of the normal key, so each variable of the normal
    /// key, and the variables that change only the preprocessor's output, change the direct key.
    #[test]
    fn the_direct_env_covers_the_normal_env() {
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let file = dir.path().join("test.c");
        std::fs::write(&file, b"int main() { return 0; }").unwrap();
        let key = |var: Option<(&str, &str)>| {
            let env_vars: Vec<(OsString, OsString)> = var
                .map(|(name, value)| (name.into(), value.into()))
                .into_iter()
                .collect();
            EntryKey {
                env_vars: &env_vars,
                ..Default::default()
            }
            .of(&file)
        };
        // The direct list before it was one list with the normal list.
        let old_direct = [
            "SCCACHE_C_CUSTOM_CACHE_BUSTER",
            crate::dtlto::INPUTS_DIGEST_VAR,
            "CPATH",
            "C_INCLUDE_PATH",
            "CPLUS_INCLUDE_PATH",
            "OBJC_INCLUDE_PATH",
            "OBJCPLUS_INCLUDE_PATH",
        ];
        let names = KEY_ENV_VARS
            .iter()
            .chain(&old_direct)
            .chain(&["DEVELOPER_DIR", "SOURCE_DATE_EPOCH"]);
        for name in names {
            assert!(in_direct_key_env(OsStr::new(name)), "{name}");
            assert_ne!(key(None), key(Some((name, "a"))), "{name}");
            assert_ne!(key(Some((name, "a"))), key(Some((name, "b"))), "{name}");
        }
        assert_eq!(
            key(None),
            key(Some(("TMPDIR", "/tmp/x"))),
            "TMPDIR is not in the key"
        );
    }

    /// The names of the dependency flags are in the direct key, and whether `-MF`, `-MT` and
    /// `-MQ` are given; their values are not.
    #[test]
    fn the_direct_key_has_the_dependency_flag_names() {
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let file = dir.path().join("test.c");
        std::fs::write(&file, b"int main() { return 0; }").unwrap();
        let key = |dependency_args: &[&str]| {
            EntryKey {
                dependency_args,
                ..Default::default()
            }
            .of(&file)
        };
        assert_ne!(key(&[]), key(&["-MD"]));
        assert_ne!(key(&["-MD"]), key(&["-MMD"]));
        assert_ne!(key(&["-MMD"]), key(&["-MMD", "-MP"]));
        assert_ne!(key(&["-MD"]), key(&["-MD", "-MG"]));
        assert_eq!(
            key(&["-MD", "-MF", "a.d"]),
            key(&["-MD", "-MF", "b.d"]),
            "the value of -MF"
        );
        assert_eq!(
            key(&["-MD", "-MT", "a"]),
            key(&["-MD", "-MT", "b"]),
            "the value of -MT"
        );
        assert_eq!(
            key(&["-MD", "-MQ", "a"]),
            key(&["-MD", "-MQ", "b"]),
            "the value of -MQ"
        );
        assert_ne!(key(&["-MD", "-MT", "x"]), key(&["-MD"]), "-MT given");
        assert_ne!(key(&["-MD", "-MF", "x"]), key(&["-MD"]), "-MF given");
        assert_ne!(key(&["-MD", "-MT", "x"]), key(&["-MD", "-MQ", "x"]));
        assert_eq!(
            key(&["-MD", "-MF", "x.d"]),
            key(&["-MF", "x.d", "-MD"]),
            "the order"
        );
        assert_eq!(
            key(&["-MF", "-MD"]),
            key(&["-MF", "x.d"]),
            "a value that looks like a flag"
        );
    }

    /// The working folder is in the direct key as the path from the tree root: two working
    /// folders of one tree give two keys (a relative `-I` finds other headers there), also two
    /// build folders next to the tree, which are basedirs themselves; the same folder in two
    /// clones gives one key.
    #[test]
    fn the_direct_key_has_the_working_folder_from_the_tree_root() {
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let basedir = |path: &Path| {
            let bytes = format!("{}/", path.display()).into_bytes();
            #[cfg(target_os = "windows")]
            return crate::util::normalize_win_path(&bytes);
            #[cfg(not(target_os = "windows"))]
            bytes
        };
        // Two clones `one` and `two`: `<clone>/p` (the tree, with `x.c`), `<clone>/p/a`,
        // `<clone>/p/b`, and the build folders `<clone>/build-a` and `<clone>/build-b`.
        let clone = |name: &str| {
            let clone = dir.path().join(name);
            for folder in ["p/a", "p/b", "build-a", "build-b"] {
                std::fs::create_dir_all(clone.join(folder)).unwrap();
            }
            std::fs::write(clone.join("p/x.c"), b"int main() { return 0; }").unwrap();
            clone
        };
        let (one, two) = (clone("one"), clone("two"));
        let key = |clone: &Path, cwd: &str| {
            let basedirs = [
                basedir(&clone.join("p")),
                basedir(&clone.join("build-a")),
                basedir(&clone.join("build-b")),
            ];
            EntryKey {
                basedirs: &basedirs,
                cwd: Some(&clone.join(cwd)),
                ..Default::default()
            }
            .of(&clone.join("p/x.c"))
        };
        assert_ne!(
            key(&one, "p/a"),
            key(&one, "p/b"),
            "two folders in one tree"
        );
        assert_ne!(
            key(&one, "p"),
            key(&one, "p/a"),
            "the root and a folder in it"
        );
        assert_ne!(
            key(&one, "build-a"),
            key(&one, "build-b"),
            "two build folders next to one tree"
        );
        assert_eq!(
            key(&one, "p/a"),
            key(&two, "p/a"),
            "one folder in two clones"
        );
        assert_eq!(key(&one, "p"), key(&two, "p"), "the roots of two clones");
        assert_eq!(
            key(&one, "build-a"),
            key(&two, "build-a"),
            "one build folder in two clones"
        );
        // No basedir: the whole path.
        let file = one.join("p/x.c");
        let plain = |cwd: &Path| {
            EntryKey {
                cwd: Some(cwd),
                ..Default::default()
            }
            .of(&file)
        };
        assert_ne!(plain(&one.join("p")), plain(&two.join("p")), "no basedir");
    }

    #[test]
    fn the_path_from_a_folder_to_another() {
        let from = |a: &str, b: &str| path_from(Path::new(a), Path::new(b));
        assert_eq!(from("/r/p", "/r/p"), Path::new(""));
        assert_eq!(from("/r/p", "/r/p/a/b"), Path::new("a/b"));
        assert_eq!(from("/r/p", "/r/build"), Path::new("../build"));
        assert_eq!(from("/r/p/q", "/s"), Path::new("../../../s"));
    }

    /// An entry holds no timestamps, so an entry made from a copy of the tree, with other file
    /// times, has the same bytes (phase 17 shares entries between machines). Before, an entry
    /// held the mtime and ctime of each include older than the start of its compile.
    #[test]
    fn an_entry_from_a_copy_of_the_tree_has_the_same_bytes() {
        use std::fs::{File, FileTimes};
        use std::time::{Duration, UNIX_EPOCH};
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let tree = |name: &str, mtime: u64| {
            let root = dir.path().join(name);
            std::fs::create_dir_all(root.join("inc")).unwrap();
            for header in ["inc/a.h", "inc/b.h"] {
                let path = root.join(header);
                std::fs::write(&path, header).unwrap();
                let old = UNIX_EPOCH + Duration::from_secs(mtime);
                let file = File::options().write(true).open(&path).unwrap();
                file.set_times(FileTimes::new().set_modified(old).set_accessed(old))
                    .unwrap();
            }
            root
        };
        let entry_bytes = |root: &Path| {
            let basedirs = [format!("{}/", root.display()).into_bytes()];
            #[cfg(target_os = "windows")]
            let basedirs = [crate::util::normalize_win_path(&basedirs[0])];
            let files = [
                ("da".to_owned(), root.join("inc/a.h")),
                ("db".to_owned(), root.join("inc/b.h")),
            ];
            let mut entry = PreprocessorCacheEntry::new();
            entry.add_result(&"0".repeat(64), files, &basedirs, Some(root));
            let mut bytes = vec![];
            entry.serialize_to(&mut bytes).unwrap();
            bytes
        };
        let one = entry_bytes(&tree("one", 1_000_000));
        let two = entry_bytes(&tree("two", 2_000_000));
        assert!(one == two, "the two entries differ");
    }

    /// The direct key of fixed inputs. When it changes, raise `FORMAT_VERSION` (old entries
    /// would be found under the new key otherwise) and pin the new value. Unix only: the key
    /// holds paths.
    #[cfg(unix)]
    #[test]
    fn a_direct_key_of_fixed_inputs_does_not_change() {
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let root = dir.path().join("p");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join("build")).unwrap();
        let input = root.join("src/x.c");
        std::fs::write(&input, b"#include \"x.h\"\nint x(void) { return X; }\n").unwrap();
        let basedirs = [format!("{}/", root.display()).into_bytes()];
        let env_vars = [
            ("MACOSX_DEPLOYMENT_TARGET".into(), "11.0".into()),
            ("SOURCE_DATE_EPOCH".into(), "0".into()),
            ("TMPDIR".into(), "/tmp/a".into()),
        ];
        let key = EntryKey {
            arguments: &["-c", "-O2", "-Iinc", "-DROOT=1"],
            env_vars: &env_vars,
            basedirs: &basedirs,
            cwd: Some(&root.join("build")),
            dependency_args: &["-MD", "-MT", "x.o", "-MF", "x.d"],
            ..Default::default()
        }
        .of(&input);
        assert_eq!(
            key,
            "4746ddba5ddca837896aeccfd96fbe2c22eedbe804ef18a87396762631864d5f"
        );
    }

    /// A stored entry is untrusted bytes: a result key that is not a key of the fork (64
    /// lowercase hex digits) makes the whole entry unreadable, which the reader takes as a miss.
    #[test]
    fn an_entry_with_a_bad_result_key_is_not_read() {
        let bytes_with = |result_key: &str| {
            let mut entry = PreprocessorCacheEntry::new();
            let files: [(String, PathBuf); 0] = [];
            entry.add_result(result_key, files, &[], None);
            let mut bytes = vec![];
            entry.serialize_to(&mut bytes).unwrap();
            bytes
        };
        let good = "0123456789abcdef".repeat(4);
        assert!(PreprocessorCacheEntry::read(&bytes_with(&good)).is_ok());
        let bad = [
            "result".to_owned(),
            good.to_uppercase(),
            good[1..].to_owned(),
            format!("{good}0"),
            format!("../{}", &good[3..]),
            String::new(),
        ];
        for key in bad {
            assert!(
                PreprocessorCacheEntry::read(&bytes_with(&key)).is_err(),
                "{key:?}"
            );
        }
    }

    /// An entry of another format reads as no entry; its bytes are never decoded.
    #[test]
    fn an_entry_of_another_format_is_not_read() {
        let mut bytes = vec![];
        PreprocessorCacheEntry::new()
            .serialize_to(&mut bytes)
            .unwrap();
        bytes[0] = 2;
        assert!(matches!(
            PreprocessorCacheEntry::read(&bytes),
            Err(Error::UnknownFormat(2))
        ));
    }

    /// A [`FileClock`] that stays at one time, so that a test decides whether a file is settled.
    struct FixedClock(SystemTime);

    impl FileClock for FixedClock {
        fn now(&self) -> SystemTime {
            self.0
        }
    }

    /// A memo of its own (no state shared with other tests) whose clock is at `now`.
    fn memo_at(now: SystemTime, max: usize) -> FileDigests {
        FileDigests::new(max, Arc::new(FixedClock(now)))
    }

    /// The later of the mtime and the ctime of `path`.
    #[cfg(unix)]
    fn last_change(path: &Path) -> SystemTime {
        use std::os::unix::fs::MetadataExt;
        let meta = std::fs::metadata(path).unwrap();
        let ctime =
            SystemTime::UNIX_EPOCH + Duration::new(meta.ctime() as u64, meta.ctime_nsec() as u32);
        meta.modified().unwrap().max(ctime)
    }

    /// Sets the mtime of `path` one hour back. The ctime cannot be set; it stays the time of
    /// this call.
    #[cfg(unix)]
    fn set_old_mtime(path: &Path) {
        let old = SystemTime::now() - Duration::from_secs(3600);
        let file = std::fs::File::options().write(true).open(path).unwrap();
        file.set_times(std::fs::FileTimes::new().set_modified(old))
            .unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn an_unsettled_file_is_hashed_again() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("header.h");
        std::fs::write(&path, b"int x;\n").unwrap();
        let wanted = Digest::reader_sync(&b"int x;\n"[..]).unwrap();

        // Less than 2 s after the mtime and the ctime.
        let digests = memo_at(last_change(&path) + Duration::from_secs(1), 10);
        assert_eq!(digests.file_digest(&path, None).unwrap().0, wanted);
        assert_eq!(digests.len(), 0);

        // An old mtime is not enough: the ctime is still recent.
        set_old_mtime(&path);
        let digests = memo_at(last_change(&path) + Duration::from_secs(1), 10);
        assert_eq!(digests.file_digest(&path, None).unwrap().0, wanted);
        assert_eq!(digests.len(), 0);
    }

    #[test]
    #[cfg(unix)]
    fn a_settled_file_is_remembered() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("header.h");
        std::fs::write(&path, b"#define A __DATE__\n").unwrap();
        set_old_mtime(&path);
        let digests = memo_at(last_change(&path) + Duration::from_secs(3), 10);

        let (digest, finder) = digests.file_digest(&path, None).unwrap();
        assert_eq!(digests.len(), 1);
        assert!(digests.remembers(&path));
        assert!(finder.found_date() && !finder.found_time());

        let (again, again_finder) = digests.file_digest(&path, None).unwrap();
        assert_eq!(digest, again);
        assert!(again_finder.found_date() && !again_finder.found_time());
        assert_eq!(digests.len(), 1);
    }

    #[test]
    #[cfg(unix)]
    fn a_changed_stat_is_hashed_again() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("header.h");
        std::fs::write(&path, b"int a;\n").unwrap();
        set_old_mtime(&path);
        let digests = memo_at(last_change(&path) + Duration::from_secs(3), 10);
        let (digest, _) = digests.file_digest(&path, None).unwrap();
        assert!(digests.remembers(&path));

        // Another length, so another stat.
        std::fs::write(&path, b"int longer_name;\n").unwrap();
        let (new_digest, _) = digests.file_digest(&path, None).unwrap();
        assert_ne!(digest, new_digest);
        assert_eq!(
            new_digest,
            Digest::reader_sync(&b"int longer_name;\n"[..]).unwrap()
        );
    }

    #[test]
    #[cfg(unix)]
    fn the_memo_is_cleared_at_its_bound() {
        let dir = tempfile::tempdir().unwrap();
        let paths: Vec<_> = (0..3)
            .map(|i| {
                let path = dir.path().join(format!("h{i}.h"));
                std::fs::write(&path, format!("int h{i};\n")).unwrap();
                set_old_mtime(&path);
                path
            })
            .collect();
        let settled = paths.iter().map(|path| last_change(path)).max().unwrap();
        let digests = memo_at(settled + Duration::from_secs(3), 2);

        digests.file_digest(&paths[0], None).unwrap();
        digests.file_digest(&paths[1], None).unwrap();
        assert_eq!(digests.len(), 2);
        digests.file_digest(&paths[2], None).unwrap();
        assert!(digests.len() <= 2);
        assert!(digests.remembers(&paths[2]));
    }

    /// A [`FileClock`] that appends a line to a file each time it is read, at a time well
    /// after the file was last changed.
    #[cfg(unix)]
    struct AppendingClock {
        path: PathBuf,
        now: SystemTime,
    }

    #[cfg(unix)]
    impl FileClock for AppendingClock {
        fn now(&self) -> SystemTime {
            let mut file = std::fs::File::options()
                .append(true)
                .open(&self.path)
                .unwrap();
            file.write_all(b"int more;\n").unwrap();
            self.now
        }
    }

    /// The clock is read before the file, as the start of a compile is: the time that decides
    /// whether a file is settled is never later than the read of the file.
    #[test]
    #[cfg(unix)]
    fn the_clock_is_read_before_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("header.h");
        std::fs::write(&path, b"int a;\n").unwrap();
        let clock = AppendingClock {
            path: path.clone(),
            now: SystemTime::now() + Duration::from_secs(3600),
        };
        let digests = FileDigests::new(10, Arc::new(clock));

        let (digest, _) = digests.file_digest(&path, None).unwrap();
        assert_eq!(
            digest,
            Digest::reader_sync(&b"int a;\nint more;\n"[..]).unwrap()
        );
        assert!(digests.remembers(&path));
    }

    #[test]
    #[cfg(unix)]
    fn two_memos_share_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("header.h");
        std::fs::write(&path, b"int a;\n").unwrap();
        set_old_mtime(&path);
        let now = last_change(&path) + Duration::from_secs(3);
        let (one, other) = (memo_at(now, 10), memo_at(now, 10));

        one.file_digest(&path, None).unwrap();
        assert!(one.remembers(&path));
        assert_eq!(other.len(), 0);
        assert!(!other.remembers(&path));
    }

    /// Writes `contents` to `path` until its ctime changes: file timestamps come
    /// from a coarse clock, which ticks once a second on some filesystems.
    #[cfg(unix)]
    fn rewrite_with_new_ctime(path: &Path, contents: &[u8]) {
        let ctime = || {
            std::fs::metadata(path)
                .unwrap()
                .ctime_or_creation()
                .unwrap()
        };
        let before = ctime();
        for _ in 0..300 {
            std::thread::sleep(Duration::from_millis(10));
            std::fs::write(path, contents).unwrap();
            if ctime() != before {
                return;
            }
        }
        panic!("the ctime of {} did not change", path.display());
    }

    #[test]
    #[cfg(unix)]
    fn test_file_digest_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("header.h");
        std::fs::write(&path, b"#define A __DATE__\n").unwrap();
        // Far enough ahead for the file to count as settled.
        let digests = memo_at(SystemTime::now() + Duration::from_secs(60), 10);

        let (digest, finder) = digests.file_digest(&path, None).unwrap();
        assert!(digests.remembers(&path));
        assert!(finder.found_date() && !finder.found_time());

        let (cached_digest, cached_finder) = digests.file_digest(&path, None).unwrap();
        assert_eq!(digest, cached_digest);
        assert!(cached_finder.found_date() && !cached_finder.found_time());

        // Same size, different contents, mtime put back: the ctime still changes.
        let mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
        rewrite_with_new_ctime(&path, b"#define B __TIME__\n");
        filetime::set_file_mtime(&path, filetime::FileTime::from_system_time(mtime)).unwrap();

        let (new_digest, new_finder) = digests.file_digest(&path, None).unwrap();
        assert_ne!(digest, new_digest);
        assert_eq!(
            new_digest,
            Digest::reader_sync(&b"#define B __TIME__\n"[..]).unwrap()
        );
        assert!(new_finder.found_time() && !new_finder.found_date());
    }

    #[test]
    #[cfg(unix)]
    fn test_file_digest_cache_through_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("real.h");
        let link = dir.path().join("link.h");
        std::fs::write(&target, b"int a;\n").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let digests = memo_at(SystemTime::now() + Duration::from_secs(60), 10);

        let lstat = std::fs::symlink_metadata(&link).unwrap();
        let (digest, _) = digests.file_digest(&link, Some(&lstat)).unwrap();
        assert!(digests.remembers(&link));

        // The link itself is untouched, so its lstat is the same: only the
        // target's stat can tell that the contents changed.
        rewrite_with_new_ctime(&target, b"int b;\n");
        let lstat = std::fs::symlink_metadata(&link).unwrap();
        let (new_digest, _) = digests.file_digest(&link, Some(&lstat)).unwrap();
        assert_ne!(digest, new_digest);
        assert_eq!(new_digest, Digest::reader_sync(&b"int b;\n"[..]).unwrap());
    }

    #[test]
    fn test_deserialize_os_string_matches_serde_encoding() {
        #[derive(Deserialize)]
        struct Path(#[serde(deserialize_with = "deserialize_os_string")] OsString);

        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut paths = vec![
            OsString::new(),
            OsString::from("/usr/include/stdio.h"),
            OsString::from("/home/\u{e9}t\u{e9}/header with spaces.h"),
        ];
        #[cfg(unix)]
        paths.push(std::os::unix::ffi::OsStringExt::from_vec(vec![
            b'/', 0xff, 0xfe, b'x',
        ]));
        for path in paths {
            let encoded = bincode::serialize(&path).unwrap();
            let decoded: Path = bincode::deserialize(&encoded).unwrap();
            assert_eq!(decoded.0, path);
        }
    }

    #[test]
    fn test_deserialize_os_string_from_other_platform() {
        #[derive(Deserialize)]
        struct Path(#[serde(deserialize_with = "deserialize_os_string")] OsString);
        #[derive(Serialize)]
        enum OsStringRepr {
            Unix(Vec<u8>),
            Windows(Vec<u16>),
        }

        let other = if cfg!(unix) {
            OsStringRepr::Windows(vec![u16::from(b'a')])
        } else {
            OsStringRepr::Unix(b"a".to_vec())
        };
        let encoded = bincode::serialize(&other).unwrap();
        match bincode::deserialize::<Path>(&encoded) {
            Ok(path) => panic!("read {:?} from another platform", path.0),
            Err(e) => assert!(e.to_string().contains("another platform"), "{e}"),
        }
    }

    #[test]
    fn test_preprocessor_cache_entry_roundtrip() {
        let mut entry = PreprocessorCacheEntry::new();
        let includes = (0..300)
            .map(|i| IncludeEntry {
                path: OsString::from(format!("/usr/include/c++/14/header{i}.h")),
                digest: format!("digest{i}"),
                file_size: i,
                mtime: Some(Timestamp::from(SystemTime::UNIX_EPOCH)),
                ctime: None,
            })
            .collect();
        entry.number_of_entries = 300;
        entry.results.insert(
            "0123456789abcdef".repeat(4),
            ResultEntry {
                valid_for: ValidFor::AnyTree,
                includes,
            },
        );

        let mut buf = vec![];
        entry.serialize_to(&mut buf).unwrap();
        assert_eq!(PreprocessorCacheEntry::read(&buf).unwrap(), entry);
    }
}
