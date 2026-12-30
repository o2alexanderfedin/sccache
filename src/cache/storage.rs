// Copyright 2026 Mozilla Foundation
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

use std::path::PathBuf;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::cache::cache_io::{Cache, CacheMode, CacheRead, CacheWrite};
use crate::cache::multilevel::MultiLevelStats;
#[cfg(any_cache_remote)]
use crate::cache::utils::normalize_key;
use crate::compiler::{FileDigests, PreprocessorCacheEntry, SearchListMemo};
use crate::config::PreprocessorCacheModeConfig;
use crate::errors::*;

/// What preprocessor cache mode (direct mode) did for one compile, as
/// [`PreprocessorCacheStorage::record_direct`] gets it.
///
/// Each compile with direct mode on gives one lookup outcome: `Hit`, `NoEntry`, `Changed`,
/// `Fault`, `NotAllowed`, or with verify mode on `VerifyOk`, `VerifyMismatch` or
/// `VerifyFailed` in place of `Hit`. A rule that refuses the entry of a compile after the
/// preprocessor ran gives `EntryRefused` as well; that compile has its lookup outcome already.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectOutcome {
    /// An entry whose include files did not change gave the result key.
    Hit,
    /// No entry, or an entry that cannot be read.
    NoEntry,
    /// An entry, but its include files changed (or it is for another tree).
    Changed,
    /// The storage could not give the entry (a disk or network fault).
    Fault,
    /// A rule refused direct mode before the lookup; the name is the rule
    /// (see `compiler::direct_rules`). No entry is read or written.
    NotAllowed(&'static str),
    /// A rule refused the entry of a compile after the preprocessor ran; no entry is written.
    EntryRefused(&'static str),
    /// Verify mode: an entry was found, the preprocessor ran, and its key is the entry's
    /// result key.
    VerifyOk,
    /// Verify mode: an entry was found, and the key of the preprocessor output is not its
    /// result key, with no input changed during the compile: a real key difference. The
    /// compile used the key of the output, and the entry was removed.
    VerifyMismatch,
    /// Verify mode: an entry was found, but the check gave no answer: the preprocessor failed
    /// (exit code, signal, or it did not start), or an input changed during the compile. A
    /// preprocessor with a non-zero exit code removed the entry; else the entry stays.
    VerifyFailed,
}

/// The counts of direct mode of a storage that counts what [`DirectOutcome`]s it got, as
/// `sccache --show-stats` shows them (see [`PreprocessorCacheStorage::direct_stats`]). Each
/// compile with direct mode on counts once: in `hits`, in `misses`, or in `verify_checks`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirectStats {
    /// `Hit`: the entry gave the result key, and the preprocessor did not run.
    pub hits: u64,
    /// `NoEntry`, `Changed`, `NotAllowed` and `Fault`.
    pub misses: u64,
    /// `VerifyOk`, `VerifyMismatch` and `VerifyFailed`.
    pub verify_checks: u64,
    /// `VerifyMismatch`.
    pub verify_mismatches: u64,
    /// `VerifyFailed`.
    pub verify_failed: u64,
}

impl DirectStats {
    /// The counts since `earlier`, a snapshot of the same counts.
    pub fn since(self, earlier: DirectStats) -> DirectStats {
        DirectStats {
            hits: self.hits.saturating_sub(earlier.hits),
            misses: self.misses.saturating_sub(earlier.misses),
            verify_checks: self.verify_checks.saturating_sub(earlier.verify_checks),
            verify_mismatches: self
                .verify_mismatches
                .saturating_sub(earlier.verify_mismatches),
            verify_failed: self.verify_failed.saturating_sub(earlier.verify_failed),
        }
    }
}

/// The peer counts of a storage that asks other machines for entries, as `sccache --show-stats`
/// shows them (see [`CacheStorage::peer_stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PeerStats {
    /// The asks that a peer did not answer in time.
    pub timeouts: u64,
    /// The other faults of a peer: a wrong answer, a broken connection or an error.
    pub faults: u64,
    /// The asks that did not go to a peer, because the peer failed again and again.
    pub skipped: u64,
    /// The copies that went on with another peer after a peer failed.
    pub switches: u64,
}

impl PeerStats {
    /// The counts since `earlier`, a snapshot of the same counts.
    pub fn since(self, earlier: PeerStats) -> PeerStats {
        PeerStats {
            timeouts: self.timeouts.saturating_sub(earlier.timeouts),
            faults: self.faults.saturating_sub(earlier.faults),
            skipped: self.skipped.saturating_sub(earlier.skipped),
            switches: self.switches.saturating_sub(earlier.switches),
        }
    }
}

/// Result of [`Storage::get_path`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GetPathResult {
    /// Cache hit: the entry lives at this filesystem path.
    Found(PathBuf),
    /// Cache miss: the key is not in the cache.
    Miss,
    /// This backend does not support direct file access; use `get`/`get_raw` instead.
    Unsupported,
}

/// An interface to cache storage.
#[async_trait]
pub trait CacheStorage: Send + Sync {
    /// Get a cache entry by `key`.
    ///
    /// If an error occurs, this method should return a `Cache::Error`.
    /// If nothing fails but the entry is not found in the cache,
    /// it should return a `Cache::Miss`.
    /// If the entry is successfully found in the cache, it should
    /// return a `Cache::Hit`.
    async fn get(&self, key: &str) -> Result<Cache>;

    /// Get a parsed cache entry and, when supported, the same entry's raw bytes.
    ///
    /// Multi-level caches use the raw bytes to backfill faster levels. The
    /// default preserves compatibility with existing backends by retaining
    /// the historical second `get_raw()` call; raw-capable backends can
    /// override this to avoid reading a hit twice.
    async fn get_with_raw(&self, key: &str) -> Result<(Cache, Option<Bytes>)> {
        let cache = self.get(key).await?;
        let raw = if matches!(&cache, Cache::Hit(_)) {
            match self.get_raw(key).await {
                Ok(raw) => raw,
                Err(error) => {
                    debug!("Failed to get raw bytes for cache backfill: {}", error);
                    None
                }
            }
        } else {
            None
        };
        Ok((cache, raw))
    }

    /// Whether [`put`](Self::put) wants entries whose objects are not compressed, for a storage
    /// that compresses or deduplicates them itself. Such a storage returns its hits through
    /// [`CacheRead::from_plain`].
    fn plain_entries(&self) -> bool {
        false
    }

    /// Put `entry` in the cache under `key`.
    ///
    /// Returns a `Future` that will provide the result or error when the put is
    /// finished.
    async fn put(&self, key: &str, entry: CacheWrite) -> Result<Duration>;

    /// Get raw serialized cache entry bytes by `key` (for multi-level backfill).
    /// Returns `None` if the entry is not found, or if the implementation doesn't support raw access.
    /// This is used by multi-level caches to backfill faster levels.
    async fn get_raw(&self, _key: &str) -> Result<Option<Bytes>> {
        Ok(None)
    }

    /// Put raw serialized cache entry bytes under `key` (for multi-level backfill).
    /// Returns an error if the implementation doesn't support raw access.
    /// This is used by multi-level caches to backfill faster levels.
    async fn put_raw(&self, _key: &str, _data: Bytes) -> Result<Duration> {
        Err(anyhow!("put_raw not implemented for this storage backend"))
    }

    /// Check the cache capability.
    ///
    /// - `Ok(CacheMode::ReadOnly)` means cache can only be used to `get`
    ///   cache.
    /// - `Ok(CacheMode::ReadWrite)` means cache can do both `get` and `put`.
    /// - `Err(err)` means cache is not setup correctly or not match with
    ///   users input (for example, user try to use `ReadWrite` but cache
    ///   is `ReadOnly`).
    ///
    /// We will provide a default implementation which returns
    /// `Ok(CacheMode::ReadWrite)` for service that doesn't
    /// support check yet.
    async fn check(&self) -> Result<CacheMode> {
        Ok(CacheMode::ReadWrite)
    }

    /// Get the storage location.
    fn location(&self) -> String;

    /// Get the cache backend type name (e.g., "disk", "redis", "s3").
    /// Used for statistics and display purposes.
    fn cache_type_name(&self) -> &'static str {
        "unknown"
    }

    /// Get the current storage usage, if applicable.
    async fn current_size(&self) -> Result<Option<u64>>;

    /// Get the maximum storage size, if applicable.
    async fn max_size(&self) -> Result<Option<u64>>;

    /// Get multi-level cache statistics, if this is a multi-level storage.
    fn multilevel_stats(&self) -> Option<MultiLevelStats> {
        None
    }

    /// The peer counts since the storage was made, for a storage that asks other machines for
    /// entries. The storage keeps the counts, and the server shows them since the last zero of
    /// the stats. It must not block. `None`: the storage asks no peers, and `--show-stats`
    /// shows no peer lines.
    fn peer_stats(&self) -> Option<PeerStats> {
        None
    }

    /// Return the base directories for path normalization if configured
    fn basedirs(&self) -> &[Vec<u8>] {
        &[]
    }

    /// Return the filesystem path of the cached entry for `key`.
    /// Default impl returns [`GetPathResult::Unsupported`].
    async fn get_path(&self, _key: &str) -> Result<GetPathResult> {
        Ok(GetPathResult::Unsupported)
    }
}

/// An interface for preprocessor cache storage
/// Preprocessor cache will include the source code into the hash.
/// Not all storage supports preprocessor cache, since this requires the underlying file system supports random read/write.
#[async_trait]
pub trait PreprocessorCacheStorage: Send + Sync {
    /// Return the config for preprocessor cache mode if applicable
    fn preprocessor_cache_mode_config(&self) -> PreprocessorCacheModeConfig {
        // Enable by default, only in local mode
        PreprocessorCacheModeConfig::default()
    }

    /// The digests of the files that preprocessor cache mode hashes, kept while the files do
    /// not change, and the clock that a compile takes its start time from. `None`: every file
    /// is hashed, and the start time comes from the wall clock.
    fn file_digests(&self) -> Option<&FileDigests> {
        None
    }

    /// The search lists of the `-E -v` runs of the compilers, kept while the server runs.
    /// `None`: the compiler is run for each compile that needs its built-in include folders.
    fn search_lists(&self) -> Option<&SearchListMemo> {
        None
    }

    /// Return the preprocessor cache entry for a given preprocessor key,
    /// if it exists.
    /// Only applicable when using preprocessor cache mode.
    async fn get_preprocessor_cache_entry(
        &self,
        _key: &str,
    ) -> Result<Option<Box<dyn crate::lru_disk_cache::ReadSeek>>> {
        Ok(None)
    }
    /// Insert a preprocessor cache entry at the given preprocessor key,
    /// overwriting the entry if it exists.
    /// Only applicable when using preprocessor cache mode.
    async fn put_preprocessor_cache_entry(
        &self,
        _key: &str,
        _preprocessor_cache_entry: PreprocessorCacheEntry,
    ) -> Result<()> {
        Ok(())
    }

    /// What preprocessor cache mode did for a compile, for a storage that counts it. The
    /// compile calls it before it answers, and it must not block.
    fn record_direct(&self, _outcome: DirectOutcome) {}

    /// The counts of what `record_direct` got since the storage was made, for a storage that
    /// counts them. Then the server shows these counts and does not count direct mode itself,
    /// so the storage and `--show-stats` count in one place (review WR-02). `None`: the server
    /// counts from the `DirectCacheType` of each compile.
    fn direct_stats(&self) -> Option<DirectStats> {
        None
    }

    /// Remove the preprocessor cache entry of `key`: verify mode found that it gives a wrong
    /// result. It must not block, and a new entry of the same key that the compile puts later
    /// must win over the removal. The default does nothing; a put of the same key replaces
    /// the whole entry anyway.
    fn remove_preprocessor_cache_entry(&self, _key: &str) {}

    /// Do not store the entry of `key` that this compile put for the result `result_key`: an
    /// input of the compile changed while it ran, so its result is not stored (review CR-01).
    /// Only that entry goes; an entry of the key that is stored already stays, because it can
    /// be right. It must not block. The default does nothing: a storage that writes an entry at
    /// once keeps a mapping that is right, and its result is never stored.
    fn withdraw_preprocessor_cache_entry(&self, _key: &str, _result_key: &str) {}
}

pub trait Storage: CacheStorage + PreprocessorCacheStorage {}

impl<T: CacheStorage + PreprocessorCacheStorage> Storage for T {}

/// Wrapper for opendal::Operator that adds basedirs support
#[cfg(any_cache_remote)]
pub struct RemoteStorage {
    operator: opendal::Operator,
    basedirs: Vec<Vec<u8>>,
    rw_mode: CacheMode,
    skip_cache_check: bool,
}

#[cfg(any_cache_remote)]
impl RemoteStorage {
    pub fn new(operator: opendal::Operator, basedirs: Vec<Vec<u8>>, rw_mode: CacheMode) -> Self {
        Self {
            operator,
            basedirs,
            rw_mode,
            skip_cache_check: false,
        }
    }

    pub fn with_skip_cache_check(mut self, skip_cache_check: bool) -> Self {
        self.skip_cache_check = skip_cache_check;
        self
    }
}

#[cfg(any_cache_remote)]
pub(in crate::cache) fn decode_remote_cache_read(
    result: opendal::Result<opendal::Buffer>,
) -> Result<(Cache, Option<Bytes>)> {
    match result {
        Ok(res) => {
            let data = res.to_bytes();
            let hit = CacheRead::from(std::io::Cursor::new(data.clone()))?;
            Ok((Cache::Hit(hit), Some(data)))
        }
        Err(e) if e.kind() == opendal::ErrorKind::NotFound => Ok((Cache::Miss, None)),
        Err(e) => Err(e).context("failed to read remote cache entry"),
    }
}

/// Implement storage for operator.
#[cfg(any_cache_remote)]
#[async_trait]
impl CacheStorage for RemoteStorage {
    async fn get(&self, key: &str) -> Result<Cache> {
        Ok(self.get_with_raw(key).await?.0)
    }

    async fn get_with_raw(&self, key: &str) -> Result<(Cache, Option<Bytes>)> {
        decode_remote_cache_read(self.operator.read(&normalize_key(key)).await)
    }

    async fn put(&self, key: &str, entry: CacheWrite) -> Result<Duration> {
        trace!("RemoteStorage::put({})", key);
        // Delegate to put_raw after serializing the entry
        let data = entry.finish()?;
        self.put_raw(key, data.into()).await
    }

    async fn check(&self) -> Result<CacheMode> {
        use opendal::ErrorKind;

        if self.skip_cache_check {
            debug!(
                "storage check skipped; using configured cache mode: {:?}",
                self.rw_mode
            );
            return Ok(self.rw_mode);
        }

        let path = ".sccache_check";

        // Read is required, return error directly if we can't read .
        match self.operator.read(path).await {
            Ok(_) => (),
            // Read not exist file with not found is ok.
            Err(err) if err.kind() == ErrorKind::NotFound => (),
            // Tricky Part.
            //
            // We tolerate rate limited here to make sccache keep running.
            // For the worse case, we will miss all the cache.
            //
            // In some super rare cases, user could configure storage in wrong
            // and hitting other services rate limit. There are few things we
            // can do, so we will print our the error here to make users know
            // about it.
            Err(err) if err.kind() == ErrorKind::RateLimited => {
                eprintln!("cache storage read check: {err:?}, but we decide to keep running");
            }
            Err(err) => bail!("cache storage failed to read: {:?}", err),
        }

        // No need to check write if we are in manually-set read-only mode
        if self.rw_mode == CacheMode::ReadOnly {
            let mode = CacheMode::ReadOnly;
            debug!("storage check result: {mode:?} (manually set)");
            return Ok(mode);
        }

        let can_write = match self.operator.write(path, "Hello, World!").await {
            Ok(_) => true,
            Err(err) if err.kind() == ErrorKind::AlreadyExists => true,
            // Tolerate all other write errors because we can do read at least.
            Err(err) => {
                eprintln!("storage write check failed: {err:?}");
                false
            }
        };

        let mode = if can_write {
            CacheMode::ReadWrite
        } else {
            CacheMode::ReadOnly
        };

        debug!("storage check result: {mode:?}");

        Ok(mode)
    }

    fn location(&self) -> String {
        let meta = self.operator.info();
        format!(
            "{}, name: {}, prefix: {}",
            meta.scheme(),
            meta.name(),
            meta.root()
        )
    }

    fn cache_type_name(&self) -> &'static str {
        // Use opendal's scheme as the cache type name
        // This returns "s3", "redis", "azure", "gcs", etc.
        self.operator.info().scheme()
    }

    async fn current_size(&self) -> Result<Option<u64>> {
        Ok(None)
    }

    async fn max_size(&self) -> Result<Option<u64>> {
        Ok(None)
    }

    fn basedirs(&self) -> &[Vec<u8>] {
        &self.basedirs
    }

    /// Get raw bytes from remote storage for multi-level backfill.
    ///
    /// Unlike `get()` which parses bytes into `CacheRead` (a `ZipArchive<Box<dyn ReadSeek>>`),
    /// this returns the raw bytes without parsing. `CacheRead` is a one-way transformation —
    /// there is no way to extract the original bytes back from the parsed ZIP archive.
    /// For backfill we need the raw bytes to write directly to another cache level.
    async fn get_raw(&self, key: &str) -> Result<Option<Bytes>> {
        trace!("opendal::Operator::get_raw({})", key);
        match self.operator.read(&normalize_key(key)).await {
            Ok(res) => {
                let data = res.to_bytes();
                trace!(
                    "opendal::Operator::get_raw({}): Found {} bytes",
                    key,
                    data.len()
                );
                Ok(Some(data))
            }
            Err(e) if e.kind() == opendal::ErrorKind::NotFound => {
                trace!("opendal::Operator::get_raw({}): NotFound", key);
                Ok(None)
            }
            Err(e) => {
                warn!("opendal::Operator::get_raw({}): Error: {:?}", key, e);
                // Return error instead of silently returning None
                Err(anyhow!("Failed to read raw bytes: {:?}", e))
            }
        }
    }

    /// Write raw bytes to remote storage for multi-level backfill.
    ///
    /// Unlike `put()` which takes a `CacheWrite` and serializes it, this writes
    /// pre-serialized bytes directly. Paired with `get_raw()` for efficient
    /// level-to-level data transfer without a deserialize/reserialize round-trip.
    async fn put_raw(&self, key: &str, data: Bytes) -> Result<Duration> {
        trace!("opendal::Operator::put_raw({}, {} bytes)", key, data.len());
        let start = std::time::Instant::now();

        if self.rw_mode == CacheMode::ReadOnly {
            bail!("storage is read-only");
        }

        self.operator.write(&normalize_key(key), data).await?;

        Ok(start.elapsed())
    }
}

#[cfg(any_cache_remote)]
#[async_trait]
impl PreprocessorCacheStorage for RemoteStorage {}

#[cfg(test)]
mod test {
    use super::*;

    #[cfg(any_cache_remote)]
    mod remote_storage {
        use super::*;
        use opendal::{Error, ErrorKind};

        #[test]
        fn get_returns_miss_for_not_found() {
            let (cache, raw) =
                decode_remote_cache_read(Err(Error::new(ErrorKind::NotFound, "entry not found")))
                    .unwrap();

            assert!(matches!(cache, Cache::Miss));
            assert!(raw.is_none());
        }

        #[test]
        fn get_propagates_unexpected_backend_errors() {
            let error = decode_remote_cache_read(Err(Error::new(
                ErrorKind::Unexpected,
                "injected read failure",
            )))
            .unwrap_err();

            assert_eq!(
                error.downcast_ref::<Error>().map(Error::kind),
                Some(ErrorKind::Unexpected)
            );
        }
    }
}
