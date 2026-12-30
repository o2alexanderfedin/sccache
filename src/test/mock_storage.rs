// Copyright 2017 Mozilla Foundation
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

use crate::cache::{Cache, CacheStorage, CacheWrite, DirectOutcome, PreprocessorCacheStorage};
use crate::compiler::{FileDigests, PreprocessorCacheEntry, SearchListMemo};
use crate::config::PreprocessorCacheModeConfig;
use crate::errors::*;
use crate::lru_disk_cache::ReadSeek;
use async_trait::async_trait;
use bytes::Bytes;
use futures::channel::mpsc;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tokio::time::sleep;

/// A mock `Storage` implementation.
pub struct MockStorage {
    rx: Arc<Mutex<mpsc::UnboundedReceiver<Result<Cache>>>>,
    tx: mpsc::UnboundedSender<Result<Cache>>,
    raw_rx: Mutex<mpsc::UnboundedReceiver<Result<Option<Bytes>>>>,
    raw_tx: mpsc::UnboundedSender<Result<Option<Bytes>>>,
    delay: Option<Duration>,
    preprocessor_cache_mode: bool,
    basedirs: Vec<Vec<u8>>,
    /// The queued answers of `get_preprocessor_cache_entry`. With none queued, it is a miss.
    direct_gets: std::sync::Mutex<std::collections::VecDeque<Result<Option<Vec<u8>>>>>,
    /// The keys of the direct-mode entries that `put_preprocessor_cache_entry` got.
    direct_puts: std::sync::Mutex<Vec<String>>,
    /// The calls of `get_preprocessor_cache_entry`.
    direct_gets_made: std::sync::atomic::AtomicUsize,
    /// What `record_direct` got, in order.
    direct_outcomes: std::sync::Mutex<Vec<DirectOutcome>>,
    /// What `file_digests` gives; none unless a test sets one.
    file_digests: Option<Arc<FileDigests>>,
    /// What `search_lists` gives; none unless a test sets one.
    search_lists: Option<Arc<SearchListMemo>>,
    /// Verify mode, in the config that `preprocessor_cache_mode_config` gives.
    verify: bool,
    /// The direct-mode puts (with the bytes of each entry) and removes, in order.
    direct_writes: std::sync::Mutex<Vec<DirectWrite>>,
    /// What `peer_stats` gives; none unless a test sets the counts.
    peers: Option<Arc<std::sync::Mutex<crate::cache::PeerStats>>>,
}

/// A put or a remove of a direct-mode entry that a [`MockStorage`] got.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DirectWrite {
    /// The key and the serialized entry.
    Put(String, Vec<u8>),
    Remove(String),
}

impl MockStorage {
    /// Create a new `MockStorage`. if `delay` is `Some`, wait for that amount of time before returning from operations.
    pub(crate) fn new(delay: Option<Duration>, preprocessor_cache_mode: bool) -> MockStorage {
        let (tx, rx) = mpsc::unbounded();
        let (raw_tx, raw_rx) = mpsc::unbounded();
        Self {
            tx,
            rx: Arc::new(Mutex::new(rx)),
            delay,
            raw_tx,
            raw_rx: Mutex::new(raw_rx),
            preprocessor_cache_mode,
            basedirs: vec![],
            direct_gets: Default::default(),
            direct_puts: Default::default(),
            direct_gets_made: Default::default(),
            direct_outcomes: Default::default(),
            file_digests: None,
            search_lists: None,
            verify: false,
            direct_writes: Default::default(),
            peers: None,
        }
    }

    /// Count peers: `peer_stats` gives the counts that `peers` has at that time.
    pub(crate) fn with_peers(
        mut self,
        peers: Arc<std::sync::Mutex<crate::cache::PeerStats>>,
    ) -> Self {
        self.peers = Some(peers);
        self
    }

    /// Turn on verify mode in the config of preprocessor cache mode.
    pub(crate) fn with_verify(mut self) -> Self {
        self.verify = true;
        self
    }

    /// The direct-mode puts and removes, in order.
    pub(crate) fn direct_writes(&self) -> Vec<DirectWrite> {
        self.direct_writes.lock().unwrap().clone()
    }

    /// Give `file_digests` to the compiles that use this storage.
    pub(crate) fn with_file_digests(mut self, file_digests: Arc<FileDigests>) -> Self {
        self.file_digests = Some(file_digests);
        self
    }

    /// Give `search_lists` to the compiles that use this storage.
    pub(crate) fn with_search_lists(mut self, search_lists: Arc<SearchListMemo>) -> Self {
        self.search_lists = Some(search_lists);
        self
    }

    pub(crate) fn with_basedirs(mut self, basedirs: Vec<Vec<u8>>) -> Self {
        self.basedirs = basedirs;
        self
    }

    /// Queue up `res` to be returned as the next result from `Storage::get`.
    pub(crate) fn next_get(&self, res: Result<Cache>) {
        self.tx.unbounded_send(res).unwrap();
    }

    /// Queue up `res` to be returned as the next result from `Storage::get_raw`.
    pub(crate) fn next_get_raw(&self, res: Result<Option<Bytes>>) {
        self.raw_tx.unbounded_send(res).unwrap();
    }

    /// Queue up `res` to be returned as the next result from
    /// `Storage::get_preprocessor_cache_entry`. With nothing queued, that get is a miss.
    pub(crate) fn next_direct_get(&self, res: Result<Option<Vec<u8>>>) {
        self.direct_gets.lock().unwrap().push_back(res);
    }

    /// The keys of the direct-mode entries that `Storage::put_preprocessor_cache_entry` got, in
    /// order.
    pub(crate) fn direct_puts(&self) -> Vec<String> {
        self.direct_puts.lock().unwrap().clone()
    }

    /// How many times `Storage::get_preprocessor_cache_entry` was called.
    pub(crate) fn direct_gets_made(&self) -> usize {
        self.direct_gets_made
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// What `Storage::record_direct` got, in order.
    pub(crate) fn direct_outcomes(&self) -> Vec<DirectOutcome> {
        self.direct_outcomes.lock().unwrap().clone()
    }
}

#[async_trait]
impl CacheStorage for MockStorage {
    async fn get(&self, _key: &str) -> Result<Cache> {
        if let Some(delay) = self.delay {
            sleep(delay).await;
        }
        self.rx
            .lock()
            .await
            .try_recv()
            .expect("MockStorage get called but no get results available")
    }
    async fn get_raw(&self, _key: &str) -> Result<Option<Bytes>> {
        self.raw_rx
            .lock()
            .await
            .try_recv()
            .expect("MockStorage get_raw called but no get_raw results available")
    }
    async fn put(&self, _key: &str, _entry: CacheWrite) -> Result<Duration> {
        Ok(if let Some(delay) = self.delay {
            sleep(delay).await;
            delay
        } else {
            Duration::from_secs(0)
        })
    }
    fn location(&self) -> String {
        "Mock Storage".to_string()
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
    fn peer_stats(&self) -> Option<crate::cache::PeerStats> {
        self.peers.as_ref().map(|peers| *peers.lock().unwrap())
    }
}

#[async_trait]
impl PreprocessorCacheStorage for MockStorage {
    fn preprocessor_cache_mode_config(&self) -> PreprocessorCacheModeConfig {
        PreprocessorCacheModeConfig {
            use_preprocessor_cache_mode: self.preprocessor_cache_mode,
            verify: self.verify,
            ..Default::default()
        }
    }

    fn file_digests(&self) -> Option<&FileDigests> {
        self.file_digests.as_deref()
    }

    fn search_lists(&self) -> Option<&SearchListMemo> {
        self.search_lists.as_deref()
    }

    async fn get_preprocessor_cache_entry(&self, _key: &str) -> Result<Option<Box<dyn ReadSeek>>> {
        self.direct_gets_made
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let next = self.direct_gets.lock().unwrap().pop_front();
        match next {
            None => Ok(None),
            Some(res) => Ok(res?.map(|bytes| Box::new(std::io::Cursor::new(bytes)) as _)),
        }
    }

    async fn put_preprocessor_cache_entry(
        &self,
        key: &str,
        preprocessor_cache_entry: PreprocessorCacheEntry,
    ) -> Result<()> {
        self.direct_puts.lock().unwrap().push(key.to_owned());
        let mut bytes = Vec::new();
        preprocessor_cache_entry.serialize_to(&mut bytes)?;
        let put = DirectWrite::Put(key.to_owned(), bytes);
        self.direct_writes.lock().unwrap().push(put);
        Ok(())
    }

    fn record_direct(&self, outcome: DirectOutcome) {
        self.direct_outcomes.lock().unwrap().push(outcome);
    }

    fn remove_preprocessor_cache_entry(&self, key: &str) {
        let remove = DirectWrite::Remove(key.to_owned());
        self.direct_writes.lock().unwrap().push(remove);
    }
}
