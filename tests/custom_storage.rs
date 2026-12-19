//! A program that starts sccache with its own storage.

use sccache::cache::CacheMode;
use sccache::cache::disk::DiskCache;
use sccache::config::PreprocessorCacheModeConfig;
use std::env;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[path = "helpers/server_addr.rs"]
mod server_addr;

const STORAGE_DIR: &str = "TEST_CUSTOM_STORAGE_DIR";

// The only test here: the server is this same program, without arguments
// because sccache reads them.
#[test]
fn server_uses_the_given_storage() {
    if let Some(dir) = env::var_os(STORAGE_DIR) {
        sccache::main_with_storage(Box::new(move |_, pool| {
            Ok(Arc::new(DiskCache::new(
                dir,
                u64::MAX,
                pool,
                PreprocessorCacheModeConfig::default(),
                CacheMode::ReadWrite,
                vec![],
            )))
        }));
        unreachable!("main_with_storage exits");
    }

    let tempdir = tempfile::tempdir().unwrap();
    let custom = tempdir.path().join("custom");
    let mut server = Command::new(env::current_exe().unwrap());
    let mut server = server_addr::with_server_env(&mut server)
        .env(STORAGE_DIR, &custom)
        .env("SCCACHE_DIR", tempdir.path().join("configured"))
        .env("SCCACHE_START_SERVER", "1")
        .env("SCCACHE_NO_DAEMON", "1")
        .stdout(Stdio::null())
        .spawn()
        .unwrap();

    let start = Instant::now();
    let location = loop {
        let mut stats = Command::new(env!("CARGO_BIN_EXE_sccache"));
        let stats = server_addr::with_server_env(&mut stats)
            .args(["--show-stats", "--stats-format=json"])
            .env("SCCACHE_DIR", tempdir.path().join("configured"))
            .output()
            .unwrap();
        let stats: serde_json::Value = serde_json::from_slice(&stats.stdout).unwrap();
        let location = stats["cache_location"].as_str().unwrap().to_string();
        // Without a server, sccache shows the configured storage.
        if location.contains("custom") || start.elapsed() > Duration::from_secs(20) {
            break location;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    server.kill().unwrap();
    server.wait().unwrap();
    assert!(location.contains("custom"), "{location}");
}
