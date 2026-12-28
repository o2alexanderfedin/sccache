#[cfg(not(target_os = "macos"))]
use std::{net::TcpListener, process::Command};

#[cfg(not(target_os = "macos"))]
use serial_test::serial;

#[test]
#[serial]
// test fails intermittently on macos:
// https://github.com/mozilla/sccache/issues/234
#[cfg(not(target_os = "macos"))]
fn test_server_port_in_use() {
    // Bind an arbitrary free port.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let sccache = env!("CARGO_BIN_EXE_sccache");
    let output = Command::new(sccache)
        .arg("--start-server")
        .env(
            "SCCACHE_SERVER_PORT",
            listener.local_addr().unwrap().port().to_string(),
        )
        .env_remove("SCCACHE_SERVER_UDS")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let s = String::from_utf8_lossy(&output.stderr);
    const MSG: &str = "Server startup failed:";
    assert!(
        s.contains(MSG),
        "Output did not contain '{}':\n========\n{}\n========",
        MSG,
        s
    );
}

/// An sccache with its own socket, cache folder, config, HOME and TMPDIR, so that it never
/// reaches another server. The client waits `start_ms` for the start of the server. Drop stops
/// the server.
#[cfg(unix)]
struct OwnServer {
    dir: tempfile::TempDir,
}

#[cfg(unix)]
impl OwnServer {
    fn new(start_ms: u64) -> OwnServer {
        let dir = tempfile::tempdir().unwrap();
        let config = format!("server_startup_timeout_ms = {start_ms}\n");
        std::fs::write(dir.path().join("config"), config).unwrap();
        std::fs::create_dir(dir.path().join("tmp")).unwrap();
        OwnServer { dir }
    }

    fn socket(&self) -> std::path::PathBuf {
        self.dir.path().join("s.sock")
    }

    fn run(&self, args: &[&str]) -> std::process::Output {
        let dir = self.dir.path();
        std::process::Command::new(env!("CARGO_BIN_EXE_sccache"))
            .args(args)
            .current_dir(dir)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", dir)
            .env("TMPDIR", dir.join("tmp"))
            .env("SCCACHE_CONF", dir.join("config"))
            .env("SCCACHE_DIR", dir.join("cache"))
            .env("SCCACHE_SERVER_UDS", self.socket())
            .env("SCCACHE_ERROR_LOG", dir.join("server.log"))
            .env("SCCACHE_LOG", "warn")
            .output()
            .unwrap()
    }

    /// What the server wrote to its log.
    fn log(&self) -> String {
        std::fs::read_to_string(self.dir.path().join("server.log")).unwrap_or_default()
    }

    /// Stop the server as soon as it answers. A busy machine can make its start long, so the
    /// test waits for the answer and not for a time. It fails at once when the server ends
    /// with an error.
    fn stop_when_up(&self) {
        let start = std::time::Instant::now();
        loop {
            let log = self.log();
            assert!(!log.contains("sccache: error"), "the server ended:\n{log}");
            if self.run(&["--stop-server"]).status.success() {
                return;
            }
            // Only against a test that never ends.
            assert!(
                start.elapsed() < std::time::Duration::from_secs(600),
                "{log}"
            );
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
}

#[cfg(unix)]
impl Drop for OwnServer {
    fn drop(&mut self) {
        let _ = self.run(&["--stop-server"]);
    }
}

/// A client stops waiting for the start notice of its server after `server_startup_timeout_ms`,
/// and on a busy machine the start can take longer. The server must then go on and serve: the
/// next request finds it. Before, it ended when it could not send the notice, and left its
/// socket file. The test waits for what the server logs about its notice, not for a time.
#[cfg(unix)]
#[test]
fn test_server_serves_after_its_client_stopped_waiting() {
    let server = OwnServer::new(1);
    // It can pass: the client connects to its server when that listens soon after the time.
    let _ = server.run(&["--start-server"]);
    let start = std::time::Instant::now();
    while !server
        .log()
        .contains("start notice did not reach the client")
    {
        assert!(
            !server.log().contains("sccache: error"),
            "the server ended:\n{}",
            server.log()
        );
        // Only against a test that never ends; the server logs one of the two lines.
        assert!(start.elapsed() < std::time::Duration::from_secs(600));
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    server.stop_when_up();
}

/// A socket file that no process listens on (a server that was killed left it) does not stop
/// the next start.
#[cfg(unix)]
#[test]
fn test_a_stale_socket_does_not_stop_a_start() {
    let server = OwnServer::new(10_000);
    drop(std::os::unix::net::UnixListener::bind(server.socket()).unwrap());
    assert!(server.socket().exists());
    let started = server.run(&["--start-server"]);
    let text = String::from_utf8_lossy(&started.stderr);
    // A busy machine can make the start longer than the client waits; the server goes on.
    let late = text.contains("Timed out waiting for server startup");
    assert!(started.status.success() || late, "{text}");
    server.stop_when_up();
}
