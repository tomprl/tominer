//! Safe external lifecycle hook execution (`--startup-script`, `--reboot-script`).
//!
//! Scripts are executed directly via `std::process::Command::new(path)` with **zero**
//! `sh -c` shell interpolation.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use thiserror::Error;

/// Maximum bytes retained in memory per hook output stream (`stdout` / `stderr`).
/// Output beyond this limit is still drained to EOF so child pipes cannot fill and deadlock.
const MAX_HOOK_OUTPUT_BYTES: usize = 256 * 1024;

/// Maximum grace period spent draining stdout/stderr after the direct hook process exits.
/// Prevents a backgrounded grandchild inheriting stdio from hanging the supervisor forever.
const PIPE_DRAIN_GRACE: Duration = Duration::from_millis(250);

/// External hook classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookKind {
    Startup,
    Reboot,
}

impl HookKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Startup => "startup",
            Self::Reboot => "reboot",
        }
    }
}

/// Captured output from executing a lifecycle hook script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookOutput {
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

/// Errors encountered while validating or running a lifecycle hook script.
#[derive(Debug, Error)]
pub enum HookError {
    #[error("hook script '{path}' does not exist")]
    Missing { path: PathBuf },

    #[error("hook script '{path}' is not a regular file")]
    NotAFile { path: PathBuf },

    #[error("hook script '{path}' is not executable")]
    NotExecutable { path: PathBuf },

    #[error("failed to spawn hook script '{path}': {source}")]
    Spawn {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("hook script '{path}' timed out after {timeout_secs}s")]
    Timeout { path: PathBuf, timeout_secs: u64 },

    #[error("I/O error while waiting for hook script '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// Validates that `path` exists, is a regular file, and is executable (on Unix).
pub fn validate_hook_path(path: &Path) -> Result<(), HookError> {
    if !path.exists() {
        return Err(HookError::Missing {
            path: path.to_path_buf(),
        });
    }
    let meta = std::fs::metadata(path).map_err(|source| HookError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if !meta.is_file() {
        return Err(HookError::NotAFile {
            path: path.to_path_buf(),
        });
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err(HookError::NotExecutable {
                path: path.to_path_buf(),
            });
        }
    }

    Ok(())
}

struct PipeDrainer {
    captured: Arc<Mutex<Vec<u8>>>,
    cancel: Arc<AtomicBool>,
    done_rx: mpsc::Receiver<()>,
}

impl PipeDrainer {
    fn finish(self, deadline: Instant) -> Vec<u8> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if !remaining.is_zero() {
            let _ = self.done_rx.recv_timeout(remaining);
        }
        self.cancel.store(true, Ordering::Release);
        self.captured
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn cancel(self) {
        self.cancel.store(true, Ordering::Release);
    }
}

#[cfg(unix)]
fn spawn_bounded_pipe_drainer<R: Read + std::os::unix::io::AsRawFd + Send + 'static>(
    mut pipe: R,
    max_capture: usize,
) -> PipeDrainer {
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    const POLLIN: i16 = 0x0001;
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
    }

    let captured = Arc::new(Mutex::new(Vec::new()));
    let cancel = Arc::new(AtomicBool::new(false));
    let (done_tx, done_rx) = mpsc::channel();

    let cap_clone = Arc::clone(&captured);
    let cancel_clone = Arc::clone(&cancel);
    thread::spawn(move || {
        let raw_fd = pipe.as_raw_fd();
        let mut chunk = [0u8; 8192];
        loop {
            if cancel_clone.load(Ordering::Acquire) {
                break;
            }
            let mut pfd = PollFd {
                fd: raw_fd,
                events: POLLIN,
                revents: 0,
            };
            // Safety: `pfd` points to a valid initialized `PollFd` for `raw_fd` owned by `pipe`.
            let rc = unsafe { poll(&mut pfd, 1, 100) };
            if rc == 0 {
                continue;
            }
            if rc < 0 {
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
            match pipe.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    let mut buf = cap_clone
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if buf.len() < max_capture {
                        let keep = (max_capture - buf.len()).min(n);
                        buf.extend_from_slice(&chunk[..keep]);
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        let _ = done_tx.send(());
    });

    PipeDrainer {
        captured,
        cancel,
        done_rx,
    }
}

#[cfg(not(unix))]
fn spawn_bounded_pipe_drainer<R: Read + Send + 'static>(
    mut pipe: R,
    max_capture: usize,
) -> PipeDrainer {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let cancel = Arc::new(AtomicBool::new(false));
    let (done_tx, done_rx) = mpsc::channel();

    let cap_clone = Arc::clone(&captured);
    let cancel_clone = Arc::clone(&cancel);
    thread::spawn(move || {
        let mut chunk = [0u8; 8192];
        loop {
            if cancel_clone.load(Ordering::Acquire) {
                break;
            }
            match pipe.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    let mut buf = cap_clone
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if buf.len() < max_capture {
                        let keep = (max_capture - buf.len()).min(n);
                        buf.extend_from_slice(&chunk[..keep]);
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        let _ = done_tx.send(());
    });

    PipeDrainer {
        captured,
        cancel,
        done_rx,
    }
}

#[cfg(unix)]
fn kill_process_group(pid: u32) {
    if pid == 0 || pid > i32::MAX as u32 {
        return;
    }
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGKILL: i32 = 9;
    // Safety: `-pid` targets the dedicated process group created via `CommandExt::process_group(0)`
    // while the unreaped child PID is still reserved by the kernel.
    unsafe {
        let _ = kill(-(pid as i32), SIGKILL);
    }
}

#[cfg(windows)]
struct WinJobObject(isize);

#[cfg(windows)]
impl WinJobObject {
    fn create_kill_on_close() -> Option<Self> {
        #[repr(C)]
        struct JobObjectBasicLimitInformation {
            per_process_user_time_limit: i64,
            per_job_user_time_limit: i64,
            limit_flags: u32,
            minimum_working_set_size: usize,
            maximum_working_set_size: usize,
            active_process_limit: u32,
            affinity: usize,
            priority_class: u32,
            scheduling_class: u32,
        }
        #[repr(C)]
        struct IoCounters {
            read_operation_count: u64,
            write_operation_count: u64,
            other_operation_count: u64,
            read_transfer_count: u64,
            write_transfer_count: u64,
            other_transfer_count: u64,
        }
        #[repr(C)]
        struct JobObjectExtendedLimitInformation {
            basic_limit_information: JobObjectBasicLimitInformation,
            io_info: IoCounters,
            process_memory_limit: usize,
            job_memory_limit: usize,
            peak_process_memory_used: usize,
            peak_job_memory_used: usize,
        }
        const JOB_OBJECT_EXTENDED_LIMIT_INFO_CLASS: u32 = 9;
        const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

        #[link(name = "kernel32")]
        extern "system" {
            fn CreateJobObjectW(
                lp_job_attributes: *const std::ffi::c_void,
                lp_name: *const u16,
            ) -> isize;
            fn SetInformationJobObject(
                h_job: isize,
                job_object_information_class: u32,
                lp_job_object_information: *const std::ffi::c_void,
                cb_job_object_information_length: u32,
            ) -> i32;
        }

        // Safety: creating an anonymous job object and configuring `KILL_ON_JOB_CLOSE`.
        unsafe {
            let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if handle == 0 {
                return None;
            }
            let mut info: JobObjectExtendedLimitInformation = std::mem::zeroed();
            info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                handle,
                JOB_OBJECT_EXTENDED_LIMIT_INFO_CLASS,
                (&info as *const JobObjectExtendedLimitInformation).cast(),
                std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            );
            if ok == 0 {
                let job = Self(handle);
                drop(job);
                return None;
            }
            Some(Self(handle))
        }
    }

    fn assign_process(&self, process_handle: std::os::windows::io::RawHandle) -> bool {
        #[link(name = "kernel32")]
        extern "system" {
            fn AssignProcessToJobObject(h_job: isize, h_process: isize) -> i32;
        }
        // Safety: `self.0` is a live job handle and `process_handle` belongs to `child`.
        unsafe { AssignProcessToJobObject(self.0, process_handle as isize) != 0 }
    }

    fn terminate(&self) {
        #[link(name = "kernel32")]
        extern "system" {
            fn TerminateJobObject(h_job: isize, u_exit_code: u32) -> i32;
        }
        // Safety: `self.0` is a live job handle owned by `self`.
        unsafe {
            let _ = TerminateJobObject(self.0, 1);
        }
    }
}

#[cfg(windows)]
impl Drop for WinJobObject {
    fn drop(&mut self) {
        #[link(name = "kernel32")]
        extern "system" {
            fn CloseHandle(h_object: isize) -> i32;
        }
        if self.0 != 0 {
            // Safety: `self.0` is owned exclusively by this guard.
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
}

/// Executes `path` directly via [`Command::new`] (no shell invocation), injecting `envs`
/// and enforcing `timeout`.
pub fn run_hook_script(
    path: &Path,
    envs: &[(&str, &str)],
    timeout: Duration,
) -> Result<HookOutput, HookError> {
    validate_hook_path(path)?;

    let mut cmd = Command::new(path);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_remove("TOMINER_API_KEY")
        .env_remove("TOMINER_PASSWORD")
        .env_remove("TOMINER_PROXY")
        .env_remove("TOMINER_PROXY_USER")
        .env_remove("TOMINER_PROXY_PASS");
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("TOMINER_INTERNAL_") {
            cmd.env_remove(k);
        }
    }
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Place the hook in its own process group so timeout kills the entire tree via `killpg`.
        cmd.process_group(0);
    }

    let mut child = {
        const MAX_SPAWN_ATTEMPTS: usize = 5;
        let mut attempt = 0usize;
        loop {
            match cmd.spawn() {
                Ok(child) => break child,
                Err(source)
                    if source.kind() == std::io::ErrorKind::ExecutableFileBusy
                        && attempt + 1 < MAX_SPAWN_ATTEMPTS =>
                {
                    attempt += 1;
                    thread::sleep(Duration::from_millis(10));
                }
                Err(source) => {
                    return Err(HookError::Spawn {
                        path: path.to_path_buf(),
                        source,
                    });
                }
            }
        }
    };

    #[cfg(windows)]
    let job = {
        use std::os::windows::io::AsRawHandle;
        WinJobObject::create_kill_on_close().and_then(|j| {
            if j.assign_process(child.as_raw_handle()) {
                Some(j)
            } else {
                None
            }
        })
    };

    // Drain stdout and stderr concurrently in bounded reader threads while polling exit/timeout
    // so hooks emitting > 64 KiB cannot fill the OS pipe buffer and deadlock.
    let stdout_drainer = child
        .stdout
        .take()
        .map(|p| spawn_bounded_pipe_drainer(p, MAX_HOOK_OUTPUT_BYTES));
    let stderr_drainer = child
        .stderr
        .take()
        .map(|p| spawn_bounded_pipe_drainer(p, MAX_HOOK_OUTPUT_BYTES));

    let kill_tree = |child: &mut std::process::Child| {
        #[cfg(unix)]
        kill_process_group(child.id());
        #[cfg(windows)]
        if let Some(ref j) = job {
            j.terminate();
        }
        let _ = child.kill();
        let _ = child.wait();
    };

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_tree(&mut child);
                    if let Some(d) = stdout_drainer {
                        d.cancel();
                    }
                    if let Some(d) = stderr_drainer {
                        d.cancel();
                    }
                    return Err(HookError::Timeout {
                        path: path.to_path_buf(),
                        timeout_secs: timeout.as_secs(),
                    });
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(source) => {
                kill_tree(&mut child);
                if let Some(d) = stdout_drainer {
                    d.cancel();
                }
                if let Some(d) = stderr_drainer {
                    d.cancel();
                }
                return Err(HookError::Io {
                    path: path.to_path_buf(),
                    source,
                });
            }
        }
    };

    let drain_deadline = Instant::now() + PIPE_DRAIN_GRACE;
    let stdout_bytes = stdout_drainer
        .map(|d| d.finish(drain_deadline))
        .unwrap_or_default();
    let stderr_bytes = stderr_drainer
        .map(|d| d.finish(drain_deadline))
        .unwrap_or_default();

    Ok(HookOutput {
        exit_code: status.code(),
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_hook_rejects_missing_file() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("does-not-exist.sh");
        assert!(matches!(
            validate_hook_path(&missing),
            Err(HookError::Missing { .. })
        ));
    }

    #[cfg(unix)]
    static HOOK_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[cfg(unix)]
    #[test]
    fn validate_and_run_executable_hook_script() {
        use std::os::unix::fs::PermissionsExt;
        let _guard = HOOK_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("hook.sh");
        std::fs::write(&script, "#!/bin/sh\necho \"hook=$TOMINER_HOOK\"\n").unwrap();

        // Non-executable file is rejected.
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(matches!(
            validate_hook_path(&script),
            Err(HookError::NotExecutable { .. })
        ));

        // Executable file runs cleanly with injected env.
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let out = run_hook_script(
            &script,
            &[("TOMINER_HOOK", HookKind::Startup.as_str())],
            Duration::from_secs(5),
        )
        .unwrap();
        assert_eq!(out.exit_code, Some(0));
        assert_eq!(out.stdout.trim(), "hook=startup");
    }

    #[cfg(unix)]
    #[test]
    fn hook_script_scrubs_secret_and_internal_env_vars() {
        use std::os::unix::fs::PermissionsExt;
        let _guard = HOOK_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("envcheck.sh");
        std::fs::write(
            &script,
            "#!/bin/sh\nprintf 'key=%s;pw=%s;px=%s;pu=%s;pp=%s;int=%s' \"$TOMINER_API_KEY\" \"$TOMINER_PASSWORD\" \"$TOMINER_PROXY\" \"$TOMINER_PROXY_USER\" \"$TOMINER_PROXY_PASS\" \"$TOMINER_INTERNAL_IPC_TOKEN\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        // Set env vars temporarily in this test process and verify child sees none of them.
        std::env::set_var("TOMINER_API_KEY", "secret-api-key");
        std::env::set_var("TOMINER_PASSWORD", "secret-pool-pw");
        std::env::set_var("TOMINER_PROXY", "socks5://alice:secret@127.0.0.1:1080");
        std::env::set_var("TOMINER_PROXY_USER", "alice");
        std::env::set_var("TOMINER_PROXY_PASS", "secret-proxy-pw");
        std::env::set_var("TOMINER_INTERNAL_IPC_TOKEN", "secret-ipc-tok");

        let out = run_hook_script(&script, &[], Duration::from_secs(5)).unwrap();

        std::env::remove_var("TOMINER_API_KEY");
        std::env::remove_var("TOMINER_PASSWORD");
        std::env::remove_var("TOMINER_PROXY");
        std::env::remove_var("TOMINER_PROXY_USER");
        std::env::remove_var("TOMINER_PROXY_PASS");
        std::env::remove_var("TOMINER_INTERNAL_IPC_TOKEN");

        assert_eq!(out.exit_code, Some(0));
        assert_eq!(out.stdout, "key=;pw=;px=;pu=;pp=;int=");
    }

    #[cfg(unix)]
    #[test]
    fn hook_script_drains_large_stdout_and_stderr_without_deadlock() {
        use std::os::unix::fs::PermissionsExt;
        let _guard = HOOK_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("bigout.sh");
        // Emit 320 KiB to stdout (> 64 KiB pipe buffer and > 256 KiB capture cap)
        // and 128 KiB to stderr (> 64 KiB pipe buffer).
        std::fs::write(
            &script,
            "#!/bin/sh\ndd if=/dev/zero bs=1024 count=320 2>/dev/null | tr '\\0' 'A'\ndd if=/dev/zero bs=1024 count=128 2>/dev/null | tr '\\0' 'B' >&2\n",
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let started = Instant::now();
        let out = run_hook_script(&script, &[], Duration::from_secs(5)).unwrap();
        assert_eq!(out.exit_code, Some(0));
        assert_eq!(out.stdout.len(), MAX_HOOK_OUTPUT_BYTES);
        assert_eq!(out.stderr.len(), 128 * 1024);
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "large hook output must drain concurrently without hitting timeout"
        );
    }

    #[cfg(unix)]
    #[test]
    fn hook_script_returns_promptly_when_backgrounded_grandchild_inherits_stdio() {
        use std::os::unix::fs::PermissionsExt;
        let _guard = HOOK_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("grandchild.pid");
        let script = dir.path().join("bg.sh");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\necho \"parent-done\"\nsleep 15 &\necho $! > '{}'\nexit 0\n",
                pid_file.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let started = Instant::now();
        let out = run_hook_script(&script, &[], Duration::from_secs(5)).unwrap();
        let elapsed = started.elapsed();

        // Clean up the backgrounded sleep process created by this test.
        if let Ok(raw_pid) = std::fs::read_to_string(&pid_file) {
            if let Ok(pid) = raw_pid.trim().parse::<u32>() {
                extern "C" {
                    fn kill(pid: i32, sig: i32) -> i32;
                }
                // SAFETY: `pid` was written by the test script's own backgrounded `sleep 15`
                // child right before exit; sending SIGKILL cleans up only that test helper.
                unsafe {
                    let _ = kill(pid as i32, 9);
                }
            }
        }

        assert_eq!(out.exit_code, Some(0));
        assert_eq!(out.stdout.trim(), "parent-done");
        assert!(
            elapsed < Duration::from_secs(2),
            "hook with backgrounded grandchild inheriting stdio took too long: {elapsed:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn hook_script_timeout_kills_grandchild_process_group() {
        use std::os::unix::fs::PermissionsExt;
        let _guard = HOOK_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("grandchild.pid");
        let script = dir.path().join("hang.sh");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\nsleep 30 &\necho $! > '{}'\nwait\n",
                pid_file.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let started = Instant::now();
        let err = run_hook_script(&script, &[], Duration::from_millis(300)).unwrap_err();
        let elapsed = started.elapsed();

        assert!(matches!(err, HookError::Timeout { .. }));
        assert!(
            elapsed < Duration::from_secs(2),
            "hook timeout took too long: {elapsed:?}"
        );

        let raw_pid = std::fs::read_to_string(&pid_file).expect("grandchild pid file written");
        let grandchild_pid: i32 = raw_pid.trim().parse().expect("valid grandchild pid");
        // Wait briefly for the kernel to reap/terminate the killed grandchild.
        let mut alive = true;
        for _ in 0..20 {
            extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            // SAFETY: signal `0` performs a non-destructive liveness probe on `grandchild_pid`.
            let rc = unsafe { kill(grandchild_pid, 0) };
            if rc != 0 {
                alive = false;
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        assert!(
            !alive,
            "grandchild process {grandchild_pid} survived hook timeout"
        );
    }
}
