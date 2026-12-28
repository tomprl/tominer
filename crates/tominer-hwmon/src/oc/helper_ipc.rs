//! Length-prefixed JSON IPC protocol over Unix domain socket (Linux/Unix) or Named Pipe
//! (`\\.\pipe\tominer-oc-helper`, Windows) between `tominer` and `tominer-oc-helper`,
//! with Linux `SO_PEERCRED` peer credential extraction.

#[cfg(any(unix, windows))]
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::path::Path;
#[cfg(any(unix, windows))]
use std::path::PathBuf;
#[cfg(any(unix, windows))]
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tominer_core::types::PciBusId;

use crate::oc::rollback::GpuBaselineSnapshot;
#[cfg(any(unix, windows))]
use crate::oc::{DevicePin, GpuOcSpec, OcApplyResult, OcBackend, OcError};
#[cfg(not(any(unix, windows)))]
use crate::oc::{DevicePin, GpuOcSpec, OcApplyResult};

/// Protocol version spoken between `tominer` and `tominer-oc-helper`.
pub const HELPER_IPC_PROTOCOL_VERSION: u32 = 1;

/// Maximum serialized IPC message size (`1 MiB`).
pub const MAX_HELPER_FRAME_BYTES: usize = 1024 * 1024;

/// Default lease heartbeat interval (`15 s`) for dead-man baseline rollback.
pub const HELPER_LEASE_SECS: u64 = 15;

/// Default per-request read/write I/O timeout for [`OcHelperClient`] (`5 s`).
pub const DEFAULT_CLIENT_IO_TIMEOUT: Duration = Duration::from_secs(5);

/// Default Windows Named Pipe path for `tominer-oc-helper`.
pub const DEFAULT_WINDOWS_PIPE_NAME: &str = r"\\.\pipe\tominer-oc-helper";

/// Normalizes a configured helper endpoint path to a Windows Named Pipe path.
///
/// Paths already beginning with `\\.\pipe\` (case-insensitive) are preserved verbatim;
/// empty paths or Unix-style paths (such as `/run/tominer-oc-helper/oc.sock`) map to
/// [`DEFAULT_WINDOWS_PIPE_NAME`].
pub fn normalize_windows_pipe_name(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let trimmed = raw.trim();
    if trimmed.len() >= 9 && trimmed[..9].eq_ignore_ascii_case(r"\\.\pipe\") {
        trimmed.to_string()
    } else {
        DEFAULT_WINDOWS_PIPE_NAME.to_string()
    }
}

/// Client-to-helper IPC request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum OcHelperRequest {
    Handshake {
        protocol_version: u32,
        miner_pid: u32,
        devices: Vec<DevicePin>,
    },
    Heartbeat,
    ApplyOc {
        pci_bus_id: PciBusId,
        uuid: Option<String>,
        spec: GpuOcSpec,
    },
    SetFanDuty {
        pci_bus_id: PciBusId,
        duty_pct: u8,
    },
    QuerySnapshot {
        pci_bus_id: PciBusId,
    },
    RollbackDevice {
        pci_bus_id: PciBusId,
        /// Optional persisted baseline snapshot for cross-session `--gpu-reset-oc` recovery.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        baseline: Option<Box<GpuBaselineSnapshot>>,
    },
    RollbackAll,
    /// Instructs `tominer-oc-helper` to retain this session's applied OC settings upon a clean
    /// disconnect (used by `--no-reset-on-exit` and `tominer tune --apply`), while continuing to
    /// roll back on abrupt disconnects, malformed frames, or dead-man lease expiry.
    KeepOnDisconnect,
}

/// Helper-to-client IPC response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum OcHelperResponse {
    HandshakeAck {
        protocol_version: u32,
        server_pid: u32,
    },
    HeartbeatAck,
    OcApplied {
        result: OcApplyResult,
    },
    FanSet,
    Snapshot {
        baseline: Option<Box<GpuBaselineSnapshot>>,
        current: Option<GpuOcSpec>,
    },
    RolledBack,
    KeepOnDisconnectAck,
    Error {
        code: String,
        message: String,
    },
}

/// Authenticated Unix domain socket peer credentials extracted via `SO_PEERCRED`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerCredentials {
    pub pid: u32,
    pub uid: u32,
    pub gid: u32,
}

/// Extracts peer PID/UID/GID from a connected Unix stream socket via `SO_PEERCRED`.
#[cfg(target_os = "linux")]
pub fn extract_peer_credentials(
    stream: &std::os::unix::net::UnixStream,
) -> io::Result<PeerCredentials> {
    use std::os::fd::AsRawFd;

    let fd = stream.as_raw_fd();
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;

    let rc = unsafe {
        // SAFETY: `fd` is a valid connected Unix socket FD owned by `stream`; `cred` is properly
        // aligned writable `libc::ucred` storage and `len` is initialized to its exact byte size.
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(PeerCredentials {
        pid: u32::try_from(cred.pid).unwrap_or(0),
        uid: cred.uid,
        gid: cred.gid,
    })
}

/// Writes a 4-byte big-endian length-prefixed JSON frame to `writer`.
pub fn write_helper_frame<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> io::Result<()> {
    let payload = serde_json::to_vec(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    if payload.len() > MAX_HELPER_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame exceeds {MAX_HELPER_FRAME_BYTES} B limit"),
        ));
    }
    let len_be = (payload.len() as u32).to_be_bytes();
    writer.write_all(&len_be)?;
    writer.write_all(&payload)?;
    writer.flush()
}

/// Default maximum total wall-clock duration allowed to finish receiving a single IPC frame
/// once its first byte has arrived (`5 s`), preventing slow-read trickle DoS.
pub const DEFAULT_MAX_FRAME_READ_DURATION: Duration = Duration::from_secs(5);

/// Persistent per-connection incremental reader for 4-byte big-endian length-prefixed JSON
/// helper IPC frames.
///
/// Unlike a stateless `read_exact`, partially received frame header and payload bytes are
/// retained across `WouldBlock` / `TimedOut` poll boundaries so split frames never lose prefix
/// bytes or desynchronize the stream.
#[derive(Debug, Default)]
pub struct HelperFrameReader {
    header: [u8; 4],
    header_filled: usize,
    expected_len: Option<usize>,
    payload: Vec<u8>,
    frame_started_at: Option<Instant>,
}

impl HelperFrameReader {
    /// Creates an empty incremental frame reader.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if partial header or payload bytes of an in-flight frame are buffered.
    pub fn has_partial_frame(&self) -> bool {
        self.header_filled > 0 || self.expected_len.is_some() || !self.payload.is_empty()
    }

    /// Returns the monotonic timestamp when the first byte of the current partial frame arrived.
    pub fn frame_started_at(&self) -> Option<Instant> {
        self.frame_started_at
    }

    /// Discards any buffered partial frame state.
    pub fn reset(&mut self) {
        self.header_filled = 0;
        self.expected_len = None;
        self.payload.clear();
        self.frame_started_at = None;
    }

    /// Incrementally reads the next bounded length-prefixed JSON frame from `reader`.
    ///
    /// - Retries automatically on [`io::ErrorKind::Interrupted`].
    /// - Preserves all already-read bytes when `reader` returns [`io::ErrorKind::WouldBlock`] or
    ///   [`io::ErrorKind::TimedOut`] so subsequent calls resume seamlessly.
    /// - Reads strictly up to the current frame boundary without consuming bytes of the next frame.
    pub fn read_frame<R: Read, T: for<'de> Deserialize<'de>>(
        &mut self,
        reader: &mut R,
    ) -> io::Result<T> {
        while self.header_filled < 4 {
            match reader.read(&mut self.header[self.header_filled..]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "EOF while reading helper IPC frame header",
                    ));
                }
                Ok(n) => {
                    if self.frame_started_at.is_none() {
                        self.frame_started_at = Some(Instant::now());
                    }
                    self.header_filled += n;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }

        let target_len = match self.expected_len {
            Some(len) => len,
            None => {
                let len = u32::from_be_bytes(self.header) as usize;
                if len == 0 || len > MAX_HELPER_FRAME_BYTES {
                    self.reset();
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid helper IPC frame length {len}"),
                    ));
                }
                self.expected_len = Some(len);
                self.payload.clear();
                self.payload.reserve(len.min(8192));
                len
            }
        };

        let mut chunk = [0u8; 8192];
        while self.payload.len() < target_len {
            let want = (target_len - self.payload.len()).min(chunk.len());
            match reader.read(&mut chunk[..want]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "EOF while reading helper IPC frame payload",
                    ));
                }
                Ok(n) => self.payload.extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }

        let bytes = std::mem::take(&mut self.payload);
        self.header_filled = 0;
        self.expected_len = None;
        self.frame_started_at = None;

        serde_json::from_slice(&bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
    }

    /// Incrementally reads the next bounded frame while enforcing:
    /// - A total per-frame completion deadline (`max_frame_duration` from the first byte received),
    /// - A hard `session_deadline` (e.g., dead-man OC rollback lease expiry),
    /// - Per-read timeout slicing capped at `min(poll_slice, deadline - now)` via `set_read_timeout`,
    /// - Cooperative cancellation via `should_abort` between every read call (so slow 1-byte
    ///   trickles cannot defeat `SIGTERM` or extend `lease_duration`).
    ///
    /// On frame or session deadline expiry, returns [`io::ErrorKind::TimedOut`] with
    /// [`Self::frame_started_at`] retained so callers can distinguish slow-frame deadline expiry
    /// from an idle poll timeout.
    pub fn read_frame_with_deadline<R, T, FSet, FAbort>(
        &mut self,
        reader: &mut R,
        max_frame_duration: Duration,
        session_deadline: Instant,
        poll_slice: Duration,
        mut set_read_timeout: FSet,
        should_abort: FAbort,
    ) -> io::Result<T>
    where
        R: Read,
        T: for<'de> Deserialize<'de>,
        FSet: FnMut(&mut R, Duration) -> io::Result<()>,
        FAbort: Fn() -> bool,
    {
        let mut last_timeout: Option<Duration> = None;
        let check_and_arm = |started: Option<Instant>,
                             reader: &mut R,
                             last_timeout: &mut Option<Duration>,
                             set_timeout: &mut FSet|
         -> io::Result<()> {
            if should_abort() {
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "helper IPC read aborted by shutdown",
                ));
            }
            let now = Instant::now();
            if let Some(s) = started {
                if let Some(frame_deadline) = s.checked_add(max_frame_duration) {
                    if now >= frame_deadline {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "helper IPC frame read deadline exceeded",
                        ));
                    }
                }
            }
            if now >= session_deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "helper IPC session lease deadline exceeded",
                ));
            }
            let effective_deadline = started
                .and_then(|s| s.checked_add(max_frame_duration))
                .map_or(session_deadline, |fd| fd.min(session_deadline));
            let remaining = effective_deadline.saturating_duration_since(now);
            let slice = poll_slice.min(remaining).max(Duration::from_millis(1));
            if *last_timeout != Some(slice) {
                set_timeout(reader, slice)?;
                *last_timeout = Some(slice);
            }
            Ok(())
        };

        while self.header_filled < 4 {
            check_and_arm(
                self.frame_started_at,
                reader,
                &mut last_timeout,
                &mut set_read_timeout,
            )?;
            match reader.read(&mut self.header[self.header_filled..]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "EOF while reading helper IPC frame header",
                    ));
                }
                Ok(n) => {
                    if self.frame_started_at.is_none() {
                        self.frame_started_at = Some(Instant::now());
                    }
                    self.header_filled += n;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }

        let target_len = match self.expected_len {
            Some(len) => len,
            None => {
                let len = u32::from_be_bytes(self.header) as usize;
                if len == 0 || len > MAX_HELPER_FRAME_BYTES {
                    self.reset();
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid helper IPC frame length {len}"),
                    ));
                }
                self.expected_len = Some(len);
                self.payload.clear();
                self.payload.reserve(len.min(8192));
                len
            }
        };

        let mut chunk = [0u8; 8192];
        while self.payload.len() < target_len {
            check_and_arm(
                self.frame_started_at,
                reader,
                &mut last_timeout,
                &mut set_read_timeout,
            )?;
            let want = (target_len - self.payload.len()).min(chunk.len());
            match reader.read(&mut chunk[..want]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "EOF while reading helper IPC frame payload",
                    ));
                }
                Ok(n) => self.payload.extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }

        let bytes = std::mem::take(&mut self.payload);
        self.header_filled = 0;
        self.expected_len = None;
        self.frame_started_at = None;

        serde_json::from_slice(&bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
    }
}

/// Reads a bounded 4-byte big-endian length-prefixed JSON frame from `reader`.
///
/// For streams configured with poll read timeouts (`WouldBlock` / `TimedOut`), prefer a persistent
/// [`HelperFrameReader`] per connection so partial frames are never dropped across timeouts.
pub fn read_helper_frame<R: Read, T: for<'de> Deserialize<'de>>(reader: &mut R) -> io::Result<T> {
    let mut frame_reader = HelperFrameReader::new();
    frame_reader.read_frame(reader)
}

#[cfg(unix)]
type HelperStream = std::os::unix::net::UnixStream;

#[cfg(unix)]
fn set_stream_read_timeout(stream: &mut HelperStream, timeout: Duration) -> io::Result<()> {
    stream.set_read_timeout(Some(timeout))
}

#[cfg(unix)]
fn open_helper_stream(path: &Path, io_timeout: Duration) -> io::Result<(PathBuf, HelperStream)> {
    let resolved = path.to_path_buf();
    let stream = std::os::unix::net::UnixStream::connect(&resolved)?;
    stream.set_read_timeout(Some(io_timeout))?;
    stream.set_write_timeout(Some(io_timeout))?;
    Ok((resolved, stream))
}

#[cfg(windows)]
mod win_pipe {
    use std::ffi::c_void;
    use std::io::{self, Read, Write};
    use std::path::{Path, PathBuf};
    use std::ptr;
    use std::time::Duration;

    use super::normalize_windows_pipe_name;

    type Handle = *mut c_void;

    const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    /// `SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION`: a fake pipe server cannot act as us.
    const SQOS_IDENTIFICATION_ONLY: u32 = 0x0011_0000;
    const ERROR_BROKEN_PIPE: u32 = 109;
    const ERROR_PIPE_BUSY: u32 = 231;
    const ERROR_IO_PENDING: u32 = 997;
    const WAIT_OBJECT_0: u32 = 0;
    const WAIT_TIMEOUT: u32 = 258;

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: Handle,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *mut c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: Handle,
        ) -> Handle;
        fn WaitNamedPipeW(lp_named_pipe_name: *const u16, n_time_out: u32) -> i32;
        fn CreateEventW(
            lp_event_attributes: *mut c_void,
            b_manual_reset: i32,
            b_initial_state: i32,
            lp_name: *const u16,
        ) -> Handle;
        fn ResetEvent(h_event: Handle) -> i32;
        fn ReadFile(
            h_file: Handle,
            lp_buffer: *mut c_void,
            n_number_of_bytes_to_read: u32,
            lp_number_of_bytes_read: *mut u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;
        fn WriteFile(
            h_file: Handle,
            lp_buffer: *const c_void,
            n_number_of_bytes_to_write: u32,
            lp_number_of_bytes_written: *mut u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;
        fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: u32) -> u32;
        fn GetOverlappedResult(
            h_file: Handle,
            lp_overlapped: *mut Overlapped,
            lp_number_of_bytes_transferred: *mut u32,
            b_wait: i32,
        ) -> i32;
        fn CancelIoEx(h_file: Handle, lp_overlapped: *mut Overlapped) -> i32;
        fn FlushFileBuffers(h_file: Handle) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
        fn GetLastError() -> u32;
    }

    struct OwnedHandle(Handle);

    // SAFETY: Win32 kernel handles are process-global tokens transferable across threads when owned.
    unsafe impl Send for OwnedHandle {}

    impl OwnedHandle {
        fn raw(&self) -> Handle {
            self.0
        }
    }

    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                // SAFETY: Handle is exclusively owned and non-null/valid.
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    /// Overlapped Windows Named Pipe client stream with bounded read and write timeouts.
    pub(super) struct OverlappedClientPipe {
        pipe: OwnedHandle,
        io_event: OwnedHandle,
        read_timeout_ms: u32,
        write_timeout_ms: u32,
    }

    impl OverlappedClientPipe {
        pub(super) fn set_read_timeout(&mut self, timeout: Duration) {
            self.read_timeout_ms = timeout.as_millis().clamp(1, u32::MAX as u128) as u32;
        }
    }

    impl Read for OverlappedClientPipe {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let to_read = buf.len().min(u32::MAX as usize) as u32;
            unsafe {
                // SAFETY: `self.io_event` is a valid manual-reset event handle.
                let _ = ResetEvent(self.io_event.raw());
            }
            let mut ov = Overlapped {
                internal: 0,
                internal_high: 0,
                offset: 0,
                offset_high: 0,
                h_event: self.io_event.raw(),
            };
            let mut read_bytes: u32 = 0;
            let ok = unsafe {
                // SAFETY: `buf` is valid writable storage and `ov` remains alive until I/O completes
                // or is cancelled and awaited via `GetOverlappedResult` below.
                ReadFile(
                    self.pipe.raw(),
                    buf.as_mut_ptr().cast(),
                    to_read,
                    &mut read_bytes,
                    &mut ov,
                )
            };
            if ok != 0 {
                return Ok(read_bytes as usize);
            }
            let err = unsafe {
                // SAFETY: `GetLastError` has no preconditions.
                GetLastError()
            };
            if err == ERROR_BROKEN_PIPE {
                return Ok(0);
            }
            if err != ERROR_IO_PENDING {
                return Err(io::Error::from_raw_os_error(err as i32));
            }
            let wait = unsafe {
                // SAFETY: `self.io_event` is bound to `ov`.
                WaitForSingleObject(self.io_event.raw(), self.read_timeout_ms)
            };
            if wait == WAIT_TIMEOUT {
                let res = unsafe {
                    // SAFETY: Cancel pending I/O and drain completion before returning so stack `ov`
                    // and `buf` are never accessed after return.
                    let _ = CancelIoEx(self.pipe.raw(), &mut ov);
                    GetOverlappedResult(self.pipe.raw(), &mut ov, &mut read_bytes, 1)
                };
                if res != 0 && read_bytes > 0 {
                    return Ok(read_bytes as usize);
                }
                if res == 0 {
                    let cancel_err = unsafe {
                        // SAFETY: `GetLastError` has no preconditions.
                        GetLastError()
                    };
                    if cancel_err == ERROR_BROKEN_PIPE {
                        return Ok(0);
                    }
                }
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "helper named pipe read timed out",
                ));
            }
            if wait != WAIT_OBJECT_0 {
                unsafe {
                    // SAFETY: Cancel and drain pending overlapped read before returning error.
                    let _ = CancelIoEx(self.pipe.raw(), &mut ov);
                    let _ = GetOverlappedResult(self.pipe.raw(), &mut ov, &mut read_bytes, 1);
                }
                return Err(io::Error::last_os_error());
            }
            let res = unsafe {
                // SAFETY: `ov` signaled; retrieve transferred count.
                GetOverlappedResult(self.pipe.raw(), &mut ov, &mut read_bytes, 1)
            };
            if res == 0 {
                let ov_err = unsafe {
                    // SAFETY: `GetLastError` has no preconditions.
                    GetLastError()
                };
                if ov_err == ERROR_BROKEN_PIPE {
                    return Ok(0);
                }
                return Err(io::Error::from_raw_os_error(ov_err as i32));
            }
            Ok(read_bytes as usize)
        }
    }

    impl Write for OverlappedClientPipe {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let to_write = buf.len().min(u32::MAX as usize) as u32;
            unsafe {
                // SAFETY: `self.io_event` is a valid manual-reset event handle.
                let _ = ResetEvent(self.io_event.raw());
            }
            let mut ov = Overlapped {
                internal: 0,
                internal_high: 0,
                offset: 0,
                offset_high: 0,
                h_event: self.io_event.raw(),
            };
            let mut written: u32 = 0;
            let ok = unsafe {
                // SAFETY: `buf` is valid readable memory and `ov` stays alive until completion/cancel.
                WriteFile(
                    self.pipe.raw(),
                    buf.as_ptr().cast(),
                    to_write,
                    &mut written,
                    &mut ov,
                )
            };
            if ok != 0 {
                return Ok(written as usize);
            }
            let err = unsafe {
                // SAFETY: `GetLastError` has no preconditions.
                GetLastError()
            };
            if err != ERROR_IO_PENDING {
                return Err(io::Error::from_raw_os_error(err as i32));
            }
            let wait = unsafe {
                // SAFETY: Wait with bounded write timeout for overlapped completion.
                WaitForSingleObject(self.io_event.raw(), self.write_timeout_ms)
            };
            if wait == WAIT_TIMEOUT {
                unsafe {
                    // SAFETY: Cancel and drain pending write before returning (no stack UAR).
                    let _ = CancelIoEx(self.pipe.raw(), &mut ov);
                    let _ = GetOverlappedResult(self.pipe.raw(), &mut ov, &mut written, 1);
                }
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "helper named pipe write timed out",
                ));
            }
            if wait != WAIT_OBJECT_0 {
                unsafe {
                    // SAFETY: Cancel and drain pending write before returning error.
                    let _ = CancelIoEx(self.pipe.raw(), &mut ov);
                    let _ = GetOverlappedResult(self.pipe.raw(), &mut ov, &mut written, 1);
                }
                return Err(io::Error::last_os_error());
            }
            let res = unsafe {
                // SAFETY: `ov` signaled; collect written byte count.
                GetOverlappedResult(self.pipe.raw(), &mut ov, &mut written, 1)
            };
            if res == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(written as usize)
        }

        fn flush(&mut self) -> io::Result<()> {
            let ok = unsafe {
                // SAFETY: `self.pipe` is a valid connected named pipe handle.
                FlushFileBuffers(self.pipe.raw())
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
    }

    pub(super) fn open_helper_stream(
        path: &Path,
        io_timeout: Duration,
    ) -> io::Result<(PathBuf, OverlappedClientPipe)> {
        let pipe_name = normalize_windows_pipe_name(path);
        let mut wide: Vec<u16> = pipe_name.encode_utf16().collect();
        wide.push(0);
        let timeout_ms = io_timeout.as_millis().clamp(1, u32::MAX as u128) as u32;

        let try_open = || -> Result<OwnedHandle, u32> {
            let h = unsafe {
                // SAFETY: `wide` is NUL-terminated UTF-16 pipe path.
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    0,
                    ptr::null_mut(),
                    OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED | SQOS_IDENTIFICATION_ONLY,
                    ptr::null_mut(),
                )
            };
            if h.is_null() || h == INVALID_HANDLE_VALUE {
                Err(unsafe {
                    // SAFETY: `GetLastError` has no preconditions.
                    GetLastError()
                })
            } else {
                Ok(OwnedHandle(h))
            }
        };

        let pipe = match try_open() {
            Ok(h) => h,
            Err(ERROR_PIPE_BUSY) => {
                let waited = unsafe {
                    // SAFETY: `wide` is NUL-terminated UTF-16 pipe name.
                    WaitNamedPipeW(wide.as_ptr(), timeout_ms)
                };
                if waited == 0 {
                    return Err(io::Error::last_os_error());
                }
                try_open().map_err(|e| io::Error::from_raw_os_error(e as i32))?
            }
            Err(e) => return Err(io::Error::from_raw_os_error(e as i32)),
        };

        let ev = unsafe {
            // SAFETY: Anonymous manual-reset event initialized unsignaled.
            CreateEventW(ptr::null_mut(), 1, 0, ptr::null())
        };
        if ev.is_null() {
            return Err(io::Error::last_os_error());
        }

        Ok((
            PathBuf::from(pipe_name),
            OverlappedClientPipe {
                pipe,
                io_event: OwnedHandle(ev),
                read_timeout_ms: timeout_ms,
                write_timeout_ms: timeout_ms,
            },
        ))
    }
}

#[cfg(windows)]
type HelperStream = win_pipe::OverlappedClientPipe;

#[cfg(windows)]
fn set_stream_read_timeout(stream: &mut HelperStream, timeout: Duration) -> io::Result<()> {
    stream.set_read_timeout(timeout);
    Ok(())
}

#[cfg(windows)]
fn open_helper_stream(path: &Path, io_timeout: Duration) -> io::Result<(PathBuf, HelperStream)> {
    win_pipe::open_helper_stream(path, io_timeout)
}

#[cfg(any(unix, windows))]
struct HelperConnection {
    stream: HelperStream,
    reader: HelperFrameReader,
}

/// Synchronous IPC client speaking to `tominer-oc-helper` over Unix domain socket (Linux/Unix)
/// or Windows Named Pipe (`\\.\pipe\tominer-oc-helper`) and implementing [`OcBackend`].
#[cfg(any(unix, windows))]
pub struct OcHelperClient {
    socket_path: PathBuf,
    io_timeout: Duration,
    pinned_devices: HashMap<PciBusId, DevicePin>,
    conn: Mutex<HelperConnection>,
}

#[cfg(any(unix, windows))]
impl OcHelperClient {
    /// Connects to `socket_path` (or Named Pipe on Windows) using [`DEFAULT_CLIENT_IO_TIMEOUT`]
    /// and completes the protocol v1 `Handshake`.
    pub fn connect(socket_path: impl AsRef<Path>, devices: Vec<DevicePin>) -> Result<Self, OcError> {
        Self::connect_with_timeout(socket_path, devices, DEFAULT_CLIENT_IO_TIMEOUT)
    }

    /// Connects to `socket_path` (or Named Pipe on Windows) with explicit per-request read/write
    /// socket timeouts and completes the protocol v1 `Handshake`.
    pub fn connect_with_timeout(
        socket_path: impl AsRef<Path>,
        devices: Vec<DevicePin>,
        io_timeout: Duration,
    ) -> Result<Self, OcError> {
        let io_timeout = if io_timeout.is_zero() {
            DEFAULT_CLIENT_IO_TIMEOUT
        } else {
            io_timeout
        };
        let (path, mut stream) =
            open_helper_stream(socket_path.as_ref(), io_timeout).map_err(|e| {
                OcError::Io(format!(
                    "connect helper '{}': {e}",
                    socket_path.as_ref().display()
                ))
            })?;

        let mut pinned_devices = HashMap::with_capacity(devices.len());
        for pin in &devices {
            pinned_devices.insert(pin.pci_bus_id.clone(), pin.clone());
        }

        let req = OcHelperRequest::Handshake {
            protocol_version: HELPER_IPC_PROTOCOL_VERSION,
            miner_pid: std::process::id(),
            devices,
        };
        let mut reader = HelperFrameReader::new();
        write_helper_frame(&mut stream, &req)
            .map_err(|e| OcError::Io(format!("send handshake: {e}")))?;
        let deadline = Instant::now() + io_timeout;
        let resp: OcHelperResponse = reader
            .read_frame_with_deadline(
                &mut stream,
                io_timeout,
                deadline,
                io_timeout,
                set_stream_read_timeout,
                || false,
            )
            .map_err(|e| OcError::Io(format!("read handshake ack: {e}")))?;
        match resp {
            OcHelperResponse::HandshakeAck {
                protocol_version: HELPER_IPC_PROTOCOL_VERSION,
                ..
            } => Ok(Self {
                socket_path: path,
                io_timeout,
                pinned_devices,
                conn: Mutex::new(HelperConnection { stream, reader }),
            }),
            OcHelperResponse::HandshakeAck {
                protocol_version, ..
            } => Err(OcError::Backend(format!(
                "helper protocol version mismatch: {protocol_version}"
            ))),
            OcHelperResponse::Error { code, message } => {
                Err(OcError::Backend(format!("helper handshake error [{code}]: {message}")))
            }
            other => Err(OcError::Backend(format!(
                "unexpected helper handshake response: {other:?}"
            ))),
        }
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Returns the configured per-request I/O timeout for this client.
    pub const fn io_timeout(&self) -> Duration {
        self.io_timeout
    }

    /// Sends a lease heartbeat to reset the helper's dead-man rollback timer.
    pub fn send_heartbeat(&self) -> Result<(), OcError> {
        match self.roundtrip(&OcHelperRequest::Heartbeat)? {
            OcHelperResponse::HeartbeatAck => Ok(()),
            OcHelperResponse::Error { code, message } => {
                Err(OcError::Backend(format!("[{code}] {message}")))
            }
            other => Err(OcError::Backend(format!("unexpected heartbeat ack: {other:?}"))),
        }
    }

    /// Instructs the helper to retain this session's applied OC settings upon a clean disconnect
    /// (used by `tominer tune --apply` and `--no-reset-on-exit`), while still rolling back on
    /// crashes, protocol errors, or lease timeouts.
    pub fn keep_on_disconnect(&self) -> Result<(), OcError> {
        match self.roundtrip(&OcHelperRequest::KeepOnDisconnect)? {
            OcHelperResponse::KeepOnDisconnectAck => Ok(()),
            OcHelperResponse::Error { code, message } => {
                Err(OcError::Backend(format!("[{code}] {message}")))
            }
            other => Err(OcError::Backend(format!(
                "unexpected keep_on_disconnect ack: {other:?}"
            ))),
        }
    }

    /// Queries the helper's captured baseline and current OC spec for `pci`.
    pub fn query_snapshot(
        &self,
        pci: &PciBusId,
    ) -> Result<(Option<GpuBaselineSnapshot>, Option<GpuOcSpec>), OcError> {
        match self.roundtrip(&OcHelperRequest::QuerySnapshot {
            pci_bus_id: pci.clone(),
        })? {
            OcHelperResponse::Snapshot { baseline, current } => {
                Ok((baseline.map(|b| *b), current))
            }
            OcHelperResponse::Error { code, message } => {
                Err(OcError::Backend(format!("[{code}] {message}")))
            }
            other => Err(OcError::Backend(format!("unexpected snapshot reply: {other:?}"))),
        }
    }

    /// Instructs the helper to roll back all GPUs.
    pub fn rollback_all_remote(&self) -> Result<(), OcError> {
        match self.roundtrip(&OcHelperRequest::RollbackAll)? {
            OcHelperResponse::RolledBack => Ok(()),
            OcHelperResponse::Error { code, message } => {
                Err(OcError::Backend(format!("[{code}] {message}")))
            }
            other => Err(OcError::Backend(format!("unexpected rollback reply: {other:?}"))),
        }
    }

    fn roundtrip(&self, req: &OcHelperRequest) -> Result<OcHelperResponse, OcError> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| OcError::Io("helper IPC mutex poisoned".into()))?;
        let HelperConnection { stream, reader } = &mut *guard;
        write_helper_frame(stream, req).map_err(|e| OcError::Io(format!("helper write: {e}")))?;
        let deadline = Instant::now() + self.io_timeout;
        let res = reader.read_frame_with_deadline(
            stream,
            self.io_timeout,
            deadline,
            self.io_timeout,
            set_stream_read_timeout,
            || false,
        );
        if res.is_err() {
            reader.reset();
        }
        res.map_err(|e| OcError::Io(format!("helper read: {e}")))
    }
}

#[cfg(any(unix, windows))]
impl OcBackend for OcHelperClient {
    fn query_device_pin(&self, pci: &PciBusId) -> Result<DevicePin, OcError> {
        let (baseline, _) = self.query_snapshot(pci)?;
        if let Some(b) = baseline {
            Ok(b.pin)
        } else if let Some(pinned) = self.pinned_devices.get(pci) {
            Ok(pinned.clone())
        } else {
            Ok(DevicePin {
                pci_bus_id: pci.clone(),
                uuid: None,
            })
        }
    }

    fn capture_baseline(&self, pin: &DevicePin) -> Result<GpuBaselineSnapshot, OcError> {
        let (baseline, _) = self.query_snapshot(&pin.pci_bus_id)?;
        Ok(baseline.unwrap_or(GpuBaselineSnapshot {
            pin: pin.clone(),
            vendor: tominer_core::types::DeviceVendor::Amd,
            amd: None,
            nvml: None,
            adl2: None,
            nvapi: None,
        }))
    }

    fn apply_oc(
        &self,
        pin: &DevicePin,
        _baseline: &GpuBaselineSnapshot,
        spec: &GpuOcSpec,
    ) -> Result<OcApplyResult, OcError> {
        match self.roundtrip(&OcHelperRequest::ApplyOc {
            pci_bus_id: pin.pci_bus_id.clone(),
            uuid: pin.uuid.clone(),
            spec: spec.clone(),
        })? {
            OcHelperResponse::OcApplied { result } => Ok(result),
            OcHelperResponse::Error { code, message } => {
                if code == "identity_mismatch" {
                    Err(OcError::IdentityMismatch {
                        expected_pci: pin.pci_bus_id.to_string(),
                        actual_pci: pin.pci_bus_id.to_string(),
                        expected_uuid: pin.uuid.clone(),
                        actual_uuid: None,
                    })
                } else if code == "permission_denied" {
                    Err(OcError::PermissionDenied(message))
                } else {
                    Err(OcError::Backend(format!("[{code}] {message}")))
                }
            }
            other => Err(OcError::Backend(format!("unexpected apply reply: {other:?}"))),
        }
    }

    fn set_fan_duty(&self, pin: &DevicePin, duty_pct: u8) -> Result<(), OcError> {
        match self.roundtrip(&OcHelperRequest::SetFanDuty {
            pci_bus_id: pin.pci_bus_id.clone(),
            duty_pct,
        })? {
            OcHelperResponse::FanSet => Ok(()),
            OcHelperResponse::Error { code, message } => {
                Err(OcError::Backend(format!("[{code}] {message}")))
            }
            other => Err(OcError::Backend(format!("unexpected fan reply: {other:?}"))),
        }
    }

    fn rollback_device(&self, baseline: &GpuBaselineSnapshot) -> Result<(), OcError> {
        match self.roundtrip(&OcHelperRequest::RollbackDevice {
            pci_bus_id: baseline.pin.pci_bus_id.clone(),
            baseline: Some(Box::new(baseline.clone())),
        })? {
            OcHelperResponse::RolledBack => Ok(()),
            OcHelperResponse::Error { code, message } => {
                Err(OcError::Backend(format!("[{code}] {message}")))
            }
            other => Err(OcError::Backend(format!("unexpected rollback reply: {other:?}"))),
        }
    }

    fn heartbeat(&self) -> Result<(), OcError> {
        self.send_heartbeat()
    }

    fn keep_on_disconnect(&self) -> Result<(), OcError> {
        OcHelperClient::keep_on_disconnect(self)
    }

    fn recover_persisted(&self) -> Result<usize, OcError> {
        let mut restored = 0usize;
        let pcis: Vec<PciBusId> = self.pinned_devices.keys().cloned().collect();
        for pci in pcis {
            let (baseline, _) = self.query_snapshot(&pci)?;
            if let Some(snap) = baseline {
                self.rollback_device(&snap)?;
                restored += 1;
            }
        }
        Ok(restored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::oc::OcApplyStatus;
    #[cfg(unix)]
    use std::os::unix::net::UnixListener;
    #[cfg(unix)]
    use std::thread;

    #[test]
    fn windows_pipe_name_normalization() {
        assert_eq!(
            normalize_windows_pipe_name(Path::new(r"\\.\pipe\tominer-oc-helper")),
            r"\\.\pipe\tominer-oc-helper"
        );
        assert_eq!(
            normalize_windows_pipe_name(Path::new(r"\\.\PIPE\custom-oc")),
            r"\\.\PIPE\custom-oc"
        );
        assert_eq!(
            normalize_windows_pipe_name(Path::new("/run/tominer-oc-helper/oc.sock")),
            DEFAULT_WINDOWS_PIPE_NAME
        );
        assert_eq!(
            normalize_windows_pipe_name(Path::new("")),
            DEFAULT_WINDOWS_PIPE_NAME
        );
    }

    #[cfg(unix)]
    #[test]
    fn unix_socket_handshake_peercred_apply_and_rollback() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("oc-helper.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server_handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            #[cfg(target_os = "linux")]
            {
                let creds = extract_peer_credentials(&stream).unwrap();
                assert_eq!(creds.pid, std::process::id());
            }

            // 1. Handshake
            let req: OcHelperRequest = read_helper_frame(&mut stream).unwrap();
            assert!(matches!(req, OcHelperRequest::Handshake { protocol_version: 1, .. }));
            write_helper_frame(
                &mut stream,
                &OcHelperResponse::HandshakeAck {
                    protocol_version: 1,
                    server_pid: std::process::id(),
                },
            )
            .unwrap();

            // 2. Heartbeat
            let hb: OcHelperRequest = read_helper_frame(&mut stream).unwrap();
            assert_eq!(hb, OcHelperRequest::Heartbeat);
            write_helper_frame(&mut stream, &OcHelperResponse::HeartbeatAck).unwrap();

            // 3. ApplyOc
            let apply: OcHelperRequest = read_helper_frame(&mut stream).unwrap();
            assert!(matches!(apply, OcHelperRequest::ApplyOc { .. }));
            write_helper_frame(
                &mut stream,
                &OcHelperResponse::OcApplied {
                    result: OcApplyResult {
                        status: OcApplyStatus::Applied,
                        actual_mem_mhz: Some(405),
                        applied_lock_mhz: Some(405),
                        ..Default::default()
                    },
                },
            )
            .unwrap();

            // 4. RollbackAll
            let rb: OcHelperRequest = read_helper_frame(&mut stream).unwrap();
            assert_eq!(rb, OcHelperRequest::RollbackAll);
            write_helper_frame(&mut stream, &OcHelperResponse::RolledBack).unwrap();
        });

        let pci = PciBusId::parse("09:00.0").unwrap();
        let pin = DevicePin {
            pci_bus_id: pci.clone(),
            uuid: Some("AMD-UUID".into()),
        };
        let client = OcHelperClient::connect(&sock_path, vec![pin.clone()]).unwrap();
        client.send_heartbeat().unwrap();

        let base = GpuBaselineSnapshot {
            pin: pin.clone(),
            vendor: tominer_core::types::DeviceVendor::Amd,
            amd: None,
            nvml: None,
            adl2: None,
            nvapi: None,
        };
        let res = client
            .apply_oc(
                &pin,
                &base,
                &GpuOcSpec {
                    lmem_mhz: Some(405),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(res.status, OcApplyStatus::Applied);
        assert_eq!(res.applied_lock_mhz, Some(405));

        client.rollback_all_remote().unwrap();
        server_handle.join().unwrap();
    }

    #[test]
    fn incremental_frame_reader_recovers_across_wouldblock_and_timedout_splits() {
        use std::collections::VecDeque;

        enum Step {
            Bytes(Vec<u8>),
            Err(io::ErrorKind),
        }

        struct ScriptedReader {
            steps: VecDeque<Step>,
        }

        impl Read for ScriptedReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                match self.steps.pop_front() {
                    Some(Step::Bytes(mut data)) => {
                        let n = data.len().min(buf.len());
                        buf[..n].copy_from_slice(&data[..n]);
                        if n < data.len() {
                            self.steps.push_front(Step::Bytes(data.split_off(n)));
                        }
                        Ok(n)
                    }
                    Some(Step::Err(kind)) => Err(io::Error::new(kind, "simulated poll break")),
                    None => Ok(0),
                }
            }
        }

        let msg1 = OcHelperRequest::ApplyOc {
            pci_bus_id: PciBusId::parse("09:00.0").unwrap(),
            uuid: Some("GPU-UUID-1".into()),
            spec: GpuOcSpec {
                lcore_mhz: Some(2150),
                lmem_mhz: Some(405),
                ..Default::default()
            },
        };
        let msg2 = OcHelperRequest::Heartbeat;

        let mut wire1 = Vec::new();
        write_helper_frame(&mut wire1, &msg1).unwrap();
        let mut wire2 = Vec::new();
        write_helper_frame(&mut wire2, &msg2).unwrap();

        let split_payload = 4 + (wire1.len() - 4) / 2;
        let mut reader = ScriptedReader {
            steps: VecDeque::from([
                // Split the 4-byte length prefix across WouldBlock, TimedOut, and Interrupted.
                Step::Bytes(wire1[0..1].to_vec()),
                Step::Err(io::ErrorKind::WouldBlock),
                Step::Bytes(wire1[1..3].to_vec()),
                Step::Err(io::ErrorKind::TimedOut),
                Step::Err(io::ErrorKind::Interrupted),
                Step::Bytes(wire1[3..4].to_vec()),
                // Split payload across WouldBlock, then deliver rest of msg1 + prefix of msg2.
                Step::Bytes(wire1[4..split_payload].to_vec()),
                Step::Err(io::ErrorKind::WouldBlock),
                Step::Bytes([&wire1[split_payload..], &wire2[0..2]].concat()),
                Step::Err(io::ErrorKind::TimedOut),
                Step::Bytes(wire2[2..].to_vec()),
            ]),
        };

        let mut frame_reader = HelperFrameReader::new();

        // Poll 1: WouldBlock after 1 header byte (retained).
        let e1 = frame_reader
            .read_frame::<_, OcHelperRequest>(&mut reader)
            .unwrap_err();
        assert_eq!(e1.kind(), io::ErrorKind::WouldBlock);
        assert!(frame_reader.has_partial_frame());

        // Poll 2: TimedOut after 3 header bytes (retained).
        let e2 = frame_reader
            .read_frame::<_, OcHelperRequest>(&mut reader)
            .unwrap_err();
        assert_eq!(e2.kind(), io::ErrorKind::TimedOut);
        assert!(frame_reader.has_partial_frame());

        // Poll 3: Interrupted retried internally, header completed, partial payload read, then WouldBlock.
        let e3 = frame_reader
            .read_frame::<_, OcHelperRequest>(&mut reader)
            .unwrap_err();
        assert_eq!(e3.kind(), io::ErrorKind::WouldBlock);
        assert!(frame_reader.has_partial_frame());

        // Poll 4: Remainder of msg1 completes cleanly WITHOUT consuming wire2[0..2]!
        let got1: OcHelperRequest = frame_reader.read_frame(&mut reader).unwrap();
        assert_eq!(got1, msg1);
        assert!(!frame_reader.has_partial_frame());

        // Poll 5: Reads wire2[0..2] then hits TimedOut.
        let e5 = frame_reader
            .read_frame::<_, OcHelperRequest>(&mut reader)
            .unwrap_err();
        assert_eq!(e5.kind(), io::ErrorKind::TimedOut);
        assert!(frame_reader.has_partial_frame());

        // Poll 6: Remainder of msg2 completes cleanly!
        let got2: OcHelperRequest = frame_reader.read_frame(&mut reader).unwrap();
        assert_eq!(got2, msg2);
        assert!(!frame_reader.has_partial_frame());
    }

    #[test]
    fn slow_trickle_reader_hits_total_frame_deadline_promptly() {
        struct TrickleReader {
            data: Vec<u8>,
            pos: usize,
            delay_per_byte: Duration,
        }
        impl Read for TrickleReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                std::thread::sleep(self.delay_per_byte);
                buf[0] = self.data[self.pos];
                self.pos += 1;
                Ok(1)
            }
        }

        // Frame declares 1024-byte payload; trickling 1 byte every 25 ms would take ~25 s without
        // a total per-frame deadline (each individual read is well under poll_slice = 200 ms).
        let mut wire = Vec::with_capacity(4 + 1024);
        wire.extend_from_slice(&1024u32.to_be_bytes());
        wire.resize(4 + 1024, b' ');

        let mut trickle = TrickleReader {
            data: wire,
            pos: 0,
            delay_per_byte: Duration::from_millis(25),
        };
        let mut frame_reader = HelperFrameReader::new();
        let max_frame = Duration::from_millis(120);
        let session_deadline = Instant::now() + Duration::from_secs(30);
        let mut observed_timeouts = Vec::new();
        let t0 = Instant::now();
        let err = frame_reader
            .read_frame_with_deadline::<_, OcHelperRequest, _, _>(
                &mut trickle,
                max_frame,
                session_deadline,
                Duration::from_millis(200),
                |_r, d| {
                    observed_timeouts.push(d);
                    Ok(())
                },
                || false,
            )
            .unwrap_err();
        let elapsed = t0.elapsed();
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(
            err.to_string().contains("frame read deadline"),
            "unexpected error: {err}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "trickle read should abort near {max_frame:?}, took {elapsed:?}"
        );
        assert!(frame_reader.frame_started_at().is_some());
        // Verify per-read timeout shrank below poll_slice as deadline approached.
        assert!(observed_timeouts
            .iter()
            .any(|&d| d < Duration::from_millis(200)));
    }

    #[test]
    fn slow_trickle_reader_honors_shutdown_abort_between_bytes() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct AbortOnThirdByte {
            calls: usize,
            abort: std::sync::Arc<AtomicBool>,
        }
        impl Read for AbortOnThirdByte {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.calls += 1;
                if self.calls == 3 {
                    self.abort.store(true, Ordering::Release);
                }
                buf[0] = 0x00;
                Ok(1)
            }
        }

        let abort = std::sync::Arc::new(AtomicBool::new(false));
        let mut reader = AbortOnThirdByte {
            calls: 0,
            abort: std::sync::Arc::clone(&abort),
        };
        let mut frame_reader = HelperFrameReader::new();
        let err = frame_reader
            .read_frame_with_deadline::<_, OcHelperRequest, _, _>(
                &mut reader,
                Duration::from_secs(5),
                Instant::now() + Duration::from_secs(30),
                Duration::from_millis(200),
                |_r, _d| Ok(()),
                || abort.load(Ordering::Acquire),
            )
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::ConnectionAborted);
        assert_eq!(reader.calls, 3);
    }

    #[cfg(unix)]
    #[test]
    fn client_connect_and_roundtrip_enforce_explicit_socket_read_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("stalled-helper.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();

        // Accept and hold socket open without sending any response bytes.
        let server_handle = thread::spawn(move || {
            let (_stream, _) = listener.accept().unwrap();
            thread::sleep(Duration::from_millis(600));
        });

        let pci = PciBusId::parse("09:00.0").unwrap();
        let pin = DevicePin {
            pci_bus_id: pci,
            uuid: Some("AMD-TIMEOUT".into()),
        };
        let t0 = Instant::now();
        let err = match OcHelperClient::connect_with_timeout(
            &sock_path,
            vec![pin],
            Duration::from_millis(120),
        ) {
            Ok(_) => panic!("stalled helper must time out"),
            Err(e) => e,
        };
        let elapsed = t0.elapsed();
        assert!(
            matches!(err, OcError::Io(_)),
            "expected Io timeout error, got: {err:?}"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "client handshake should time out near 120ms, took {elapsed:?}"
        );
        server_handle.join().unwrap();
    }
}
