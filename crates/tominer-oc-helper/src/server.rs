//! Synchronous IPC server for `tominer-oc-helper`.
//!
//! - On Linux/Unix: binds a `0o660` Unix domain socket, authenticates every peer
//!   via `SO_PEERCRED` against the configured UID/GID allowlist, and enforces a
//!   dead-man lease that rolls back all active OC mutations on disconnect, lease
//!   expiry, or termination signal.
//! - On Windows: hosts a local-only Named Pipe (`\\.\pipe\tominer-oc-helper` with
//!   `PIPE_REJECT_REMOTE_CLIENTS`) speaking the exact same 4-byte length-prefixed
//!   JSON frame protocol and dead-man lease rollback semantics.

use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tominer_core::types::PciBusId;
use tominer_hwmon::{
    write_helper_frame, DevicePin, GpuBaselineSnapshot, GpuOcSpec, HelperFrameReader,
    OcApplyStatus, OcBackend, OcController, OcError, OcHelperRequest, OcHelperResponse,
    DEFAULT_MAX_FRAME_READ_DURATION, HELPER_IPC_PROTOCOL_VERSION,
};

/// Maximum number of concurrent authenticated IPC client sessions served simultaneously.
pub const MAX_CONCURRENT_CLIENTS: usize = 8;

/// Maximum poll slice for read timeouts so shutdown signals are observed promptly
/// even when `lease_duration` is long.
const READ_POLL_SLICE: Duration = Duration::from_millis(200);

/// Maximum total wall-clock time allowed to complete a single inbound IPC frame once its first
/// byte arrives (further clamped to `lease_duration`).
const MAX_FRAME_READ_DURATION: Duration = DEFAULT_MAX_FRAME_READ_DURATION;

struct ActiveClientGuard {
    counter: Arc<AtomicUsize>,
    finished: Arc<AtomicBool>,
}

impl Drop for ActiveClientGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
        self.finished.store(true, Ordering::Release);
    }
}

fn try_acquire_client_slot(counter: &AtomicUsize) -> bool {
    let mut cur = counter.load(Ordering::Acquire);
    while cur < MAX_CONCURRENT_CLIENTS {
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(observed) => cur = observed,
        }
    }
    false
}

fn reap_finished_workers<'scope>(
    workers: &mut Vec<(Arc<AtomicBool>, std::thread::ScopedJoinHandle<'scope, ()>)>,
) {
    let mut i = 0;
    while i < workers.len() {
        if workers[i].0.load(Ordering::Acquire) {
            let (_, handle) = workers.swap_remove(i);
            let _ = handle.join();
        } else {
            i += 1;
        }
    }
}

/// Shared synchronized OC controller and per-GPU session ownership table across concurrent
/// `tominer-oc-helper` client connections.
struct SharedOcState {
    controller: OcController,
    baselines: BTreeMap<PciBusId, GpuBaselineSnapshot>,
    current_specs: BTreeMap<PciBusId, GpuOcSpec>,
    /// Maps actively mutated PCI bus ID -> owning live `session_id`.
    /// Persisted crash-recovery baselines loaded from `state_dir` have no owner entry until
    /// claimed or rolled back.
    owners: BTreeMap<PciBusId, u64>,
}

impl SharedOcState {
    fn new(backend: Arc<dyn OcBackend>, state_dir: Option<&Path>) -> Self {
        let mut controller = match state_dir {
            Some(dir) => OcController::with_state_dir(backend, dir),
            None => OcController::new(backend),
        };
        let mut baselines = BTreeMap::new();
        match controller.load_persisted_baselines() {
            Ok(loaded) if loaded > 0 => {
                for pci in controller.baseline_pcis() {
                    if let Some(snap) = controller.baseline(&pci).cloned() {
                        baselines.insert(pci, snap);
                    }
                }
                tracing::info!(
                    loaded,
                    "loaded persisted OC baselines from helper state_dir for crash recovery"
                );
            }
            Ok(_) => {}
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "failed to load persisted OC baselines from helper state_dir"
                );
            }
        }
        Self {
            controller,
            baselines,
            current_specs: BTreeMap::new(),
            owners: BTreeMap::new(),
        }
    }

    fn reload_persisted_baselines(&mut self) {
        if let Ok(loaded) = self.controller.load_persisted_baselines() {
            if loaded > 0 {
                for pci in self.controller.baseline_pcis() {
                    if let Some(snap) = self.controller.baseline(&pci).cloned() {
                        self.baselines.entry(pci).or_insert(snap);
                    }
                }
            }
        }
    }
}

/// Shared bounded frame-read session loop used by both Unix domain socket and Windows Named Pipe
/// transports, enforcing total per-frame deadlines, dead-man lease expiry, prompt shutdown
/// rollback even against slow 1-byte trickle clients, and clean persistent-apply retention when
/// the client explicitly acknowledged [`OcHelperRequest::KeepOnDisconnect`].
fn run_bounded_session_loop<S, FSet>(
    stream: &mut S,
    session: &mut SessionState,
    lease_duration: Duration,
    shutdown: &AtomicBool,
    mut set_read_timeout: FSet,
) where
    S: Read + Write,
    FSet: FnMut(&mut S, Duration) -> io::Result<()>,
{
    let max_frame_duration = lease_duration.min(MAX_FRAME_READ_DURATION);
    let mut frame_reader = HelperFrameReader::new();
    let mut last_activity = Instant::now();
    let mut clean_eof = false;

    loop {
        if shutdown.load(Ordering::Acquire) {
            tracing::info!("shutdown requested during active session; rolling back");
            break;
        }

        let session_deadline = last_activity + lease_duration;
        match frame_reader.read_frame_with_deadline::<_, OcHelperRequest, _, _>(
            stream,
            max_frame_duration,
            session_deadline,
            READ_POLL_SLICE,
            &mut set_read_timeout,
            || shutdown.load(Ordering::Acquire),
        ) {
            Ok(req) => {
                last_activity = Instant::now();
                let resp = session.handle_request(req);
                if let Err(e) = write_helper_frame(stream, &resp) {
                    tracing::debug!("failed to write helper response: {e}");
                    break;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::ConnectionAborted => {
                tracing::info!("shutdown requested during frame read; rolling back active OC");
                break;
            }
            Err(e)
                if e.kind() == io::ErrorKind::UnexpectedEof && !frame_reader.has_partial_frame() =>
            {
                clean_eof = true;
                break;
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                if shutdown.load(Ordering::Acquire) {
                    tracing::info!("shutdown requested; rolling back active OC");
                    break;
                }
                if frame_reader
                    .frame_started_at()
                    .is_some_and(|started| started.elapsed() >= max_frame_duration)
                {
                    tracing::warn!(
                        max_frame_secs = max_frame_duration.as_secs_f64(),
                        "slow IPC frame exceeded per-frame read deadline; rolling back active OC"
                    );
                    break;
                }
                if last_activity.elapsed() >= lease_duration {
                    tracing::warn!(
                        lease_secs = lease_duration.as_secs_f64(),
                        "dead-man lease expired; rolling back active OC"
                    );
                    break;
                }
            }
            Err(e) => {
                tracing::debug!(
                    "client disconnected or sent invalid frame ({e}); rolling back active OC"
                );
                break;
            }
        }
    }

    if clean_eof && session.keep_on_disconnect {
        tracing::info!(
            session_id = session.session_id,
            "client disconnected cleanly after KeepOnDisconnect; retaining applied OC"
        );
        session.commit_persistent_owned();
    } else {
        session.rollback_owned();
    }
}

/// Maximum bounded write timeout for IPC responses so a stalled peer cannot wedge
/// the helper or defeat dead-man lease rollback.
const WRITE_TIMEOUT: Duration = Duration::from_secs(5);

struct SessionState {
    session_id: u64,
    shared: Arc<Mutex<SharedOcState>>,
    handshaked: bool,
    keep_on_disconnect: bool,
    pinned_devices: BTreeMap<PciBusId, DevicePin>,
}

impl SessionState {
    fn new(session_id: u64, shared: Arc<Mutex<SharedOcState>>) -> Self {
        if let Ok(mut guard) = shared.lock() {
            guard.reload_persisted_baselines();
        }
        Self {
            session_id,
            shared,
            handshaked: false,
            keep_on_disconnect: false,
            pinned_devices: BTreeMap::new(),
        }
    }

    fn handle_request(&mut self, req: OcHelperRequest) -> OcHelperResponse {
        match req {
            OcHelperRequest::Handshake {
                protocol_version,
                miner_pid,
                devices,
            } => {
                if protocol_version != HELPER_IPC_PROTOCOL_VERSION {
                    return OcHelperResponse::Error {
                        code: "protocol_mismatch".into(),
                        message: format!(
                            "unsupported protocol_version {protocol_version}, expected {HELPER_IPC_PROTOCOL_VERSION}"
                        ),
                    };
                }
                if self.handshaked {
                    tracing::warn!(
                        session_id = self.session_id,
                        "repeat Handshake received on active session; rolling back active OC before repinning"
                    );
                    self.rollback_owned();
                    self.keep_on_disconnect = false;
                }
                self.handshaked = true;
                self.pinned_devices.clear();
                for pin in devices {
                    self.pinned_devices.insert(pin.pci_bus_id.clone(), pin);
                }
                tracing::info!(
                    session_id = self.session_id,
                    miner_pid,
                    pinned_count = self.pinned_devices.len(),
                    "oc-helper handshake complete"
                );
                OcHelperResponse::HandshakeAck {
                    protocol_version: HELPER_IPC_PROTOCOL_VERSION,
                    server_pid: std::process::id(),
                }
            }
            OcHelperRequest::Heartbeat => OcHelperResponse::HeartbeatAck,
            OcHelperRequest::KeepOnDisconnect => {
                if !self.handshaked {
                    return OcHelperResponse::Error {
                        code: "not_handshaked".into(),
                        message: "handshake required before KeepOnDisconnect".into(),
                    };
                }
                self.keep_on_disconnect = true;
                OcHelperResponse::KeepOnDisconnectAck
            }
            OcHelperRequest::ApplyOc {
                pci_bus_id,
                uuid,
                spec,
            } => {
                if !self.handshaked {
                    return OcHelperResponse::Error {
                        code: "not_handshaked".into(),
                        message: "handshake required before ApplyOc".into(),
                    };
                }
                if let Err(e) = spec.validate() {
                    return oc_error_response(e);
                }
                let expected_pin = match self.resolve_pin(&pci_bus_id, uuid) {
                    Ok(pin) => pin,
                    Err(e) => return oc_error_response(e),
                };
                self.keep_on_disconnect = false;
                let mut shared = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                match shared.controller.apply_pinned(&expected_pin, &spec) {
                    Ok(result) => {
                        if result.status == OcApplyStatus::Applied {
                            if let Some(baseline) =
                                shared.controller.baseline(&pci_bus_id).cloned()
                            {
                                shared.baselines.insert(pci_bus_id.clone(), baseline);
                            }
                            shared.current_specs.insert(pci_bus_id.clone(), spec);
                            shared.owners.insert(pci_bus_id, self.session_id);
                        }
                        OcHelperResponse::OcApplied { result }
                    }
                    Err(e) => oc_error_response(e),
                }
            }
            OcHelperRequest::SetFanDuty {
                pci_bus_id,
                duty_pct,
            } => {
                if !self.handshaked {
                    return OcHelperResponse::Error {
                        code: "not_handshaked".into(),
                        message: "handshake required before SetFanDuty".into(),
                    };
                }
                if duty_pct > 100 {
                    return oc_error_response(OcError::Validation(format!(
                        "fan duty {duty_pct}% out of range (0..=100)"
                    )));
                }
                let expected_pin = match self.resolve_pin(&pci_bus_id, None) {
                    Ok(pin) => pin,
                    Err(e) => return oc_error_response(e),
                };
                self.keep_on_disconnect = false;
                let mut shared = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                match shared.controller.set_fan_duty_pinned(&expected_pin, duty_pct) {
                    Ok(()) => {
                        if let Some(baseline) = shared.controller.baseline(&pci_bus_id).cloned() {
                            shared.baselines.insert(pci_bus_id.clone(), baseline);
                        }
                        shared
                            .current_specs
                            .entry(pci_bus_id.clone())
                            .or_default()
                            .fan_pct = Some(duty_pct);
                        shared.owners.insert(pci_bus_id, self.session_id);
                        OcHelperResponse::FanSet
                    }
                    Err(e) => oc_error_response(e),
                }
            }
            OcHelperRequest::QuerySnapshot { pci_bus_id } => {
                if !self.handshaked {
                    return OcHelperResponse::Error {
                        code: "not_handshaked".into(),
                        message: "handshake required before QuerySnapshot".into(),
                    };
                }
                let mut shared = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                shared.reload_persisted_baselines();
                let baseline = shared
                    .controller
                    .baseline(&pci_bus_id)
                    .cloned()
                    .or_else(|| shared.baselines.get(&pci_bus_id).cloned())
                    .map(Box::new);
                OcHelperResponse::Snapshot {
                    baseline,
                    current: shared.current_specs.get(&pci_bus_id).cloned(),
                }
            }
            OcHelperRequest::RollbackDevice {
                pci_bus_id,
                baseline,
            } => {
                if !self.handshaked {
                    return OcHelperResponse::Error {
                        code: "not_handshaked".into(),
                        message: "handshake required before RollbackDevice".into(),
                    };
                }
                let mut shared = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                if shared.controller.baseline(&pci_bus_id).is_none() {
                    shared.reload_persisted_baselines();
                }
                if shared.controller.baseline(&pci_bus_id).is_some() {
                    match shared.controller.rollback_device(&pci_bus_id) {
                        Ok(()) => {
                            shared.baselines.remove(&pci_bus_id);
                            shared.current_specs.remove(&pci_bus_id);
                            shared.owners.remove(&pci_bus_id);
                            OcHelperResponse::RolledBack
                        }
                        Err(e) => oc_error_response(e),
                    }
                } else if let Some(provided) = baseline {
                    if provided.pin.pci_bus_id != pci_bus_id {
                        return oc_error_response(OcError::Validation(format!(
                            "rollback baseline PCI {} does not match requested PCI {}",
                            provided.pin.pci_bus_id, pci_bus_id
                        )));
                    }
                    if let Err(e) = self.resolve_pin(&pci_bus_id, provided.pin.uuid.clone()) {
                        return oc_error_response(e);
                    }
                    match shared.controller.rollback_with_baseline(&provided) {
                        Ok(()) => {
                            shared.baselines.remove(&pci_bus_id);
                            shared.current_specs.remove(&pci_bus_id);
                            shared.owners.remove(&pci_bus_id);
                            OcHelperResponse::RolledBack
                        }
                        Err(e) => oc_error_response(e),
                    }
                } else {
                    OcHelperResponse::RolledBack
                }
            }
            OcHelperRequest::RollbackAll => {
                if !self.handshaked {
                    return OcHelperResponse::Error {
                        code: "not_handshaked".into(),
                        message: "handshake required before RollbackAll".into(),
                    };
                }
                let mut shared = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                shared.reload_persisted_baselines();
                let target_pcis: Vec<PciBusId> = shared
                    .controller
                    .baseline_pcis()
                    .into_iter()
                    .filter(|pci| match shared.owners.get(pci) {
                        Some(&owner) => owner == self.session_id,
                        None => true, // Persisted crash-recovery baselines unowned by any live session.
                    })
                    .collect();
                let mut first_err: Option<OcError> = None;
                for pci in target_pcis {
                    match shared.controller.rollback_device(&pci) {
                        Ok(()) => {
                            shared.baselines.remove(&pci);
                            shared.current_specs.remove(&pci);
                            shared.owners.remove(&pci);
                        }
                        Err(e) => {
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                        }
                    }
                }
                match first_err {
                    Some(e) => oc_error_response(e),
                    None => OcHelperResponse::RolledBack,
                }
            }
        }
    }

    fn resolve_pin(
        &self,
        pci_bus_id: &PciBusId,
        req_uuid: Option<String>,
    ) -> Result<DevicePin, OcError> {
        let Some(pinned) = self.pinned_devices.get(pci_bus_id) else {
            return Err(OcError::DeviceNotFound(format!(
                "PCI {pci_bus_id} was not pinned during handshake"
            )));
        };
        if let (Some(pinned_uuid), Some(ref req_u)) = (&pinned.uuid, &req_uuid) {
            if pinned_uuid != req_u {
                return Err(OcError::IdentityMismatch {
                    expected_pci: pci_bus_id.to_string(),
                    actual_pci: pci_bus_id.to_string(),
                    expected_uuid: Some(pinned_uuid.clone()),
                    actual_uuid: Some(req_u.clone()),
                });
            }
        }
        Ok(DevicePin {
            pci_bus_id: pci_bus_id.clone(),
            uuid: req_uuid.or_else(|| pinned.uuid.clone()),
        })
    }

    fn rollback_owned(&mut self) {
        let mut shared = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let owned: Vec<PciBusId> = shared
            .owners
            .iter()
            .filter(|&(_, &owner)| owner == self.session_id)
            .map(|(pci, _)| pci.clone())
            .collect();
        for pci in owned {
            if shared.controller.rollback_device(&pci).is_ok() {
                shared.baselines.remove(&pci);
                shared.current_specs.remove(&pci);
                shared.owners.remove(&pci);
            }
        }
    }

    fn commit_persistent_owned(&mut self) {
        let mut shared = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let owned: Vec<PciBusId> = shared
            .owners
            .iter()
            .filter(|&(_, &owner)| owner == self.session_id)
            .map(|(pci, _)| pci.clone())
            .collect();
        for pci in owned {
            shared.controller.disarm_device(&pci);
            shared.baselines.remove(&pci);
            shared.current_specs.remove(&pci);
            shared.owners.remove(&pci);
        }
    }
}

fn oc_error_response(err: OcError) -> OcHelperResponse {
    let code = match &err {
        OcError::IdentityMismatch { .. } => "identity_mismatch",
        OcError::Validation(_) => "validation",
        OcError::PermissionDenied(_) => "permission_denied",
        OcError::Io(_) => "io_error",
        OcError::Backend(_) => "backend_error",
        OcError::DeviceNotFound(_) => "device_not_found",
    };
    OcHelperResponse::Error {
        code: code.into(),
        message: err.to_string(),
    }
}

#[cfg(unix)]
mod unix_impl {
    use std::ffi::CString;
    use std::fs::{self, DirBuilder};
    use std::io;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{DirBuilderExt, MetadataExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Component, Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use tominer_hwmon::OcBackend;

    use super::{
        reap_finished_workers, run_bounded_session_loop, try_acquire_client_slot,
        ActiveClientGuard, SessionState, SharedOcState, MAX_CONCURRENT_CLIENTS, READ_POLL_SLICE,
        WRITE_TIMEOUT,
    };
    use crate::{OcHelperConfig, OcHelperError};

    /// Returns the effective UID of the current process.
    pub fn current_euid() -> u32 {
        // SAFETY: `libc::geteuid()` is always safe to call and has no preconditions.
        unsafe { libc::geteuid() }
    }

    /// RAII wrapper around a validated parent directory file descriptor opened with
    /// `O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`.
    struct OwnedDirFd(libc::c_int);

    impl OwnedDirFd {
        fn as_raw(&self) -> libc::c_int {
            self.0
        }
    }

    impl Drop for OwnedDirFd {
        fn drop(&mut self) {
            // SAFETY: `self.0` is an exclusively owned valid directory FD opened in `bind`.
            unsafe {
                let _ = libc::close(self.0);
            }
        }
    }

    /// Rejects symlink or untrusted/writable parent components, creates missing leaf parent
    /// directories with restrictive `0o750` mode, opens the immediate parent directory with
    /// `O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`, and verifies via `fstat` that the
    /// immediate parent is owned by root or `euid` and is neither group- nor world-writable.
    fn validate_and_open_parent_dir(
        socket_path: &Path,
        euid: u32,
    ) -> io::Result<(OwnedDirFd, CString)> {
        if socket_path.as_os_str().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "socket path must not be empty",
            ));
        }
        if socket_path
            .components()
            .any(|c| matches!(c, Component::ParentDir))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "refusing '..' traversal component in socket path {}",
                    socket_path.display()
                ),
            ));
        }

        let abs_path = if socket_path.is_absolute() {
            socket_path.to_path_buf()
        } else {
            std::env::current_dir()?.join(socket_path)
        };

        let file_name = abs_path.file_name().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("socket path {} has no file name", socket_path.display()),
            )
        })?;
        let socket_name = CString::new(file_name.as_bytes()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "socket file name contains NUL byte",
            )
        })?;

        let parent = abs_path.parent().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "socket path {} has no parent directory",
                    socket_path.display()
                ),
            )
        })?;

        // Walk every component of `parent` from `/` and reject symlinks or untrusted/writable
        // non-sticky ancestors before creating or opening the final parent directory.
        let mut prefix = PathBuf::new();
        for comp in parent.components() {
            match comp {
                Component::RootDir => {
                    prefix.push(Path::new("/"));
                    continue;
                }
                Component::CurDir => continue,
                Component::Normal(part) => prefix.push(part),
                Component::ParentDir | Component::Prefix(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("invalid path component in {}", parent.display()),
                    ));
                }
            }

            match fs::symlink_metadata(&prefix) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            format!(
                                "refusing symlink component '{}' in socket path {}",
                                prefix.display(),
                                socket_path.display()
                            ),
                        ));
                    }
                    if !meta.file_type().is_dir() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!(
                                "socket path parent component '{}' is not a directory",
                                prefix.display()
                            ),
                        ));
                    }
                    let uid = meta.uid();
                    let mode = meta.mode() & 0o7777;
                    if uid != 0 && uid != euid {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            format!(
                                "refusing untrusted owner uid={uid} on socket path component '{}'",
                                prefix.display()
                            ),
                        ));
                    }
                    let is_root_sticky_tmp =
                        uid == 0 && (mode & 0o1000) != 0 && (mode & 0o002) != 0;
                    if (mode & 0o022) != 0 && !is_root_sticky_tmp {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            format!(
                                "refusing group- or world-writable ancestor '{}' (mode={mode:04o})",
                                prefix.display()
                            ),
                        ));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    DirBuilder::new().mode(0o750).create(&prefix)?;
                }
                Err(e) => return Err(e),
            }
        }

        let c_parent = CString::new(parent.as_os_str().as_bytes()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "socket parent path contains NUL byte",
            )
        })?;
        // SAFETY: `c_parent` is NUL-terminated; `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` guarantees
        // the opened descriptor refers directly to a non-symlink directory.
        let raw_fd = unsafe {
            libc::open(
                c_parent.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if raw_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let dir_fd = OwnedDirFd(raw_fd);

        let mut st: libc::stat = unsafe {
            // SAFETY: `libc::stat` is a plain C struct; zero-init is valid before `fstat`.
            std::mem::zeroed()
        };
        // SAFETY: `dir_fd` is a valid open directory FD and `st` is writable stack storage.
        if unsafe { libc::fstat(dir_fd.as_raw(), &mut st) } != 0 {
            return Err(io::Error::last_os_error());
        }

        if (st.st_mode & libc::S_IFMT) != libc::S_IFDIR {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("socket parent '{}' is not a directory", parent.display()),
            ));
        }
        if st.st_uid != 0 && st.st_uid != euid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "refusing untrusted socket parent '{}' owned by uid={}",
                    parent.display(),
                    st.st_uid
                ),
            ));
        }
        if (st.st_mode & 0o022) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "refusing group- or world-writable socket parent directory '{}' (mode={:04o})",
                    parent.display(),
                    st.st_mode & 0o7777
                ),
            ));
        }

        Ok((dir_fd, socket_name))
    }

    /// Parses supplementary groups from Linux `/proc/<pid>/status` after verifying that the
    /// process's effective UID and effective GID match the `SO_PEERCRED` credentials (mitigating
    /// PID-reuse TOCTOU).
    #[cfg(target_os = "linux")]
    pub(crate) fn parse_proc_status_groups(
        status: &str,
        expected_uid: u32,
        expected_gid: u32,
    ) -> Option<Vec<u32>> {
        let mut proc_euid: Option<u32> = None;
        let mut proc_egid: Option<u32> = None;
        let mut groups: Option<Vec<u32>> = None;

        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("Uid:") {
                proc_euid = rest.split_whitespace().nth(1).and_then(|s| s.parse().ok());
            } else if let Some(rest) = line.strip_prefix("Gid:") {
                proc_egid = rest.split_whitespace().nth(1).and_then(|s| s.parse().ok());
            } else if let Some(rest) = line.strip_prefix("Groups:") {
                let parsed: Vec<u32> = rest
                    .split_whitespace()
                    .filter_map(|tok| tok.parse::<u32>().ok())
                    .collect();
                groups = Some(parsed);
            }
        }

        if proc_euid != Some(expected_uid) || proc_egid != Some(expected_gid) {
            return None;
        }
        groups
    }

    /// Queries configured supplementary groups for `(uid, primary_gid)` via `getpwuid_r` +
    /// `getgrouplist` as a fallback when `/proc/<pid>/status` is unreadable (e.g. `hidepid=2`).
    #[cfg(target_os = "linux")]
    fn lookup_nss_supplementary_groups(uid: u32, primary_gid: u32) -> Option<Vec<u32>> {
        const MAX_GROUPS: usize = 1024;
        let mut pwd: libc::passwd = unsafe {
            // SAFETY: `libc::passwd` is a plain C struct; zero-init is valid before `getpwuid_r`.
            std::mem::zeroed()
        };
        let mut str_buf = vec![0u8; 4096];
        let mut res_ptr: *mut libc::passwd = std::ptr::null_mut();

        loop {
            let rc = unsafe {
                // SAFETY: `pwd`, `str_buf`, and `res_ptr` are valid writable buffers matching `str_buf.len()`.
                libc::getpwuid_r(
                    uid as libc::uid_t,
                    &mut pwd,
                    str_buf.as_mut_ptr().cast::<libc::c_char>(),
                    str_buf.len(),
                    &mut res_ptr,
                )
            };
            if rc == libc::ERANGE && str_buf.len() < 65_536 {
                str_buf.resize(str_buf.len() * 2, 0);
                continue;
            }
            if rc != 0 || res_ptr.is_null() || pwd.pw_name.is_null() {
                return None;
            }
            break;
        }

        let mut ngroups: libc::c_int = 64;
        let mut groups: Vec<libc::gid_t> = vec![0; ngroups as usize];
        let rc = unsafe {
            // SAFETY: `pwd.pw_name` is a NUL-terminated string backed by `str_buf`; `groups` has
            // capacity `ngroups` elements.
            libc::getgrouplist(
                pwd.pw_name,
                primary_gid as libc::gid_t,
                groups.as_mut_ptr(),
                &mut ngroups,
            )
        };
        if rc == -1 {
            let needed = usize::try_from(ngroups).ok()?.min(MAX_GROUPS);
            if needed == 0 {
                return Some(Vec::new());
            }
            ngroups = needed as libc::c_int;
            groups.resize(needed, 0);
            let rc2 = unsafe {
                // SAFETY: `groups` was resized to `needed == ngroups`.
                libc::getgrouplist(
                    pwd.pw_name,
                    primary_gid as libc::gid_t,
                    groups.as_mut_ptr(),
                    &mut ngroups,
                )
            };
            if rc2 < 0 {
                return None;
            }
        }
        let count = usize::try_from(ngroups).unwrap_or(0).min(groups.len());
        Some(groups[..count].to_vec())
    }

    /// Bounded concurrent Unix-socket server hosting a shared [`OcController`] for `tominer`.
    pub struct OcHelperServer {
        config: OcHelperConfig,
        shared: Arc<Mutex<SharedOcState>>,
        next_session_id: AtomicU64,
        listener: UnixListener,
        parent_dir_fd: OwnedDirFd,
        socket_name: CString,
    }

    impl OcHelperServer {
        /// Binds the Unix domain socket at `config.socket_path`, sets `0o660` permissions
        /// atomically without symlink-following `chmod(2)`, and prepares to accept authenticated
        /// clients.
        pub fn bind(
            mut config: OcHelperConfig,
            backend: Arc<dyn OcBackend>,
        ) -> Result<Self, OcHelperError> {
            let euid = current_euid();
            if config.allow_uids.is_empty() && config.allow_gids.is_empty() {
                config.allow_uids.push(euid);
            }
            if config.lease_duration.is_zero() {
                config.lease_duration = Duration::from_secs(tominer_hwmon::HELPER_LEASE_SECS);
            }

            let (parent_dir_fd, socket_name) =
                validate_and_open_parent_dir(&config.socket_path, euid)?;

            // Inspect any pre-existing entry strictly inside `parent_dir_fd` without following symlinks.
            let mut existing_st: libc::stat = unsafe { std::mem::zeroed() };
            // SAFETY: `parent_dir_fd` is valid, `socket_name` is NUL-terminated, and
            // `AT_SYMLINK_NOFOLLOW` never follows symlinks.
            let stat_rc = unsafe {
                libc::fstatat(
                    parent_dir_fd.as_raw(),
                    socket_name.as_ptr(),
                    &mut existing_st,
                    libc::AT_SYMLINK_NOFOLLOW,
                )
            };
            if stat_rc == 0 {
                if (existing_st.st_mode & libc::S_IFMT) != libc::S_IFSOCK {
                    return Err(OcHelperError::Io(io::Error::new(
                        io::ErrorKind::AlreadyExists,
                        format!(
                            "refusing to overwrite non-socket path {}",
                            config.socket_path.display()
                        ),
                    )));
                }
                // SAFETY: `parent_dir_fd` and `socket_name` are valid; `unlinkat` never follows symlinks.
                if unsafe { libc::unlinkat(parent_dir_fd.as_raw(), socket_name.as_ptr(), 0) } != 0 {
                    return Err(OcHelperError::Io(io::Error::last_os_error()));
                }
            } else {
                let err = io::Error::last_os_error();
                if err.raw_os_error() != Some(libc::ENOENT) {
                    return Err(OcHelperError::Io(err));
                }
            }

            let mode = config.socket_mode & 0o777;
            // Restrict umask to `0o077` across `bind()` so the socket is created owner-only
            // (zero group/world exposure before `fchownat`/`fchmodat`), while preserving owner
            // execute bits so any concurrent thread calling `mkdir`/`tempdir()` is unaffected.
            let listener = {
                static UMASK_LOCK: Mutex<()> = Mutex::new(());
                let _guard = UMASK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: `umask` is a standard POSIX syscall serialized by `UMASK_LOCK` and
                // restored immediately after `UnixListener::bind`.
                let prev_mask = unsafe { libc::umask(0o077) };
                let bound = UnixListener::bind(&config.socket_path);
                unsafe {
                    libc::umask(prev_mask);
                }
                bound?
            };

            let mut bound_st: libc::stat = unsafe { std::mem::zeroed() };
            // SAFETY: `parent_dir_fd` and `socket_name` are valid; `AT_SYMLINK_NOFOLLOW` verifies
            // the newly created entry directly inside the validated parent directory.
            if unsafe {
                libc::fstatat(
                    parent_dir_fd.as_raw(),
                    socket_name.as_ptr(),
                    &mut bound_st,
                    libc::AT_SYMLINK_NOFOLLOW,
                )
            } != 0
            {
                let err = io::Error::last_os_error();
                return Err(OcHelperError::Io(err));
            }
            if (bound_st.st_mode & libc::S_IFMT) != libc::S_IFSOCK || bound_st.st_uid != euid {
                return Err(OcHelperError::Io(io::Error::other(format!(
                    "bound path {} is not an owned Unix domain socket",
                    config.socket_path.display()
                ))));
            }

            if let Some(gid) = config.socket_gid {
                // SAFETY: `parent_dir_fd` and `socket_name` are valid; `uid = u32::MAX` (`-1`)
                // preserves owner UID; `AT_SYMLINK_NOFOLLOW` never follows symlinks.
                let rc = unsafe {
                    libc::fchownat(
                        parent_dir_fd.as_raw(),
                        socket_name.as_ptr(),
                        u32::MAX as libc::uid_t,
                        gid as libc::gid_t,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                };
                if rc != 0 {
                    let err = io::Error::last_os_error();
                    unsafe {
                        let _ = libc::unlinkat(parent_dir_fd.as_raw(), socket_name.as_ptr(), 0);
                    }
                    return Err(OcHelperError::Io(err));
                }
            }

            // Apply requested socket permissions strictly via dirfd-scoped `fchmodat` inside the
            // verified non-group/world-writable `parent_dir_fd`. Prefer `AT_SYMLINK_NOFOLLOW`
            // (kernel `fchmodat2` / BSD) and fall back to flags=0 only on `EOPNOTSUPP`/`EINVAL`
            // after re-verifying the exact bound socket `(st_dev, st_ino)` without following links.
            let mode_t = mode as libc::mode_t;
            if (bound_st.st_mode & 0o777) != mode_t {
                // SAFETY: `parent_dir_fd` and `socket_name` are valid.
                let nofollow_rc = unsafe {
                    libc::fchmodat(
                        parent_dir_fd.as_raw(),
                        socket_name.as_ptr(),
                        mode_t,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                };
                if nofollow_rc != 0 {
                    let err = io::Error::last_os_error();
                    let unsupported = matches!(
                        err.raw_os_error(),
                        Some(libc::EOPNOTSUPP | libc::EINVAL)
                    );
                    if !unsupported {
                        unsafe {
                            let _ =
                                libc::unlinkat(parent_dir_fd.as_raw(), socket_name.as_ptr(), 0);
                        }
                        return Err(OcHelperError::Io(err));
                    }

                    let mut verify_st: libc::stat = unsafe { std::mem::zeroed() };
                    // SAFETY: Re-verify inode identity strictly without following symlinks.
                    if unsafe {
                        libc::fstatat(
                            parent_dir_fd.as_raw(),
                            socket_name.as_ptr(),
                            &mut verify_st,
                            libc::AT_SYMLINK_NOFOLLOW,
                        )
                    } != 0
                        || (verify_st.st_mode & libc::S_IFMT) != libc::S_IFSOCK
                        || verify_st.st_dev != bound_st.st_dev
                        || verify_st.st_ino != bound_st.st_ino
                    {
                        return Err(OcHelperError::Io(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            format!(
                                "socket inode changed unexpectedly under {}",
                                config.socket_path.display()
                            ),
                        )));
                    }
                    // SAFETY: `parent_dir_fd` is verified non-writable by unprivileged users and
                    // `socket_name` was verified above to be our bound socket inode.
                    let rc = unsafe {
                        libc::fchmodat(
                            parent_dir_fd.as_raw(),
                            socket_name.as_ptr(),
                            mode as libc::mode_t,
                            0,
                        )
                    };
                    if rc != 0 {
                        let err2 = io::Error::last_os_error();
                        unsafe {
                            let _ =
                                libc::unlinkat(parent_dir_fd.as_raw(), socket_name.as_ptr(), 0);
                        }
                        return Err(OcHelperError::Io(err2));
                    }
                }
            }

            listener.set_nonblocking(true)?;

            tracing::info!(
                socket = %config.socket_path.display(),
                lease_secs = config.lease_duration.as_secs_f64(),
                allow_uids = ?config.allow_uids,
                allow_gids = ?config.allow_gids,
                "tominer-oc-helper listening"
            );

            let shared = Arc::new(Mutex::new(SharedOcState::new(
                backend,
                config.state_dir.as_deref(),
            )));

            Ok(Self {
                config,
                shared,
                next_session_id: AtomicU64::new(1),
                listener,
                parent_dir_fd,
                socket_name,
            })
        }

        /// Returns the bound socket path.
        pub fn socket_path(&self) -> &Path {
            &self.config.socket_path
        }

        /// Accepts and serves authenticated connections concurrently (up to
        /// [`MAX_CONCURRENT_CLIENTS`]) until `shutdown` becomes `true`, joining all active
        /// client threads cleanly before returning.
        pub fn run_until(&self, shutdown: &AtomicBool) {
            let active_clients = Arc::new(AtomicUsize::new(0));
            std::thread::scope(|scope| {
                let mut workers: Vec<(Arc<AtomicBool>, std::thread::ScopedJoinHandle<'_, ()>)> =
                    Vec::new();

                while !shutdown.load(Ordering::Acquire) {
                    reap_finished_workers(&mut workers);

                    match self.listener.accept() {
                        Ok((stream, _addr)) => {
                            if !self.authorize_peer(&stream) {
                                drop(stream);
                                continue;
                            }
                            if !try_acquire_client_slot(&active_clients) {
                                tracing::warn!(
                                    max_clients = MAX_CONCURRENT_CLIENTS,
                                    "rejecting oc-helper connection: max concurrent clients reached"
                                );
                                drop(stream);
                                continue;
                            }
                            let finished = Arc::new(AtomicBool::new(false));
                            let guard = ActiveClientGuard {
                                counter: Arc::clone(&active_clients),
                                finished: Arc::clone(&finished),
                            };
                            let session_id = self.next_session_id.fetch_add(1, Ordering::Relaxed);
                            let handle = scope.spawn(move || {
                                let _guard = guard;
                                self.handle_connection(stream, session_id, shutdown);
                            });
                            workers.push((finished, handle));
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(25));
                        }
                        Err(e) => {
                            tracing::error!(
                                "accept error on {}: {e}",
                                self.config.socket_path.display()
                            );
                            std::thread::sleep(Duration::from_millis(50));
                        }
                    }
                }
                // `std::thread::scope` joins all remaining worker threads on exit.
            });
        }

        #[cfg(target_os = "linux")]
        fn is_authorized(&self, pid: u32, uid: u32, gid: u32) -> bool {
            if self.config.allow_uids.contains(&uid) || self.config.allow_gids.contains(&gid) {
                return true;
            }
            if self.config.allow_gids.is_empty() {
                return false;
            }
            if pid > 0 {
                let status_path = format!("/proc/{pid}/status");
                match fs::read_to_string(&status_path) {
                    Ok(status) => {
                        return parse_proc_status_groups(&status, uid, gid).is_some_and(|groups| {
                            groups.iter().any(|g| self.config.allow_gids.contains(g))
                        });
                    }
                    Err(e) => {
                        tracing::debug!(
                            pid,
                            error = %e,
                            "cannot read /proc/<pid>/status for supplementary groups; falling back to getgrouplist"
                        );
                    }
                }
            }
            lookup_nss_supplementary_groups(uid, gid)
                .is_some_and(|groups| groups.iter().any(|g| self.config.allow_gids.contains(g)))
        }

        fn authorize_peer(&self, stream: &UnixStream) -> bool {
            #[cfg(target_os = "linux")]
            match tominer_hwmon::extract_peer_credentials(stream) {
                Ok(creds) => {
                    if !self.is_authorized(creds.pid, creds.uid, creds.gid) {
                        tracing::warn!(
                            pid = creds.pid,
                            uid = creds.uid,
                            gid = creds.gid,
                            "rejecting unauthorized oc-helper peer"
                        );
                        return false;
                    }
                    tracing::debug!(
                        pid = creds.pid,
                        uid = creds.uid,
                        gid = creds.gid,
                        "accepted authorized oc-helper peer"
                    );
                    true
                }
                Err(e) => {
                    tracing::warn!("failed to extract SO_PEERCRED from peer: {e}");
                    false
                }
            }

            #[cfg(not(target_os = "linux"))]
            {
                let _ = stream;
                tracing::error!(
                    "SO_PEERCRED peer authentication is unsupported on this Unix platform; rejecting connection (fail-closed)"
                );
                false
            }
        }

        fn handle_connection(
            &self,
            mut stream: UnixStream,
            session_id: u64,
            shutdown: &AtomicBool,
        ) {
            if let Err(e) = stream.set_nonblocking(false) {
                tracing::warn!("failed to set blocking mode on peer stream: {e}");
                return;
            }

            let read_timeout = self.config.lease_duration.min(READ_POLL_SLICE);
            if let Err(e) = stream.set_read_timeout(Some(read_timeout)) {
                tracing::warn!("failed to set read timeout on peer stream: {e}");
                return;
            }
            if let Err(e) = stream.set_write_timeout(Some(WRITE_TIMEOUT)) {
                tracing::warn!("failed to set write timeout on peer stream: {e}");
                return;
            }

            let mut session = SessionState::new(session_id, Arc::clone(&self.shared));
            run_bounded_session_loop(
                &mut stream,
                &mut session,
                self.config.lease_duration,
                shutdown,
                |s, timeout| s.set_read_timeout(Some(timeout)),
            );
        }
    }

    impl Drop for OcHelperServer {
        fn drop(&mut self) {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            // SAFETY: Only unlink our socket inside `parent_dir_fd` if it is still a socket.
            unsafe {
                if libc::fstatat(
                    self.parent_dir_fd.as_raw(),
                    self.socket_name.as_ptr(),
                    &mut st,
                    libc::AT_SYMLINK_NOFOLLOW,
                ) == 0
                    && (st.st_mode & libc::S_IFMT) == libc::S_IFSOCK
                {
                    let _ = libc::unlinkat(
                        self.parent_dir_fd.as_raw(),
                        self.socket_name.as_ptr(),
                        0,
                    );
                }
            }
        }
    }
}

#[cfg(unix)]
pub use unix_impl::{current_euid, OcHelperServer};

#[cfg(windows)]
mod windows_impl {
    use std::ffi::c_void;
    use std::io::{self, Read, Write};
    use std::path::{Path, PathBuf};
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use tominer_hwmon::oc::helper_ipc::normalize_windows_pipe_name;
    use tominer_hwmon::OcBackend;

    use super::{
        reap_finished_workers, run_bounded_session_loop, try_acquire_client_slot,
        ActiveClientGuard, SessionState, SharedOcState, MAX_CONCURRENT_CLIENTS, READ_POLL_SLICE,
        WRITE_TIMEOUT,
    };
    use crate::{OcHelperConfig, OcHelperError};

    type Handle = *mut c_void;

    const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;
    const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
    const FILE_FLAG_FIRST_PIPE_INSTANCE: u32 = 0x0008_0000;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const PIPE_TYPE_BYTE: u32 = 0x0000_0000;
    const PIPE_READMODE_BYTE: u32 = 0x0000_0000;
    const PIPE_WAIT: u32 = 0x0000_0000;
    const PIPE_REJECT_REMOTE_CLIENTS: u32 = 0x0000_0008;
    const PIPE_UNLIMITED_INSTANCES: u32 = 255;
    const PIPE_BUF_BYTES: u32 = 65_536;
    const SDDL_REVISION_1: u32 = 1;

    /// Restrictive SDDL DACL: protected (`P`), Generic All (`GA`) strictly for Local SYSTEM (`SY`),
    /// Builtin Administrators (`BA`), and Creator/Owner (`OW`).
    const PIPE_SDDL: &str = "D:P(A;;GA;;;SY)(A;;GA;;;BA)(A;;GA;;;OW)";

    const ERROR_BROKEN_PIPE: u32 = 109;
    const ERROR_PIPE_CONNECTED: u32 = 535;
    const ERROR_IO_PENDING: u32 = 997;
    const WAIT_OBJECT_0: u32 = 0;
    const WAIT_TIMEOUT: u32 = 258;

    #[repr(C)]
    struct SecurityAttributes {
        n_length: u32,
        lp_security_descriptor: *mut c_void,
        b_inherit_handle: i32,
    }

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: Handle,
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            string_security_descriptor: *const u16,
            string_sd_revision: u32,
            security_descriptor: *mut *mut c_void,
            security_descriptor_size: *mut u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateNamedPipeW(
            lp_name: *const u16,
            dw_open_mode: u32,
            dw_pipe_mode: u32,
            n_max_instances: u32,
            n_out_buffer_size: u32,
            n_in_buffer_size: u32,
            n_default_time_out: u32,
            lp_security_attributes: *mut c_void,
        ) -> Handle;
        fn ConnectNamedPipe(h_named_pipe: Handle, lp_overlapped: *mut Overlapped) -> i32;
        fn DisconnectNamedPipe(h_named_pipe: Handle) -> i32;
        fn FlushFileBuffers(h_file: Handle) -> i32;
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
        fn CreateEventW(
            lp_event_attributes: *mut c_void,
            b_manual_reset: i32,
            b_initial_state: i32,
            lp_name: *const u16,
        ) -> Handle;
        fn ResetEvent(h_event: Handle) -> i32;
        fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: u32) -> u32;
        fn GetOverlappedResult(
            h_file: Handle,
            lp_overlapped: *mut Overlapped,
            lp_number_of_bytes_transferred: *mut u32,
            b_wait: i32,
        ) -> i32;
        fn CancelIoEx(h_file: Handle, lp_overlapped: *mut Overlapped) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
        fn GetLastError() -> u32;
        fn GetNamedPipeClientProcessId(pipe: Handle, client_process_id: *mut u32) -> i32;
    }

    struct OwnedSecurityDescriptor(*mut c_void);

    impl OwnedSecurityDescriptor {
        fn from_sddl(sddl: &str) -> io::Result<Self> {
            let mut wide: Vec<u16> = sddl.encode_utf16().collect();
            wide.push(0);
            let mut sd: *mut c_void = ptr::null_mut();
            let ok = unsafe {
                // SAFETY: `wide` is NUL-terminated UTF-16 SDDL; `sd` receives a `LocalAlloc`
                // security descriptor freed via `LocalFree` in `Drop`.
                ConvertStringSecurityDescriptorToSecurityDescriptorW(
                    wide.as_ptr(),
                    SDDL_REVISION_1,
                    &mut sd,
                    ptr::null_mut(),
                )
            };
            if ok == 0 || sd.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self(sd))
        }

        fn raw(&self) -> *mut c_void {
            self.0
        }
    }

    impl Drop for OwnedSecurityDescriptor {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was allocated by `ConvertStringSecurityDescriptorToSecurityDescriptorW`.
                unsafe {
                    let _ = LocalFree(self.0);
                }
            }
        }
    }

    struct OwnedHandle(Handle);

    // SAFETY: Win32 kernel handles are process-global tokens that can be moved across threads
    // when owned exclusively.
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

    fn create_manual_event() -> io::Result<OwnedHandle> {
        let ev = unsafe {
            // SAFETY: Anonymous manual-reset event initialized to unsignaled.
            CreateEventW(ptr::null_mut(), 1, 0, ptr::null())
        };
        if ev.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(OwnedHandle(ev))
    }

    fn create_pipe_instance(wide_name: &[u16], first_instance: bool) -> io::Result<OwnedHandle> {
        let sd = OwnedSecurityDescriptor::from_sddl(PIPE_SDDL)?;
        let mut sa = SecurityAttributes {
            n_length: std::mem::size_of::<SecurityAttributes>() as u32,
            lp_security_descriptor: sd.raw(),
            b_inherit_handle: 0,
        };
        let mut open_mode = PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED;
        if first_instance {
            open_mode |= FILE_FLAG_FIRST_PIPE_INSTANCE;
        }
        let handle = unsafe {
            // SAFETY: `wide_name` is a NUL-terminated UTF-16 pipe path; `sa` carries a valid
            // restrictive DACL (`SYSTEM`/`Admins`/`Owner`) kept alive across `CreateNamedPipeW`;
            // `PIPE_REJECT_REMOTE_CLIENTS` restricts connections to local peers and
            // `FILE_FLAG_FIRST_PIPE_INSTANCE` prevents pipe squatting on initial bind.
            CreateNamedPipeW(
                wide_name.as_ptr(),
                open_mode,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                PIPE_UNLIMITED_INSTANCES,
                PIPE_BUF_BYTES,
                PIPE_BUF_BYTES,
                0,
                (&mut sa as *mut SecurityAttributes).cast(),
            )
        };
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        Ok(OwnedHandle(handle))
    }

    struct OverlappedPipeStream {
        pipe: OwnedHandle,
        io_event: OwnedHandle,
        read_timeout_ms: u32,
    }

    impl OverlappedPipeStream {
        fn new(pipe: OwnedHandle, read_timeout: Duration) -> io::Result<Self> {
            let io_event = create_manual_event()?;
            let ms = read_timeout.as_millis().clamp(1, u32::MAX as u128) as u32;
            Ok(Self {
                pipe,
                io_event,
                read_timeout_ms: ms,
            })
        }

        fn set_read_timeout(&mut self, read_timeout: Duration) {
            self.read_timeout_ms = read_timeout.as_millis().clamp(1, u32::MAX as u128) as u32;
        }

        fn client_pid(&self) -> Option<u32> {
            let mut pid: u32 = 0;
            let ok = unsafe {
                // SAFETY: `self.pipe` is a connected named pipe handle and `pid` is writable storage.
                GetNamedPipeClientProcessId(self.pipe.raw(), &mut pid)
            };
            if ok != 0 {
                Some(pid)
            } else {
                None
            }
        }
    }

    impl Drop for OverlappedPipeStream {
        fn drop(&mut self) {
            // SAFETY: Flush and disconnect server-side pipe handle before `OwnedHandle::drop` closes it.
            unsafe {
                let _ = FlushFileBuffers(self.pipe.raw());
                let _ = DisconnectNamedPipe(self.pipe.raw());
            }
        }
    }

    impl Read for OverlappedPipeStream {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let to_read = buf.len().min(u32::MAX as usize) as u32;
            unsafe {
                // SAFETY: `self.io_event` is a valid manual-reset event.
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
                // SAFETY: `buf` is valid writable memory of at least `to_read` bytes; `ov` stays
                // alive until I/O completes or is explicitly cancelled and awaited below.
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
                // SAFETY: `self.io_event` is a valid event handle associated with `ov`.
                WaitForSingleObject(self.io_event.raw(), self.read_timeout_ms)
            };
            if wait == WAIT_TIMEOUT {
                let res = unsafe {
                    // SAFETY: Cancel pending overlapped read and wait for completion so `ov` and
                    // `buf` are never touched by the kernel after returning.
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
                    "named pipe read timed out",
                ));
            }
            if wait != WAIT_OBJECT_0 {
                unsafe {
                    // SAFETY: Cancel and drain overlapped I/O before returning error.
                    let _ = CancelIoEx(self.pipe.raw(), &mut ov);
                    let _ = GetOverlappedResult(self.pipe.raw(), &mut ov, &mut read_bytes, 1);
                }
                return Err(io::Error::last_os_error());
            }

            let res = unsafe {
                // SAFETY: `ov` has signaled completion; collect transferred byte count.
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

    impl Write for OverlappedPipeStream {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let to_write = buf.len().min(u32::MAX as usize) as u32;
            unsafe {
                // SAFETY: `self.io_event` is a valid manual-reset event.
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
                // SAFETY: `buf` is valid readable memory of at least `to_write` bytes; `ov` stays
                // alive until `GetOverlappedResult` completes below.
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
            let write_timeout_ms = WRITE_TIMEOUT.as_millis().clamp(1, u32::MAX as u128) as u32;
            let wait = unsafe {
                // SAFETY: Wait with bounded timeout for pending write event to signal.
                WaitForSingleObject(self.io_event.raw(), write_timeout_ms)
            };
            if wait == WAIT_TIMEOUT {
                unsafe {
                    // SAFETY: Cancel pending overlapped write and drain completion so stack `ov`
                    // and `buf` are never touched by the kernel after returning (no stack UAR).
                    let _ = CancelIoEx(self.pipe.raw(), &mut ov);
                    let _ = GetOverlappedResult(self.pipe.raw(), &mut ov, &mut written, 1);
                }
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "named pipe write timed out",
                ));
            }
            if wait != WAIT_OBJECT_0 {
                unsafe {
                    // SAFETY: Cancel and drain pending overlapped write before returning error.
                    let _ = CancelIoEx(self.pipe.raw(), &mut ov);
                    let _ = GetOverlappedResult(self.pipe.raw(), &mut ov, &mut written, 1);
                }
                return Err(io::Error::last_os_error());
            }
            let res = unsafe {
                // SAFETY: `ov` signaled; collect bytes written.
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

    /// Bounded concurrent multi-instance Windows Named Pipe (`\\.\pipe\tominer-oc-helper`)
    /// server hosting a shared [`OcController`] for `tominer`.
    pub struct OcHelperServer {
        config: OcHelperConfig,
        shared: Arc<Mutex<SharedOcState>>,
        next_session_id: AtomicU64,
        wide_pipe_name: Vec<u16>,
        initial_pipe: Mutex<Option<OwnedHandle>>,
    }

    impl OcHelperServer {
        /// Binds the Windows Named Pipe at `config.socket_path` (normalized to `\\.\pipe\...`).
        pub fn bind(
            mut config: OcHelperConfig,
            backend: Arc<dyn OcBackend>,
        ) -> Result<Self, OcHelperError> {
            if config.lease_duration.is_zero() {
                config.lease_duration = Duration::from_secs(tominer_hwmon::HELPER_LEASE_SECS);
            }

            let pipe_name = normalize_windows_pipe_name(&config.socket_path);
            config.socket_path = PathBuf::from(&pipe_name);

            let mut wide_pipe_name: Vec<u16> = pipe_name.encode_utf16().collect();
            wide_pipe_name.push(0);

            let first_pipe = create_pipe_instance(&wide_pipe_name, true)?;
            let shared = Arc::new(Mutex::new(SharedOcState::new(
                backend,
                config.state_dir.as_deref(),
            )));

            tracing::info!(
                pipe = %config.socket_path.display(),
                lease_secs = config.lease_duration.as_secs_f64(),
                "tominer-oc-helper listening on Windows Named Pipe"
            );

            Ok(Self {
                config,
                shared,
                next_session_id: AtomicU64::new(1),
                wide_pipe_name,
                initial_pipe: Mutex::new(Some(first_pipe)),
            })
        }

        /// Returns the bound Named Pipe path.
        pub fn socket_path(&self) -> &Path {
            &self.config.socket_path
        }

        /// Accepts and serves Named Pipe clients concurrently (up to [`MAX_CONCURRENT_CLIENTS`]
        /// multi-instance pipe handles) until `shutdown` becomes `true`, joining all active
        /// worker threads before returning.
        pub fn run_until(&self, shutdown: &AtomicBool) {
            let active_clients = Arc::new(AtomicUsize::new(0));
            std::thread::scope(|scope| {
                let mut workers: Vec<(Arc<AtomicBool>, std::thread::ScopedJoinHandle<'_, ()>)> =
                    Vec::new();

                while !shutdown.load(Ordering::Acquire) {
                    reap_finished_workers(&mut workers);

                    if active_clients.load(Ordering::Acquire) >= MAX_CONCURRENT_CLIENTS {
                        std::thread::sleep(Duration::from_millis(25));
                        continue;
                    }

                    let pipe = {
                        let mut guard = self
                            .initial_pipe
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        guard.take()
                    };
                    let pipe = match pipe {
                        Some(p) => p,
                        None => match create_pipe_instance(&self.wide_pipe_name, false) {
                            Ok(p) => p,
                            Err(e) => {
                                tracing::error!(
                                    "CreateNamedPipeW error on {}: {e}",
                                    self.config.socket_path.display()
                                );
                                std::thread::sleep(Duration::from_millis(50));
                                continue;
                            }
                        },
                    };

                    match self.accept_client(&pipe, shutdown) {
                        Ok(true) => {
                            if !try_acquire_client_slot(&active_clients) {
                                tracing::warn!(
                                    max_clients = MAX_CONCURRENT_CLIENTS,
                                    "rejecting named pipe client: max concurrent clients reached"
                                );
                                drop(pipe);
                                continue;
                            }
                            let finished = Arc::new(AtomicBool::new(false));
                            let guard = ActiveClientGuard {
                                counter: Arc::clone(&active_clients),
                                finished: Arc::clone(&finished),
                            };
                            let session_id = self.next_session_id.fetch_add(1, Ordering::Relaxed);
                            let handle = scope.spawn(move || {
                                let _guard = guard;
                                self.handle_connection(pipe, session_id, shutdown);
                            });
                            workers.push((finished, handle));
                        }
                        Ok(false) => break,
                        Err(e) => {
                            tracing::error!(
                                "ConnectNamedPipe error on {}: {e}",
                                self.config.socket_path.display()
                            );
                            std::thread::sleep(Duration::from_millis(50));
                        }
                    }
                }
                // `std::thread::scope` joins all remaining worker threads on exit.
            });
        }

        fn accept_client(&self, pipe: &OwnedHandle, shutdown: &AtomicBool) -> io::Result<bool> {
            let ev = create_manual_event()?;
            let mut ov = Overlapped {
                internal: 0,
                internal_high: 0,
                offset: 0,
                offset_high: 0,
                h_event: ev.raw(),
            };
            let ok = unsafe {
                // SAFETY: `pipe` is a valid overlapped named pipe handle; `ov` remains alive
                // until connect completes or is cancelled and awaited below.
                ConnectNamedPipe(pipe.raw(), &mut ov)
            };
            if ok != 0 {
                return Ok(true);
            }
            let err = unsafe {
                // SAFETY: `GetLastError` has no preconditions.
                GetLastError()
            };
            if err == ERROR_PIPE_CONNECTED {
                return Ok(true);
            }
            if err != ERROR_IO_PENDING {
                return Err(io::Error::from_raw_os_error(err as i32));
            }

            loop {
                if shutdown.load(Ordering::Acquire) {
                    let mut transferred: u32 = 0;
                    unsafe {
                        // SAFETY: Cancel pending `ConnectNamedPipe` and wait so `ov` is no longer referenced.
                        let _ = CancelIoEx(pipe.raw(), &mut ov);
                        let _ = GetOverlappedResult(pipe.raw(), &mut ov, &mut transferred, 1);
                    }
                    return Ok(false);
                }
                let wait = unsafe {
                    // SAFETY: `ev` is a valid event handle bound to `ov`.
                    WaitForSingleObject(ev.raw(), 50)
                };
                if wait == WAIT_OBJECT_0 {
                    let mut transferred: u32 = 0;
                    let res = unsafe {
                        // SAFETY: `ov` signaled; finalize connect status.
                        GetOverlappedResult(pipe.raw(), &mut ov, &mut transferred, 1)
                    };
                    if res != 0 {
                        return Ok(true);
                    }
                    return Err(io::Error::last_os_error());
                }
                if wait != WAIT_TIMEOUT {
                    let mut transferred: u32 = 0;
                    unsafe {
                        // SAFETY: Cancel and drain pending connect on unexpected wait failure.
                        let _ = CancelIoEx(pipe.raw(), &mut ov);
                        let _ = GetOverlappedResult(pipe.raw(), &mut ov, &mut transferred, 1);
                    }
                    return Err(io::Error::last_os_error());
                }
            }
        }

        fn handle_connection(
            &self,
            pipe: OwnedHandle,
            session_id: u64,
            shutdown: &AtomicBool,
        ) {
            let read_timeout = self.config.lease_duration.min(READ_POLL_SLICE);
            let mut stream = match OverlappedPipeStream::new(pipe, read_timeout) {
                Ok(s) => s,
                Err(e) => {
                    tracing::warn!("failed to create overlapped pipe stream: {e}");
                    return;
                }
            };

            if let Some(pid) = stream.client_pid() {
                tracing::debug!(
                    session_id,
                    pid,
                    "accepted local Windows Named Pipe oc-helper peer"
                );
            }

            let mut session = SessionState::new(session_id, Arc::clone(&self.shared));
            run_bounded_session_loop(
                &mut stream,
                &mut session,
                self.config.lease_duration,
                shutdown,
                |s, timeout| {
                    s.set_read_timeout(timeout);
                    Ok(())
                },
            );
        }
    }
}

#[cfg(windows)]
pub use windows_impl::OcHelperServer;

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::unix_impl::parse_proc_status_groups;

    #[test]
    fn parse_proc_status_groups_verifies_uid_gid_and_extracts_supplementary_gids() {
        let status = "\
Name:\ttominer
Uid:\t1000\t1000\t1000\t1000
Gid:\t1000\t1000\t1000\t1000
Groups:\t44 985 989 1000 
";
        assert_eq!(
            parse_proc_status_groups(status, 1000, 1000),
            Some(vec![44, 985, 989, 1000])
        );
        // PID reuse mismatch (different effective UID or GID) MUST fail closed.
        assert_eq!(parse_proc_status_groups(status, 1001, 1000), None);
        assert_eq!(parse_proc_status_groups(status, 1000, 1001), None);

        // Empty supplementary group list still parses cleanly when UID/GID match.
        let empty = "Uid:\t1000\t1000\t1000\t1000\nGid:\t1000\t1000\t1000\t1000\nGroups:\t\n";
        assert_eq!(parse_proc_status_groups(empty, 1000, 1000), Some(vec![]));
    }
}
