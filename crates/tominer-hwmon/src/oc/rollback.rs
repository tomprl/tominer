//! Pinned baseline snapshot persistence and guaranteed OC rollback (`Drop`, shutdown, fault, `--gpu-reset-oc`).

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tominer_core::types::{DeviceVendor, PciBusId};

use crate::adl2::Adl2Baseline;
use crate::amdgpu_sysfs::AmdSysfsBaseline;
use crate::nvapi::NvApiBaseline;
use crate::nvml::NvmlBaseline;
use crate::oc::{DevicePin, GpuOcSpec, OcApplyResult, OcApplyStatus, OcBackend, OcError};

/// Canonical baseline filename persisted under `--state-dir` for `--gpu-reset-oc`.
pub const OC_BASELINE_FILENAME: &str = "oc-baseline.json";

/// Pre-mining hardware baseline snapshot captured before the first OC mutation on a GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuBaselineSnapshot {
    pub pin: DevicePin,
    pub vendor: DeviceVendor,
    pub amd: Option<AmdSysfsBaseline>,
    pub nvml: Option<NvmlBaseline>,
    pub adl2: Option<Adl2Baseline>,
    pub nvapi: Option<NvApiBaseline>,
}

/// Persisted collection of active GPU OC baselines for crash/`--gpu-reset-oc` recovery.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct BaselineLockfile {
    schema_version: u32,
    devices: BTreeMap<String, GpuBaselineSnapshot>,
}

/// Transactional OC controller enforcing PCI/UUID identity pinning, baseline capture,
/// external-drift monitoring, and automatic `rollback_all()` on `Drop`.
pub struct OcController {
    backend: Arc<dyn OcBackend>,
    baselines: BTreeMap<PciBusId, GpuBaselineSnapshot>,
    baseline_file: Option<PathBuf>,
    no_reset_on_exit: bool,
    rolled_back: bool,
}

impl OcController {
    /// Creates a new controller backed by `backend` without disk baseline persistence.
    pub fn new(backend: Arc<dyn OcBackend>) -> Self {
        Self {
            backend,
            baselines: BTreeMap::new(),
            baseline_file: None,
            no_reset_on_exit: false,
            rolled_back: false,
        }
    }

    /// Creates a new controller persisting captured baselines atomically to `<state_dir>/oc-baseline.json`.
    pub fn with_state_dir(backend: Arc<dyn OcBackend>, state_dir: &Path) -> Self {
        Self {
            backend,
            baselines: BTreeMap::new(),
            baseline_file: Some(state_dir.join(OC_BASELINE_FILENAME)),
            no_reset_on_exit: false,
            rolled_back: false,
        }
    }

    /// Controls whether a clean `exit 0` skips OC rollback (`--no-reset-on-exit`).
    ///
    /// Fault, thermal-shutdown, watchdog, and panic/`Drop` exits ALWAYS roll back regardless.
    pub fn set_no_reset_on_exit(&mut self, no_reset: bool) {
        self.no_reset_on_exit = no_reset;
    }

    /// Returns whether `--no-reset-on-exit` is active.
    pub const fn no_reset_on_exit(&self) -> bool {
        self.no_reset_on_exit
    }

    /// Sends a keepalive heartbeat to the underlying [`OcBackend`] (e.g. `tominer-oc-helper`)
    /// so dead-man rollback leases remain active during quiet mining or tuning intervals.
    pub fn heartbeat(&self) -> Result<(), OcError> {
        self.backend.heartbeat()
    }

    /// Validates `spec`, verifies PCI/UUID identity pinning, captures baseline if absent,
    /// and applies OC through the configured [`OcBackend`].
    ///
    /// Baselines are ONLY retained and persisted when `apply_oc` returns [`OcApplyStatus::Applied`]
    /// (never for `SkippedUnprivileged`, `SkippedUnsupported`, or `NoOp`). On `Err`, only domains
    /// previously confirmed applied are rolled back without over-marking unapplied domains from `spec`.
    pub fn apply_pinned(
        &mut self,
        expected_pin: &DevicePin,
        spec: &GpuOcSpec,
    ) -> Result<OcApplyResult, OcError> {
        spec.validate()?;

        self.verify_identity(expected_pin)?;

        let was_newly_captured = !self.baselines.contains_key(&expected_pin.pci_bus_id);
        let baseline = match self.baselines.get(&expected_pin.pci_bus_id) {
            Some(existing) => existing.clone(),
            None => self.backend.capture_baseline(expected_pin)?,
        };

        match self.backend.apply_oc(expected_pin, &baseline, spec) {
            Ok(res) => {
                match res.status {
                    OcApplyStatus::SkippedUnprivileged => {
                        tracing::warn!(
                            "OC write skipped for {} (insufficient privileges — run with tominer-oc-helper or elevated permissions)",
                            expected_pin.pci_bus_id
                        );
                    }
                    OcApplyStatus::SkippedUnsupported => {
                        tracing::warn!(
                            "OC write skipped for {} (unsupported on this platform/driver)",
                            expected_pin.pci_bus_id
                        );
                    }
                    OcApplyStatus::NoOp => {}
                    OcApplyStatus::Applied => {
                        self.rolled_back = false;
                        let stored = self
                            .baselines
                            .entry(expected_pin.pci_bus_id.clone())
                            .or_insert(baseline);
                        if let Some(ref mut nvml_base) = stored.nvml {
                            if let Some(domains) = res.applied_domains {
                                nvml_base.mark_applied_domains(
                                    domains.gpu_locked_clocks,
                                    domains.mem_locked_clocks,
                                    domains.core_offset,
                                    domains.mem_offset,
                                    domains.fan_manual,
                                );
                            } else {
                                nvml_base.mark_applied_domains(
                                    spec.lcore_mhz.is_some_and(|v| v != 0),
                                    spec.lmem_mhz.is_some_and(|v| v != 0),
                                    spec.core_offset_mhz.is_some_and(|v| v != 0),
                                    spec.mem_offset_mhz.is_some_and(|v| v != 0),
                                    spec.fan_pct.is_some(),
                                );
                            }
                        }
                        self.persist_baselines();
                    }
                }
                Ok(res)
            }
            Err(err) => {
                tracing::warn!(
                    "OC apply failed for {} — rolling back baseline: {err}",
                    expected_pin.pci_bus_id
                );
                // Only roll back a previously-committed baseline (which accurately records the
                // domains actually mutated prior to this failed call). Backends perform their own
                // transactional partial-step rollback before returning Err, so we must NOT blindly
                // mark every requested domain from `spec` onto the NVML baseline.
                if !was_newly_captured {
                    match self.backend.rollback_device(&baseline) {
                        Ok(()) => {
                            self.baselines.remove(&expected_pin.pci_bus_id);
                            if self.baselines.is_empty() {
                                self.rolled_back = true;
                                self.remove_baseline_file();
                            } else {
                                self.persist_baselines();
                            }
                        }
                        Err(rb_err) => {
                            tracing::error!(
                                "OC rollback failed for {}: {rb_err}",
                                expected_pin.pci_bus_id
                            );
                        }
                    }
                }
                Err(err)
            }
        }
    }

    /// Applies a pinned fan duty change after verifying PCI/UUID identity.
    pub fn set_fan_duty_pinned(
        &mut self,
        expected_pin: &DevicePin,
        duty_pct: u8,
    ) -> Result<(), OcError> {
        if duty_pct > 100 {
            return Err(OcError::Validation(format!(
                "fan duty {duty_pct}% out of range (0..=100)"
            )));
        }
        self.verify_identity(expected_pin)?;
        let baseline = match self.baselines.get(&expected_pin.pci_bus_id) {
            Some(existing) => existing.clone(),
            None => self.backend.capture_baseline(expected_pin)?,
        };
        self.backend.set_fan_duty(expected_pin, duty_pct)?;
        self.rolled_back = false;
        let stored = self
            .baselines
            .entry(expected_pin.pci_bus_id.clone())
            .or_insert(baseline);
        if let Some(ref mut nvml_base) = stored.nvml {
            nvml_base.mark_applied_domains(false, false, false, false, true);
        }
        self.persist_baselines();
        Ok(())
    }

    /// Checks all managed GPUs for external OC/memory-policy drift; returns PCIs that rolled back.
    pub fn check_external_drift(&mut self) -> Vec<PciBusId> {
        let pcis: Vec<PciBusId> = self.baselines.keys().cloned().collect();
        let mut drifted = Vec::new();
        for pci in pcis {
            let Some(baseline) = self.baselines.get(&pci).cloned() else {
                continue;
            };
            match self.backend.check_external_drift(&baseline.pin) {
                Ok(true) => {
                    tracing::warn!(
                        "external OC drift detected on {} — restoring baseline",
                        pci
                    );
                    let _ = self.backend.rollback_device(&baseline);
                    drifted.push(pci);
                }
                Ok(false) => {}
                Err(e) => {
                    tracing::debug!("external drift check skipped for {pci}: {e}");
                }
            }
        }
        drifted
    }

    /// Rolls back a single GPU by PCI bus ID without touching sibling GPUs.
    ///
    /// Retains the baseline entry and disk lockfile if hardware rollback fails so subsequent
    /// recovery attempts can still restore stock settings.
    pub fn rollback_device(&mut self, pci: &PciBusId) -> Result<(), OcError> {
        let Some(baseline) = self.baselines.get(pci).cloned() else {
            return Ok(());
        };
        self.backend.rollback_device(&baseline)?;
        self.baselines.remove(pci);
        if self.baselines.is_empty() {
            self.rolled_back = true;
            self.remove_baseline_file();
        } else {
            self.persist_baselines();
        }
        Ok(())
    }

    /// Verifies device identity and executes rollback for an explicit persisted baseline snapshot
    /// (used for cross-session `--gpu-reset-oc` recovery).
    pub fn rollback_with_baseline(&mut self, baseline: &GpuBaselineSnapshot) -> Result<(), OcError> {
        self.verify_identity(&baseline.pin)?;
        self.backend.rollback_device(baseline)?;
        if self.baselines.remove(&baseline.pin.pci_bus_id).is_some() {
            if self.baselines.is_empty() {
                self.rolled_back = true;
                self.remove_baseline_file();
            } else {
                self.persist_baselines();
            }
        }
        Ok(())
    }

    /// Disarms rollback tracking for `pci` WITHOUT resetting hardware (used on clean exit after
    /// `--no-reset-on-exit` / `tominer tune --apply` / helper `KeepOnDisconnect`).
    pub fn disarm_device(&mut self, pci: &PciBusId) -> bool {
        let removed = self.baselines.remove(pci).is_some();
        if removed {
            if self.baselines.is_empty() {
                self.rolled_back = true;
                self.remove_baseline_file();
            } else {
                self.persist_baselines();
            }
        }
        removed
    }

    /// Loads any persisted baselines from `<state_dir>/oc-baseline.json` into this controller
    /// without overwriting live baselines already captured in memory.
    pub fn load_persisted_baselines(&mut self) -> Result<usize, OcError> {
        let Some(ref path) = self.baseline_file else {
            return Ok(0);
        };
        let raw = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(e) => return Err(OcError::Io(format!("read {}: {e}", path.display()))),
        };
        let lockfile: BaselineLockfile = serde_json::from_str(&raw)
            .map_err(|e| OcError::Io(format!("parse {}: {e}", path.display())))?;
        let mut loaded = 0usize;
        for (pci_str, baseline) in lockfile.devices {
            let pci = PciBusId::parse(&pci_str)
                .unwrap_or_else(|_| baseline.pin.pci_bus_id.clone());
            if let std::collections::btree_map::Entry::Vacant(slot) = self.baselines.entry(pci) {
                slot.insert(baseline);
                loaded += 1;
            }
        }
        if !self.baselines.is_empty() {
            self.rolled_back = false;
        }
        Ok(loaded)
    }

    /// Returns all PCI bus IDs currently tracked with captured or loaded baselines.
    pub fn baseline_pcis(&self) -> Vec<PciBusId> {
        self.baselines.keys().cloned().collect()
    }

    /// Rolls back a single GPU identified by PCI bus ID string (`"dddd:bb:dd.f"` or `"bb:dd.f"`)
    /// without touching sibling GPUs.
    pub fn rollback_device_by_str(&mut self, pci_bus_id: &str) -> Result<(), OcError> {
        let pci = PciBusId::parse(pci_bus_id)
            .map_err(|e| OcError::Validation(format!("invalid PCI bus ID '{pci_bus_id}': {e}")))?;
        self.rollback_device(&pci)
    }

    /// Exits OC management respecting `--no-reset-on-exit`:
    /// - On `clean_exit == true && no_reset_on_exit`: notifies out-of-process backends
    ///   (`keep_on_disconnect`), clears baseline tracking, and disarms `Drop` rollback
    ///   WITHOUT resetting GPUs.
    /// - Otherwise (`!clean_exit` thermal/fault/watchdog OR `!no_reset_on_exit`): executes [`Self::rollback_all`].
    pub fn rollback_for_exit(&mut self, clean_exit: bool) -> Vec<(PciBusId, Result<(), OcError>)> {
        if clean_exit && self.no_reset_on_exit {
            tracing::info!("--no-reset-on-exit active on clean exit; skipping GPU OC rollback");
            let mut results = Vec::new();
            if !self.baselines.is_empty() {
                if let Err(err) = self.backend.keep_on_disconnect() {
                    tracing::warn!(
                        error = %err,
                        "OC backend keep_on_disconnect failed on clean exit"
                    );
                    if let Some(first_pci) = self.baselines.keys().next().cloned() {
                        results.push((first_pci, Err(err)));
                    }
                }
            }
            self.baselines.clear();
            self.rolled_back = true;
            self.remove_baseline_file();
            return results;
        }
        self.rollback_all()
    }

    /// Rolls back all GPUs whose baselines were captured by this controller.
    ///
    /// Only removes a GPU's baseline (and deletes `oc-baseline.json`) after confirmed restoration.
    pub fn rollback_all(&mut self) -> Vec<(PciBusId, Result<(), OcError>)> {
        if self.rolled_back && self.baselines.is_empty() {
            return Vec::new();
        }
        let entries: Vec<(PciBusId, GpuBaselineSnapshot)> =
            self.baselines.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let mut results = Vec::with_capacity(entries.len());
        for (pci, baseline) in entries {
            let res = self.backend.rollback_device(&baseline);
            match res {
                Ok(()) => {
                    self.baselines.remove(&pci);
                    results.push((pci, Ok(())));
                }
                Err(e) => {
                    tracing::error!("OC rollback failed for {}: {e}", pci);
                    results.push((pci, Err(e)));
                }
            }
        }
        if self.baselines.is_empty() {
            self.rolled_back = true;
            self.remove_baseline_file();
        } else {
            self.rolled_back = false;
            self.persist_baselines();
        }
        results
    }

    /// Returns the number of GPUs with captured baselines.
    pub fn active_baseline_count(&self) -> usize {
        self.baselines.len()
    }

    /// Returns the captured baseline snapshot (including updated applied-domain flags) for `pci`.
    pub fn baseline(&self, pci: &PciBusId) -> Option<&GpuBaselineSnapshot> {
        self.baselines.get(pci)
    }

    /// Recovers and rolls back baselines from `<state_dir>/oc-baseline.json` (and any persisted
    /// baselines held by an out-of-process `OcBackend`, e.g. `tominer-oc-helper`).
    ///
    /// Removes `<state_dir>/oc-baseline.json` ONLY after every entry is confirmed restored;
    /// if any device fails to restore, the remaining un-restored baselines are preserved on disk.
    pub fn recover_from_state_dir(
        backend: &dyn OcBackend,
        state_dir: &Path,
    ) -> Result<usize, OcError> {
        let path = state_dir.join(OC_BASELINE_FILENAME);
        let raw = match fs::read_to_string(&path) {
            Ok(s) => Some(s),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(OcError::Io(format!("read {}: {e}", path.display()))),
        };

        let mut restored = 0usize;
        if let Some(raw) = raw {
            let lockfile: BaselineLockfile = serde_json::from_str(&raw)
                .map_err(|e| OcError::Io(format!("parse {}: {e}", path.display())))?;
            let mut remaining = BTreeMap::new();
            let mut first_err: Option<OcError> = None;

            for (key, baseline) in lockfile.devices {
                match backend.rollback_device(&baseline) {
                    Ok(()) => restored += 1,
                    Err(e) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                        remaining.insert(key, baseline);
                    }
                }
            }

            if remaining.is_empty() {
                let _ = fs::remove_file(&path);
            } else {
                write_baseline_lockfile_atomic(&path, &remaining);
                if let Some(err) = first_err {
                    return Err(err);
                }
            }
        }

        restored += backend.recover_persisted()?;
        Ok(restored)
    }

    fn verify_identity(&self, expected: &DevicePin) -> Result<(), OcError> {
        let actual = self.backend.query_device_pin(&expected.pci_bus_id)?;
        if actual.pci_bus_id != expected.pci_bus_id {
            return Err(OcError::IdentityMismatch {
                expected_pci: expected.pci_bus_id.to_string(),
                actual_pci: actual.pci_bus_id.to_string(),
                expected_uuid: expected.uuid.clone(),
                actual_uuid: actual.uuid,
            });
        }
        if expected.uuid.is_some() && actual.uuid != expected.uuid {
            return Err(OcError::IdentityMismatch {
                expected_pci: expected.pci_bus_id.to_string(),
                actual_pci: actual.pci_bus_id.to_string(),
                expected_uuid: expected.uuid.clone(),
                actual_uuid: actual.uuid,
            });
        }
        Ok(())
    }

    fn persist_baselines(&self) {
        let Some(ref path) = self.baseline_file else {
            return;
        };
        let devices: BTreeMap<String, GpuBaselineSnapshot> = self
            .baselines
            .iter()
            .map(|(k, v)| (k.as_str().to_string(), v.clone()))
            .collect();
        write_baseline_lockfile_atomic(path, &devices);
    }

    fn remove_baseline_file(&self) {
        if let Some(ref path) = self.baseline_file {
            let _ = fs::remove_file(path);
        }
    }
}

fn write_baseline_lockfile_atomic(path: &Path, devices: &BTreeMap<String, GpuBaselineSnapshot>) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let lockfile = BaselineLockfile {
        schema_version: 1,
        devices: devices.clone(),
    };
    let Ok(bytes) = serde_json::to_vec_pretty(&lockfile) else {
        return;
    };
    let rand_suffix: u64 = rand::random();
    let tmp = path.with_extension(format!(
        "json.tmp.{}.{rand_suffix:016x}",
        std::process::id()
    ));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    if let Ok(mut f) = opts.open(&tmp) {
        let write_ok = f.write_all(&bytes).is_ok() && f.sync_all().is_ok();
        drop(f);
        if !write_ok || fs::rename(&tmp, path).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    }
}

impl Drop for OcController {
    fn drop(&mut self) {
        if !self.baselines.is_empty() {
            let _ = self.rollback_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingBackend {
        rollbacks: Arc<AtomicUsize>,
    }

    impl OcBackend for CountingBackend {
        fn query_device_pin(&self, pci: &PciBusId) -> Result<DevicePin, OcError> {
            Ok(DevicePin {
                pci_bus_id: pci.clone(),
                uuid: Some("GPU-TEST".into()),
            })
        }

        fn capture_baseline(&self, pin: &DevicePin) -> Result<GpuBaselineSnapshot, OcError> {
            Ok(GpuBaselineSnapshot {
                pin: pin.clone(),
                vendor: DeviceVendor::Nvidia,
                amd: None,
                nvml: None,
                adl2: None,
                nvapi: None,
            })
        }

        fn apply_oc(
            &self,
            _pin: &DevicePin,
            _baseline: &GpuBaselineSnapshot,
            _spec: &GpuOcSpec,
        ) -> Result<OcApplyResult, OcError> {
            Ok(OcApplyResult {
                status: OcApplyStatus::Applied,
                ..Default::default()
            })
        }

        fn set_fan_duty(&self, _pin: &DevicePin, _duty_pct: u8) -> Result<(), OcError> {
            Ok(())
        }

        fn rollback_device(&self, _baseline: &GpuBaselineSnapshot) -> Result<(), OcError> {
            self.rollbacks.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[test]
    fn no_reset_on_exit_skips_only_clean_exit_and_always_rolls_back_faults() {
        let rollbacks = Arc::new(AtomicUsize::new(0));
        let backend = Arc::new(CountingBackend {
            rollbacks: Arc::clone(&rollbacks),
        });
        let pin = DevicePin {
            pci_bus_id: PciBusId::parse("0000:01:00.0").unwrap(),
            uuid: Some("GPU-TEST".into()),
        };
        let spec = GpuOcSpec::default();

        // Clean exit with no_reset_on_exit=true skips rollback (even across Drop).
        {
            let mut ctrl = OcController::new(Arc::clone(&backend) as Arc<dyn OcBackend>);
            ctrl.set_no_reset_on_exit(true);
            ctrl.apply_pinned(&pin, &spec).unwrap();
            let res = ctrl.rollback_for_exit(true);
            assert!(res.is_empty());
        }
        assert_eq!(rollbacks.load(Ordering::SeqCst), 0);

        // Fault/thermal/watchdog exit (!clean_exit) ALWAYS rolls back even when no_reset_on_exit=true.
        {
            let mut ctrl = OcController::new(Arc::clone(&backend) as Arc<dyn OcBackend>);
            ctrl.set_no_reset_on_exit(true);
            ctrl.apply_pinned(&pin, &spec).unwrap();
            let res = ctrl.rollback_for_exit(false);
            assert_eq!(res.len(), 1);
        }
        assert_eq!(rollbacks.load(Ordering::SeqCst), 1);

        // Drop without clean exit call ALWAYS rolls back.
        {
            let mut ctrl = OcController::new(Arc::clone(&backend) as Arc<dyn OcBackend>);
            ctrl.set_no_reset_on_exit(true);
            ctrl.apply_pinned(&pin, &spec).unwrap();
        }
        assert_eq!(rollbacks.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn nvml_applied_domains_are_tracked_persisted_and_passed_to_rollback() {
        use std::sync::Mutex;

        struct RecordingNvmlBackend {
            rolled_back: Mutex<Vec<GpuBaselineSnapshot>>,
        }

        impl OcBackend for RecordingNvmlBackend {
            fn query_device_pin(&self, pci: &PciBusId) -> Result<DevicePin, OcError> {
                Ok(DevicePin {
                    pci_bus_id: pci.clone(),
                    uuid: Some("GPU-NVML-TEST".into()),
                })
            }

            fn capture_baseline(&self, pin: &DevicePin) -> Result<GpuBaselineSnapshot, OcError> {
                Ok(GpuBaselineSnapshot {
                    pin: pin.clone(),
                    vendor: DeviceVendor::Nvidia,
                    amd: None,
                    nvml: Some(NvmlBaseline {
                        pci_bus_id: pin.pci_bus_id.clone(),
                        power_limit_mw: Some(300_000),
                        gpu_locked_clocks_applied: false,
                        mem_locked_clocks_applied: false,
                        gpc_offset_applied: false,
                        mem_offset_applied: false,
                        fan_manual_applied: false,
                        num_fans: 2,
                    }),
                    adl2: None,
                    nvapi: None,
                })
            }

            fn apply_oc(
                &self,
                _pin: &DevicePin,
                _baseline: &GpuBaselineSnapshot,
                _spec: &GpuOcSpec,
            ) -> Result<OcApplyResult, OcError> {
                Ok(OcApplyResult {
                    status: OcApplyStatus::Applied,
                    ..Default::default()
                })
            }

            fn set_fan_duty(&self, _pin: &DevicePin, _duty_pct: u8) -> Result<(), OcError> {
                Ok(())
            }

            fn rollback_device(&self, baseline: &GpuBaselineSnapshot) -> Result<(), OcError> {
                self.rolled_back.lock().unwrap().push(baseline.clone());
                Ok(())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let backend = Arc::new(RecordingNvmlBackend {
            rolled_back: Mutex::new(Vec::new()),
        });
        let pin = DevicePin {
            pci_bus_id: PciBusId::parse("0000:01:00.0").unwrap(),
            uuid: Some("GPU-NVML-TEST".into()),
        };

        let mut ctrl = OcController::with_state_dir(
            Arc::clone(&backend) as Arc<dyn OcBackend>,
            dir.path(),
        );
        let spec = GpuOcSpec {
            lcore_mhz: Some(2100),
            lmem_mhz: Some(405),
            core_offset_mhz: Some(120),
            mem_offset_mhz: Some(-500),
            ..Default::default()
        };
        ctrl.apply_pinned(&pin, &spec).unwrap();
        ctrl.set_fan_duty_pinned(&pin, 65).unwrap();

        // Persisted oc-baseline.json must reflect all applied domains (0600 on Unix).
        let persisted_path = dir.path().join(OC_BASELINE_FILENAME);
        assert!(persisted_path.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&persisted_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Crash recovery from oc-baseline.json must see all applied flags set to true!
        let recovered = OcController::recover_from_state_dir(backend.as_ref(), dir.path()).unwrap();
        assert_eq!(recovered, 1);

        // Live rollback_all must also pass the updated flags.
        let res = ctrl.rollback_all();
        assert_eq!(res.len(), 1);

        let recorded = backend.rolled_back.lock().unwrap();
        assert_eq!(recorded.len(), 2);
        for snap in recorded.iter() {
            let nvml = snap.nvml.as_ref().expect("nvml baseline present");
            assert!(nvml.gpu_locked_clocks_applied);
            assert!(nvml.mem_locked_clocks_applied);
            assert!(nvml.gpc_offset_applied);
            assert!(nvml.mem_offset_applied);
            assert!(nvml.fan_manual_applied);
            assert_eq!(nvml.power_limit_mw, Some(300_000));
        }
    }

    #[test]
    fn verify_identity_fails_closed_when_actual_uuid_is_none() {
        use crate::oc::MockOcBackend;

        let pci = PciBusId::parse("0000:01:00.0").unwrap();
        let backend = Arc::new(MockOcBackend::with_devices([DevicePin {
            pci_bus_id: pci.clone(),
            uuid: None,
        }]));
        let mut ctrl = OcController::new(backend.clone());

        let expected = DevicePin {
            pci_bus_id: pci.clone(),
            uuid: Some("GPU-EXPECTED-UUID".into()),
        };
        let err = ctrl
            .apply_pinned(
                &expected,
                &GpuOcSpec {
                    lcore_mhz: Some(2100),
                    ..Default::default()
                },
            )
            .unwrap_err();
        assert!(matches!(
            err,
            OcError::IdentityMismatch {
                expected_uuid: Some(ref exp),
                actual_uuid: None,
                ..
            } if exp == "GPU-EXPECTED-UUID"
        ));

        let fan_err = ctrl.set_fan_duty_pinned(&expected, 60).unwrap_err();
        assert!(matches!(fan_err, OcError::IdentityMismatch { .. }));
        assert!(backend.applied.lock().unwrap().is_empty());
        assert!(backend.fan_updates.lock().unwrap().is_empty());
    }

    #[test]
    fn rollback_device_and_by_str_isolates_single_gpu_without_touching_sibling() {
        use crate::oc::MockOcBackend;

        let dir = tempfile::tempdir().unwrap();
        let pci0 = PciBusId::parse("0000:01:00.0").unwrap();
        let pci1 = PciBusId::parse("0000:09:00.0").unwrap();
        let pin0 = DevicePin {
            pci_bus_id: pci0.clone(),
            uuid: Some("GPU-0".into()),
        };
        let pin1 = DevicePin {
            pci_bus_id: pci1.clone(),
            uuid: Some("GPU-1".into()),
        };
        let backend = Arc::new(MockOcBackend::with_devices([pin0.clone(), pin1.clone()]));
        let mut ctrl = OcController::with_state_dir(backend.clone(), dir.path());

        let spec = GpuOcSpec {
            lcore_mhz: Some(2100),
            ..Default::default()
        };
        ctrl.apply_pinned(&pin0, &spec).unwrap();
        ctrl.apply_pinned(&pin1, &spec).unwrap();
        assert_eq!(ctrl.active_baseline_count(), 2);

        // Heartbeat on default backend succeeds cleanly.
        ctrl.heartbeat().unwrap();

        // Roll back only GPU 0 via string PCI; GPU 1 must remain active and persisted.
        ctrl.rollback_device_by_str("01:00.0").unwrap();
        assert_eq!(*backend.rolled_back.lock().unwrap(), vec![pci0.clone()]);
        assert_eq!(ctrl.active_baseline_count(), 1);
        assert!(ctrl.baseline(&pci0).is_none());
        assert!(ctrl.baseline(&pci1).is_some());
        assert!(dir.path().join(OC_BASELINE_FILENAME).exists());

        // Invalid PCI string returns Validation error without touching GPU 1.
        assert!(matches!(
            ctrl.rollback_device_by_str("not-a-pci"),
            Err(OcError::Validation(_))
        ));
        assert_eq!(ctrl.active_baseline_count(), 1);

        // Rolling back the last GPU removes the baseline file cleanly.
        ctrl.rollback_device(&pci1).unwrap();
        assert_eq!(*backend.rolled_back.lock().unwrap(), vec![pci0, pci1]);
        assert_eq!(ctrl.active_baseline_count(), 0);
        assert!(!dir.path().join(OC_BASELINE_FILENAME).exists());
    }

    #[test]
    fn skipped_noop_and_first_error_do_not_retain_or_persist_baseline_nor_overmark_domains() {
        use std::sync::Mutex;

        struct ScriptedNvmlBackend {
            next_result: Mutex<Result<OcApplyResult, OcError>>,
            rolled_back: Mutex<Vec<GpuBaselineSnapshot>>,
            fail_rollback: Mutex<bool>,
        }

        impl OcBackend for ScriptedNvmlBackend {
            fn query_device_pin(&self, pci: &PciBusId) -> Result<DevicePin, OcError> {
                Ok(DevicePin {
                    pci_bus_id: pci.clone(),
                    uuid: Some("GPU-SCRIPT".into()),
                })
            }

            fn capture_baseline(&self, pin: &DevicePin) -> Result<GpuBaselineSnapshot, OcError> {
                Ok(GpuBaselineSnapshot {
                    pin: pin.clone(),
                    vendor: DeviceVendor::Nvidia,
                    amd: None,
                    nvml: Some(NvmlBaseline {
                        pci_bus_id: pin.pci_bus_id.clone(),
                        power_limit_mw: Some(300_000),
                        gpu_locked_clocks_applied: false,
                        mem_locked_clocks_applied: false,
                        gpc_offset_applied: false,
                        mem_offset_applied: false,
                        fan_manual_applied: false,
                        num_fans: 2,
                    }),
                    adl2: None,
                    nvapi: None,
                })
            }

            fn apply_oc(
                &self,
                _pin: &DevicePin,
                _baseline: &GpuBaselineSnapshot,
                _spec: &GpuOcSpec,
            ) -> Result<OcApplyResult, OcError> {
                self.next_result.lock().unwrap().clone()
            }

            fn set_fan_duty(&self, _pin: &DevicePin, _duty_pct: u8) -> Result<(), OcError> {
                Ok(())
            }

            fn rollback_device(&self, baseline: &GpuBaselineSnapshot) -> Result<(), OcError> {
                if *self.fail_rollback.lock().unwrap() {
                    return Err(OcError::Backend("simulated rollback failure".into()));
                }
                self.rolled_back.lock().unwrap().push(baseline.clone());
                Ok(())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let pin = DevicePin {
            pci_bus_id: PciBusId::parse("0000:01:00.0").unwrap(),
            uuid: Some("GPU-SCRIPT".into()),
        };
        let backend = Arc::new(ScriptedNvmlBackend {
            next_result: Mutex::new(Ok(OcApplyResult {
                status: OcApplyStatus::SkippedUnprivileged,
                ..Default::default()
            })),
            rolled_back: Mutex::new(Vec::new()),
            fail_rollback: Mutex::new(false),
        });

        let mut ctrl = OcController::with_state_dir(
            Arc::clone(&backend) as Arc<dyn OcBackend>,
            dir.path(),
        );
        let spec = GpuOcSpec {
            lcore_mhz: Some(2100),
            lmem_mhz: Some(405),
            core_offset_mhz: Some(120),
            ..Default::default()
        };

        // SkippedUnprivileged, SkippedUnsupported, NoOp must NOT retain or persist baselines!
        for status in [
            OcApplyStatus::SkippedUnprivileged,
            OcApplyStatus::SkippedUnsupported,
            OcApplyStatus::NoOp,
        ] {
            *backend.next_result.lock().unwrap() = Ok(OcApplyResult {
                status,
                ..Default::default()
            });
            let res = ctrl.apply_pinned(&pin, &spec).unwrap();
            assert_eq!(res.status, status);
            assert_eq!(ctrl.active_baseline_count(), 0);
            assert!(!dir.path().join(OC_BASELINE_FILENAME).exists());
        }

        // First-apply Err must NOT retain baseline or invoke over-marked rollback!
        *backend.next_result.lock().unwrap() = Err(OcError::Backend("driver fail".into()));
        assert!(ctrl.apply_pinned(&pin, &spec).is_err());
        assert_eq!(ctrl.active_baseline_count(), 0);
        assert!(!dir.path().join(OC_BASELINE_FILENAME).exists());
        assert!(backend.rolled_back.lock().unwrap().is_empty());

        // Apply only lcore_mhz (applied_domains marks ONLY gpu_locked_clocks), then fail on a
        // second call requesting mem_offset + fan: rollback must ONLY mark gpu_locked_clocks!
        *backend.next_result.lock().unwrap() = Ok(OcApplyResult {
            status: OcApplyStatus::Applied,
            applied_domains: Some(crate::oc::AppliedOcDomains {
                gpu_locked_clocks: true,
                ..Default::default()
            }),
            ..Default::default()
        });
        ctrl.apply_pinned(
            &pin,
            &GpuOcSpec {
                lcore_mhz: Some(2100),
                core_offset_mhz: Some(100), // backend didn't actually apply this
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ctrl.active_baseline_count(), 1);
        assert!(dir.path().join(OC_BASELINE_FILENAME).exists());

        *backend.next_result.lock().unwrap() = Err(OcError::Backend("second apply failed".into()));
        let second_spec = GpuOcSpec {
            mem_offset_mhz: Some(-500),
            fan_pct: Some(70),
            ..Default::default()
        };
        assert!(ctrl.apply_pinned(&pin, &second_spec).is_err());
        let rbs = backend.rolled_back.lock().unwrap();
        assert_eq!(rbs.len(), 1);
        let nv = rbs[0].nvml.as_ref().unwrap();
        assert!(nv.gpu_locked_clocks_applied);
        assert!(!nv.gpc_offset_applied);
        assert!(!nv.mem_offset_applied);
        assert!(!nv.fan_manual_applied);
        assert_eq!(ctrl.active_baseline_count(), 0);
        assert!(!dir.path().join(OC_BASELINE_FILENAME).exists());
        drop(rbs);

        // If rollback fails during recover_from_state_dir, baseline file MUST NOT be removed!
        *backend.next_result.lock().unwrap() = Ok(OcApplyResult {
            status: OcApplyStatus::Applied,
            applied_domains: Some(crate::oc::AppliedOcDomains {
                gpu_locked_clocks: true,
                ..Default::default()
            }),
            ..Default::default()
        });
        ctrl.apply_pinned(&pin, &GpuOcSpec { lcore_mhz: Some(2100), ..Default::default() })
            .unwrap();
        std::mem::forget(ctrl);

        *backend.fail_rollback.lock().unwrap() = true;
        assert!(OcController::recover_from_state_dir(backend.as_ref(), dir.path()).is_err());
        assert!(
            dir.path().join(OC_BASELINE_FILENAME).exists(),
            "baseline file must stay on disk when hardware rollback fails"
        );

        *backend.fail_rollback.lock().unwrap() = false;
        let restored = OcController::recover_from_state_dir(backend.as_ref(), dir.path()).unwrap();
        assert_eq!(restored, 1);
        assert!(!dir.path().join(OC_BASELINE_FILENAME).exists());
    }
}
