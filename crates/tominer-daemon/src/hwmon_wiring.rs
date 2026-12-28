//! Shared `tominer-hwmon` wiring for both shared-worker and `--isolate-gpus` broker modes:
//! - Unprivileged `GpuSensorSampler` (`2 s` cadence, strict `null` on missing sensors)
//! - `10 s` `SafetyLoop` (`PauseReason::Thermal` & `PauseReason::Schedule`, closed-loop fan)
//! - `PresetCatalog` + `--oc-dry-run` table + opt-in `OcController` with guaranteed `rollback_all()`

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::time::Duration;

use arc_swap::ArcSwap;
use tominer_api::{ControlError, OcApplyResponse};
use tominer_core::config::{
    ConfigSource, OverlayFanSetting, OverlayGpuOc, PowerLimit, ResolvedConfig, ResolvedGpuOverride,
};
use tominer_core::exit_codes::EXIT_OK;
use tominer_core::pause_mask::RigPauseTable;
use tominer_core::schedule::GpuSchedule;
use tominer_core::types::{GpuRuntimeSnapshot, PciBusId, RigRuntimeSnapshot};
use tominer_hwmon::{
    format_dry_run_table, resolve_oc_plans, static_fan_duty, DevicePin,
    EmergencyShutdownTrigger, FanCommand, FanCommandReason, GpuOcSpec, GpuSafetyPolicy,
    GpuSensorSampler, GpuTelemetrySnapshot,
    InProcessOcBackend, InProcessOcConfig, OcApplyStatus, OcBackend, OcController, OcProfileSpec,
    PresetCatalog, PresetTargetDevice, ResolvedGpuOcPlan, RigSensorSnapshot, SafetyLoop,
    SafetyTickOutcome, SamplerConfig, TunedProfileToml, DEFAULT_FAN_MAX_PCT, DEFAULT_FAN_MIN_PCT,
    FAN_DEADBAND_C, FAN_SLEW_STEP_PCT, OC_BASELINE_FILENAME, SAMPLER_POLL_INTERVAL,
};
#[cfg(any(unix, windows))]
use tominer_hwmon::OcHelperClient;
use tominer_stratum::PoolManagerHandle;

/// Starts the unprivileged `GpuSensorSampler` (`2 s` cadence, or disabled if `--gpu-sensors-disable`).
pub fn start_sensor_sampler(
    cfg: &ResolvedConfig,
    pcis: &[PciBusId],
) -> std::io::Result<GpuSensorSampler> {
    let sampler_cfg = SamplerConfig {
        disabled: cfg.gpu_sensors_disable,
        disable_amd: cfg.disable_gpu_amd,
        disable_nvidia: cfg.disable_gpu_nvidia,
        target_pcis: pcis.to_vec(),
        drm_sysfs_root: None,
        poll_interval: SAMPLER_POLL_INTERVAL,
    };
    GpuSensorSampler::start(sampler_cfg)
}

/// Syncs `RigSensorSnapshot` into `RigRuntimeSnapshot`, preserving strict `null` for missing sensors.
pub fn sync_sensors_into_snapshot(
    snapshot: &Arc<ArcSwap<RigRuntimeSnapshot>>,
    sensor_snap: &RigSensorSnapshot,
) {
    snapshot.rcu(|cur| {
        let mut next = (**cur).clone();
        let mut total_power_w = 0.0_f64;
        let mut any_power = false;

        for gpu in &mut next.gpus {
            let sensors = sensor_snap
                .get_by_pci(gpu.pci_bus_id.as_str())
                .map(GpuTelemetrySnapshot::to_core_sensors)
                .unwrap_or_default();

            gpu.hashrate_per_watt = sensors
                .power_w
                .filter(|&w| w.is_finite() && w > 0.0)
                .map(|w| gpu.hashrate / w);

            if let Some(w) = sensors.power_w.filter(|&w| w.is_finite() && w >= 0.0) {
                total_power_w += w;
                any_power = true;
            }
            gpu.sensors = sensors;
        }

        next.power_w = any_power.then_some(total_power_w);
        next.hashrate_per_watt = next
            .power_w
            .filter(|&w| w.is_finite() && w > 0.0)
            .map(|w| next.hashrate / w);
        next
    });
}

/// Resolves per-GPU OC plans from `PresetCatalog`, CLI/config overrides, `[[gpu]]` TOML overrides,
/// Tier-2 tuned profiles (`<state_dir>/tuned/*.toml`), and API overlay OC.
pub fn resolve_gpu_oc_plans(
    cfg: &ResolvedConfig,
    gpus: &[GpuRuntimeSnapshot],
) -> Result<(Vec<ResolvedGpuOcPlan>, BTreeMap<PciBusId, GpuOcSpec>), String> {
    let (catalog, _source) = PresetCatalog::load(cfg.oc_config.as_deref())
        .map_err(|e| format!("failed to load OC presets catalog: {e}"))?;

    let global_profile = match cfg.oc_profile.as_deref() {
        Some(raw) => Some(
            OcProfileSpec::parse(raw)
                .map_err(|e| format!("invalid --oc-profile '{raw}': {e}"))?,
        ),
        None => None,
    };

    let mut targets = Vec::with_capacity(gpus.len());
    for (idx, gpu) in gpus.iter().enumerate() {
        let gpu_ov = find_gpu_override(cfg, gpu.id, &gpu.pci_bus_id);
        let manual = build_manual_oc_spec(cfg, idx, gpu.id, &gpu.pci_bus_id);
        let tier2_tuned = load_tier2_tuned_profile(&cfg.state_dir, &gpu.pci_bus_id);
        let hw = GpuSensorSampler::query_hardware_info_once(&gpu.pci_bus_id);
        let pci_vendor_device = hw
            .pci_vendor_device
            .unwrap_or_else(|| read_pci_vendor_device_pair(&gpu.pci_bus_id));
        targets.push(PresetTargetDevice {
            gpu_id: gpu.id,
            pci_bus_id: gpu.pci_bus_id.clone(),
            vendor: gpu.vendor,
            arch_tag: gpu.arch.clone(),
            pci_vendor_device,
            manual_override: (manual.has_hardware_oc()
                || manual.fan_pct.is_some()
                || manual.fan_target_c.is_some())
            .then_some(manual),
            per_gpu_oc_profile: gpu_ov.and_then(|o| o.oc_profile.clone()),
            tier2_tuned,
        });
    }

    let plans = resolve_oc_plans(&targets, &catalog, global_profile.as_ref())
        .map_err(|e| format!("failed to resolve OC plans: {e}"))?;

    let mut spec_map = BTreeMap::new();
    for plan in &plans {
        spec_map.insert(plan.pci_bus_id.clone(), plan.spec.clone());
    }

    Ok((plans, spec_map))
}

fn is_cli_sourced(cfg: &ResolvedConfig, field: &str) -> bool {
    cfg.provenance.get(field) == Some(ConfigSource::Cli)
}

/// Builds `GpuSafetyPolicy` entries for each active GPU, merging global CLI/TOML settings,
/// per-GPU `[[gpu]]` TOML overrides, resolved `presets.toml`/Tier-2 OC fan settings,
/// `config.overlay.json` fan settings, and queried hardware fan counts while preserving
/// strict `CLI > overlay > config.toml > TOMINER_* > defaults` precedence.
pub fn build_safety_policies(
    cfg: &ResolvedConfig,
    gpus: &[GpuRuntimeSnapshot],
    specs: &BTreeMap<PciBusId, GpuOcSpec>,
) -> Vec<GpuSafetyPolicy> {
    gpus.iter()
        .enumerate()
        .map(|(idx, gpu)| {
            let gpu_ov = find_gpu_override(cfg, gpu.id, &gpu.pci_bus_id);
            let spec = specs.get(&gpu.pci_bus_id);
            let has_core_oc = spec.is_some_and(GpuOcSpec::has_core_oc);

            let mut fan_pct = cfg
                .gpu_fan
                .as_ref()
                .and_then(|s| s.get_for_index(idx).copied());
            let mut fan_target_c = cfg
                .gpu_fan_target
                .as_ref()
                .and_then(|s| s.get_for_index(idx).copied());
            let mut fan_min_pct = cfg
                .gpu_fan_min
                .get_for_index(idx)
                .copied()
                .unwrap_or(DEFAULT_FAN_MIN_PCT);
            let mut fan_max_pct = cfg
                .gpu_fan_max
                .get_for_index(idx)
                .copied()
                .unwrap_or(DEFAULT_FAN_MAX_PCT);
            let mut temp_stop_c = cfg
                .gpu_temp_stop
                .as_ref()
                .and_then(|s| s.get_for_index(idx).copied());
            let mut temp_start_c = cfg
                .gpu_temp_start
                .as_ref()
                .and_then(|s| s.get_for_index(idx).copied());
            let mut schedule = cfg
                .schedule
                .get_for_index(idx)
                .cloned()
                .unwrap_or_else(GpuSchedule::always_active);

            let fan_pct_cli = fan_pct.is_some() && is_cli_sourced(cfg, "gpu_fan");
            let fan_target_cli = fan_target_c.is_some() && is_cli_sourced(cfg, "gpu_fan_target");
            let fan_mode_cli = fan_pct_cli || fan_target_cli;
            let fan_min_cli =
                cfg.gpu_fan_min.get_for_index(idx).is_some() && is_cli_sourced(cfg, "gpu_fan_min");
            let fan_max_cli =
                cfg.gpu_fan_max.get_for_index(idx).is_some() && is_cli_sourced(cfg, "gpu_fan_max");
            let temp_stop_cli = temp_stop_c.is_some() && is_cli_sourced(cfg, "gpu_temp_stop");
            let temp_start_cli = temp_start_c.is_some() && is_cli_sourced(cfg, "gpu_temp_start");
            let schedule_cli =
                cfg.schedule.get_for_index(idx).is_some() && is_cli_sourced(cfg, "schedule");

            if let Some(ov) = gpu_ov {
                if !fan_mode_cli {
                    if let Some(v) = ov.fan_pct {
                        fan_pct = Some(v);
                        fan_target_c = None;
                    }
                    if let Some(v) = ov.fan_target_c {
                        fan_target_c = Some(v);
                        if ov.fan_pct.is_none() {
                            fan_pct = None;
                        }
                    }
                }
                if !fan_min_cli {
                    if let Some(v) = ov.fan_min_pct {
                        fan_min_pct = v;
                    }
                }
                if !fan_max_cli {
                    if let Some(v) = ov.fan_max_pct {
                        fan_max_pct = v;
                    }
                }
                if !temp_stop_cli {
                    if let Some(v) = ov.temp_stop_c {
                        temp_stop_c = Some(v);
                    }
                }
                if !temp_start_cli {
                    if let Some(v) = ov.temp_start_c {
                        temp_start_c = Some(v);
                    }
                }
                if !schedule_cli {
                    if let Some(ref s) = ov.schedule {
                        schedule = s.clone();
                    }
                }
            }

            // Propagate fan target / static fan from resolved OC plan (`presets.toml`, Tier-2 tuned,
            // or merged manual spec) when no explicit fan control was configured above.
            if let Some(sp) = spec {
                if fan_pct.is_none() && fan_target_c.is_none() {
                    if let Some(pct) = sp.fan_pct {
                        fan_pct = Some(pct);
                    } else if let Some(tc) = sp.fan_target_c {
                        fan_target_c = Some(tc);
                    }
                }
            }

            // Apply runtime API overlay fan settings (`Fixed` or `Auto { target_c, min_pct, max_pct }`)
            // unless overridden by higher-precedence CLI flags.
            if let Some(ov_fan) = cfg
                .active_overlay_oc
                .as_ref()
                .and_then(|m| m.get(gpu.pci_bus_id.as_str()))
                .and_then(|o| o.fan.as_ref())
            {
                match ov_fan {
                    OverlayFanSetting::Fixed(pct) => {
                        if !fan_mode_cli {
                            fan_pct = Some(*pct);
                            fan_target_c = None;
                        }
                    }
                    OverlayFanSetting::Auto {
                        target_c,
                        min_pct,
                        max_pct,
                    } => {
                        if !fan_mode_cli {
                            fan_pct = None;
                            if let Some(tc) = target_c {
                                fan_target_c = Some(*tc);
                            }
                        }
                        if !fan_min_cli {
                            if let Some(lo) = min_pct {
                                fan_min_pct = *lo;
                            }
                        }
                        if !fan_max_cli {
                            if let Some(hi) = max_pct {
                                fan_max_pct = *hi;
                            }
                        }
                    }
                }
            }

            let hw = GpuSensorSampler::query_hardware_info_once(&gpu.pci_bus_id);
            let num_fans = hw
                .num_fans
                .map(|n| n.min(u8::MAX as u32) as u8)
                .unwrap_or(2);

            GpuSafetyPolicy {
                gpu_id: gpu.id,
                pci_bus_id: gpu.pci_bus_id.clone(),
                retired: false,
                fan_pct,
                fan_target_c,
                fan_min_pct,
                fan_max_pct,
                num_fans,
                temp_stop_c,
                temp_start_c,
                strict_thermals: cfg.strict_thermals,
                shutdown_temperature_c: cfg.shutdown_temperature_c,
                schedule,
                timezone: cfg.timezone,
                core_delay_secs: cfg.gpu_core_delay_secs,
                has_core_oc,
            }
        })
        .collect()
}

/// Live runtime fan override propagated from `/control/oc` mutations and resets into
/// [`ManagedSafetyLoop`] so closed-loop auto-fan takes immediate effect and fixed-fan duties
/// are never overwritten by the next `10 s` safety tick.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveFanOverride {
    Fixed {
        duty_pct: u8,
        current_duty: Option<u8>,
    },
    Auto {
        target_c: u8,
        min_pct: u8,
        max_pct: u8,
        current_duty: Option<u8>,
        miner_owns_manual_fan: bool,
        warned_degraded: bool,
    },
    ResetToHardwareAuto,
}

/// Wrapper around [`SafetyLoop`] synchronizing live `/control/oc` fixed/auto fan mutations and
/// resets without blocking hardware I/O.
pub struct ManagedSafetyLoop {
    inner: SafetyLoop,
    base_policies: BTreeMap<PciBusId, GpuSafetyPolicy>,
    fan_overrides: Arc<Mutex<BTreeMap<PciBusId, LiveFanOverride>>>,
}

impl ManagedSafetyLoop {
    pub fn new(
        inner: SafetyLoop,
        policies: Vec<GpuSafetyPolicy>,
    ) -> Self {
        let base_policies = policies
            .into_iter()
            .map(|p| (p.pci_bus_id.clone(), p))
            .collect();
        Self {
            inner,
            base_policies,
            fan_overrides: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    pub fn fan_overrides_handle(&self) -> Arc<Mutex<BTreeMap<PciBusId, LiveFanOverride>>> {
        Arc::clone(&self.fan_overrides)
    }

    pub fn base_fan_defaults(&self) -> BTreeMap<PciBusId, (Option<u8>, u8, u8)> {
        self.base_policies
            .iter()
            .map(|(pci, p)| (pci.clone(), (p.fan_target_c, p.fan_min_pct, p.fan_max_pct)))
            .collect()
    }

    pub fn set_gpu_retired(&mut self, pci: &PciBusId, retired: bool) {
        self.inner.set_gpu_retired(pci, retired);
        if let Some(p) = self.base_policies.get_mut(pci) {
            p.retired = retired;
        }
    }

    /// Evaluates one `10 s` safety, schedule, thermal, and fan tick, reconciling any live
    /// `/control/oc` fan overrides against the underlying [`SafetyLoop`].
    pub fn tick(
        &mut self,
        now_unix_secs: i64,
        snapshot: &RigSensorSnapshot,
    ) -> SafetyTickOutcome {
        let mut outcome = self.inner.tick(now_unix_secs, snapshot);

        let Ok(mut overrides) = self.fan_overrides.lock() else {
            return outcome;
        };
        if overrides.is_empty() {
            return outcome;
        }

        // Suppress stale startup fan commands for any GPU governed by a live `/control/oc` override.
        outcome
            .fan_commands
            .retain(|cmd| !overrides.contains_key(&cmd.pci_bus_id));

        for (pci, ov) in overrides.iter_mut() {
            let Some(base) = self.base_policies.get(pci) else {
                continue;
            };
            if base.retired || base.num_fans == 0 {
                continue;
            }
            match ov {
                LiveFanOverride::Fixed {
                    duty_pct,
                    current_duty,
                } => {
                    let temp_c = snapshot
                        .get_by_pci(pci.as_str())
                        .and_then(|g| g.temperature_c);
                    let duty = static_fan_duty(*duty_pct, temp_c, *current_duty);
                    if *current_duty != Some(duty) {
                        *current_duty = Some(duty);
                        outcome.fan_commands.push(FanCommand {
                            gpu_id: base.gpu_id,
                            pci_bus_id: pci.clone(),
                            duty_pct: duty,
                            reason: FanCommandReason::StaticPin,
                        });
                    }
                }
                LiveFanOverride::Auto {
                    target_c,
                    min_pct,
                    max_pct,
                    current_duty,
                    miner_owns_manual_fan,
                    warned_degraded,
                } => {
                    let gpu_snap = snapshot.get_by_pci(pci.as_str());
                    let temp_c = gpu_snap.and_then(|g| g.temperature_c);
                    let lo = (*min_pct).min(100);
                    let hi = (*max_pct).min(100).max(lo);

                    if let Some(t) = temp_c {
                        *warned_degraded = false;
                        let cur = current_duty.unwrap_or_else(|| {
                            gpu_snap
                                .and_then(|g| g.fan_pct)
                                .unwrap_or(lo.max(50))
                                .clamp(lo, hi)
                        });
                        let target_f = f32::from(*target_c);
                        let next = if t > target_f + FAN_DEADBAND_C {
                            cur.saturating_add(FAN_SLEW_STEP_PCT).min(hi)
                        } else if t < target_f - FAN_DEADBAND_C {
                            cur.saturating_sub(FAN_SLEW_STEP_PCT).max(lo)
                        } else {
                            cur
                        };
                        if *current_duty != Some(next) || !*miner_owns_manual_fan {
                            *current_duty = Some(next);
                            *miner_owns_manual_fan = true;
                            outcome.fan_commands.push(FanCommand {
                                gpu_id: base.gpu_id,
                                pci_bus_id: pci.clone(),
                                duty_pct: next,
                                reason: FanCommandReason::ClosedLoopStep,
                            });
                        }
                    } else if *miner_owns_manual_fan {
                        if !*warned_degraded {
                            tracing::warn!(
                                "GPU {}: live auto-fan degraded (temp unavailable) — holding safe duty {}%",
                                base.gpu_id,
                                hi
                            );
                            *warned_degraded = true;
                        }
                        if *current_duty != Some(hi) {
                            *current_duty = Some(hi);
                            outcome.fan_commands.push(FanCommand {
                                gpu_id: base.gpu_id,
                                pci_bus_id: pci.clone(),
                                duty_pct: hi,
                                reason: FanCommandReason::SensorLossSafeHold,
                            });
                        }
                    }
                }
                LiveFanOverride::ResetToHardwareAuto => {}
            }
        }

        outcome
    }
}

/// Constructs and validates the `10 s` [`ManagedSafetyLoop`].
pub fn init_safety_loop(
    cfg: &ResolvedConfig,
    gpus: &[GpuRuntimeSnapshot],
    specs: &BTreeMap<PciBusId, GpuOcSpec>,
    pause_table: Arc<RigPauseTable>,
    initial_sensors: Option<&RigSensorSnapshot>,
) -> Result<ManagedSafetyLoop, String> {
    let policies = build_safety_policies(cfg, gpus, specs);
    let mut safety = SafetyLoop::new(pause_table, policies.clone())
        .map_err(|e| format!("invalid thermal/fan/schedule policy: {e}"))?;
    safety
        .validate_startup(initial_sensors)
        .map_err(|e| format!("safety startup check failed: {e}"))?;
    Ok(ManagedSafetyLoop::new(safety, policies))
}

/// Active OC controller + device pins for applying initial/delayed OC, fan commands, and rollback.
pub struct ActiveOcManager {
    controller: OcController,
    pins: BTreeMap<PciBusId, DevicePin>,
    specs: BTreeMap<PciBusId, GpuOcSpec>,
    fan_overrides: Arc<Mutex<BTreeMap<PciBusId, LiveFanOverride>>>,
    base_fan_defaults: BTreeMap<PciBusId, (Option<u8>, u8, u8)>,
    dry_run: bool,
    applied_any: bool,
}

impl ActiveOcManager {
    /// Initializes OC state: if `--oc-dry-run` is set, prints the dry-run table and
    /// performs ZERO hardware writes.
    pub fn initialize(
        cfg: &ResolvedConfig,
        gpus: &[GpuRuntimeSnapshot],
        plans: &[ResolvedGpuOcPlan],
        specs: BTreeMap<PciBusId, GpuOcSpec>,
        no_internal_nvml: bool,
    ) -> Result<Option<Self>, String> {
        if cfg.oc_dry_run {
            let table = format_dry_run_table(plans);
            eprintln!("{table}");
            tracing::info!("--oc-dry-run enabled: skipping all hardware OC/fan writes");
            return Ok(None);
        }

        let needs_fan = cfg.gpu_fan.is_some()
            || cfg.gpu_fan_target.is_some()
            || specs
                .values()
                .any(|s| s.fan_pct.is_some() || s.fan_target_c.is_some())
            || cfg
                .gpu_overrides
                .iter()
                .any(|o| o.fan_pct.is_some() || o.fan_target_c.is_some())
            || cfg
                .active_overlay_oc
                .as_ref()
                .is_some_and(|m| m.values().any(|o| o.fan.is_some()));
        let needs_oc = specs.values().any(GpuOcSpec::has_hardware_oc);
        let needs_live_api = cfg.api_control.oc;
        // A leftover baseline means the last run died before restoring clocks/fans.
        let needs_recovery =
            cfg.gpu_reset_oc || cfg.state_dir.join(OC_BASELINE_FILENAME).is_file();
        if !needs_fan && !needs_oc && !needs_live_api && !needs_recovery && cfg.oc_helper_socket.is_none()
        {
            return Ok(None);
        }

        let mut pins = BTreeMap::new();
        let mut pin_vec = Vec::with_capacity(gpus.len());
        for gpu in gpus {
            let hw = GpuSensorSampler::query_hardware_info_once(&gpu.pci_bus_id);
            let pin = DevicePin {
                pci_bus_id: gpu.pci_bus_id.clone(),
                uuid: hw.uuid,
            };
            pins.insert(gpu.pci_bus_id.clone(), pin.clone());
            pin_vec.push(pin);
        }

        let backend: Arc<dyn OcBackend> = match cfg.oc_helper_socket.as_deref() {
            Some(sock) => {
                #[cfg(any(unix, windows))]
                {
                    Arc::new(
                        OcHelperClient::connect(sock, pin_vec)
                            .map_err(|e| format!("failed to connect to oc-helper: {e}"))?,
                    )
                }
                #[cfg(not(any(unix, windows)))]
                {
                    let _ = (sock, pin_vec);
                    Arc::new(InProcessOcBackend::open_with_options(
                        InProcessOcConfig {
                            no_internal_nvml,
                            drm_sysfs_root: None,
                        },
                        cfg.force_mclock_810,
                    ))
                }
            }
            None => Arc::new(InProcessOcBackend::open_with_options(
                InProcessOcConfig {
                    no_internal_nvml,
                    drm_sysfs_root: None,
                },
                cfg.force_mclock_810,
            )),
        };

        if needs_recovery {
            match OcController::recover_from_state_dir(backend.as_ref(), &cfg.state_dir) {
                Ok(restored) if restored > 0 => {
                    tracing::info!(
                        restored,
                        state_dir = %cfg.state_dir.display(),
                        "restored clocks/fans left over from a previous run"
                    );
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        state_dir = %cfg.state_dir.display(),
                        "failed to recover stale OC baselines on startup"
                    );
                }
            }
            if !needs_fan && !needs_oc && !needs_live_api && cfg.oc_helper_socket.is_none() {
                return Ok(None);
            }
        }

        let mut controller = OcController::with_state_dir(backend, &cfg.state_dir);
        controller.set_no_reset_on_exit(cfg.no_reset_on_exit);
        let mut applied_any = false;

        for (pci, spec) in &specs {
            let initial_spec = if cfg.gpu_core_delay_secs > 0 && spec.has_core_oc() {
                spec.without_core_oc()
            } else {
                spec.clone()
            };
            if !initial_spec.has_hardware_oc() {
                continue;
            }
            if let Some(pin) = pins.get(pci) {
                match controller.apply_pinned(pin, &initial_spec) {
                    Ok(res) if res.status == OcApplyStatus::Applied => applied_any = true,
                    Ok(_) => {}
                    Err(err) => {
                        tracing::warn!(pci = %pci, error = %err, "failed to apply initial OC");
                    }
                }
            }
        }

        Ok(Some(Self {
            controller,
            pins,
            specs,
            fan_overrides: Arc::new(Mutex::new(BTreeMap::new())),
            base_fan_defaults: BTreeMap::new(),
            dry_run: false,
            applied_any,
        }))
    }

    /// Attaches the live [`ManagedSafetyLoop`] fan-override store so `/control/oc` mutations and
    /// resets propagate immediately into the `10 s` safety loop.
    pub fn attach_safety_loop(&mut self, safety: &ManagedSafetyLoop) {
        self.fan_overrides = safety.fan_overrides_handle();
        self.base_fan_defaults = safety.base_fan_defaults();
    }

    /// Sends a keepalive heartbeat to the OC backend (required `<= 5 s` when connected to
    /// `tominer-oc-helper` so the helper's `10 s` dead-man watchdog does not trip).
    pub fn heartbeat(&self) {
        if self.dry_run {
            return;
        }
        if let Err(err) = self.controller.heartbeat() {
            tracing::warn!(error = %err, "OC backend heartbeat failed");
        }
    }

    /// Rolls back a single GPU by PCI bus ID (used on single-GPU fault/freeze in `--isolate-gpus`).
    pub fn rollback_device(&mut self, pci_bus_id: &str) {
        if self.dry_run {
            return;
        }
        if let Err(err) = self.controller.rollback_device_by_str(pci_bus_id) {
            tracing::warn!(pci = pci_bus_id, error = %err, "per-GPU OC rollback failed");
        }
    }

    /// Re-applies the configured per-GPU OC (and static fan duty, if any) after an isolated
    /// worker respawns and reports `WorkerReady` following single-GPU fault/freeze recovery.
    pub fn reapply_device(&mut self, pci: &PciBusId, include_core: bool) {
        if self.dry_run {
            return;
        }
        let Some(pin) = self.pins.get(pci).cloned() else {
            return;
        };
        let Some(spec) = self.specs.get(pci).cloned() else {
            return;
        };
        let eff_spec = if include_core || !spec.has_core_oc() {
            spec.clone()
        } else {
            spec.without_core_oc()
        };
        if eff_spec.has_hardware_oc() {
            match self.controller.apply_pinned(&pin, &eff_spec) {
                Ok(res) if res.status == OcApplyStatus::Applied => {
                    self.applied_any = true;
                    tracing::info!(pci = %pci, include_core, "re-applied per-GPU OC after isolated respawn");
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(pci = %pci, error = %err, "failed to re-apply per-GPU OC after respawn");
                }
            }
        } else if let Some(duty_pct) = eff_spec.fan_pct.filter(|_| eff_spec.fan_target_c.is_none()) {
            match self.controller.set_fan_duty_pinned(&pin, duty_pct) {
                Ok(()) => {
                    self.applied_any = true;
                    tracing::info!(pci = %pci, duty_pct, "re-applied static fan duty after isolated respawn");
                }
                Err(err) => {
                    tracing::warn!(pci = %pci, error = %err, "failed to re-apply static fan duty after respawn");
                }
            }
        }
    }

    /// Applies the delayed core OC patch for a single respawned GPU (`--gpu-core-delay`).
    pub fn apply_delayed_core_device(&mut self, pci: &PciBusId) {
        if self.dry_run {
            return;
        }
        if let (Some(pin), Some(spec)) = (self.pins.get(pci), self.specs.get(pci)) {
            let patch = spec.core_only_patch();
            if patch.has_core_oc() {
                match self.controller.apply_pinned(pin, &patch) {
                    Ok(res) if res.status == OcApplyStatus::Applied => {
                        self.applied_any = true;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        tracing::warn!(pci = %pci, error = %err, "failed to apply delayed core OC after respawn");
                    }
                }
            }
        }
    }

    /// Returns the currently resolved per-GPU OC settings keyed by GPU index for seeding
    /// `GET /control/oc`.
    pub fn initial_overlay_oc_map(&self, gpus: &[GpuRuntimeSnapshot]) -> BTreeMap<u32, OverlayGpuOc> {
        let mut out = BTreeMap::new();
        for gpu in gpus {
            if let Some(spec) = self.specs.get(&gpu.pci_bus_id) {
                if spec.has_hardware_oc() || spec.fan_pct.is_some() || spec.fan_target_c.is_some() {
                    out.insert(gpu.id, gpu_oc_spec_to_overlay(spec));
                }
            }
        }
        out
    }

    /// Live hardware handler for `POST`/`PUT`/`PATCH /control/oc`: applies validated OC/fan patches
    /// directly to pinned GPUs, updates [`ManagedSafetyLoop`] fan overrides atomically, and rolls
    /// back GPUs `0..k` if GPU `k` errors so hardware never drifts from overlay state.
    pub fn apply_api_oc(
        &mut self,
        entries: &[(u32, PciBusId, OverlayGpuOc)],
    ) -> Result<OcApplyResponse, ControlError> {
        if self.dry_run {
            return Ok(OcApplyResponse {
                applied: Vec::new(),
                skipped: entries.iter().map(|(id, _, _)| *id).collect(),
            });
        }

        // Validate every entry upfront before mutating any GPU hardware.
        let mut validated = Vec::with_capacity(entries.len());
        for (gpu_id, pci, ov) in entries {
            let spec = overlay_to_gpu_oc_spec(ov)?;
            validated.push((*gpu_id, pci.clone(), ov.clone(), spec));
        }

        struct AppliedJournalEntry {
            pci: PciBusId,
            pin: DevicePin,
            prev_spec: Option<GpuOcSpec>,
            prev_fan_override: Option<LiveFanOverride>,
            had_baseline_before: bool,
            mutated_hw: bool,
        }

        let prev_applied_any = self.applied_any;
        let mut journal: Vec<AppliedJournalEntry> = Vec::with_capacity(validated.len());
        let mut applied = Vec::new();
        let mut skipped = Vec::new();

        for (gpu_id, pci, ov, spec) in validated {
            let pin = self.pins.get(&pci).cloned().unwrap_or_else(|| {
                let hw = GpuSensorSampler::query_hardware_info_once(&pci);
                DevicePin {
                    pci_bus_id: pci.clone(),
                    uuid: hw.uuid,
                }
            });
            self.pins.entry(pci.clone()).or_insert_with(|| pin.clone());

            let prev_spec = self.specs.get(&pci).cloned();
            let prev_fan_override = self
                .fan_overrides
                .lock()
                .ok()
                .and_then(|g| g.get(&pci).cloned());
            let had_baseline_before = self.controller.baseline(&pci).is_some();

            let step_res: Result<(bool, bool), ControlError> = if spec.has_hardware_oc() {
                self.controller
                    .apply_pinned(&pin, &spec)
                    .map_err(|e| ControlError::Internal(format!("GPU {gpu_id} ({pci}): {e}")))
                    .map(|res| match res.status {
                        OcApplyStatus::Applied => (true, true),
                        OcApplyStatus::NoOp => (true, false),
                        OcApplyStatus::SkippedUnprivileged | OcApplyStatus::SkippedUnsupported => {
                            (false, false)
                        }
                    })
            } else if let Some(duty_pct) = spec.fan_pct {
                self.controller
                    .set_fan_duty_pinned(&pin, duty_pct)
                    .map_err(|e| ControlError::Internal(format!("GPU {gpu_id} ({pci}) fan: {e}")))
                    .map(|()| (true, true))
            } else {
                Ok((true, false))
            };

            match step_res {
                Ok((is_applied, mutated_hw)) => {
                    if mutated_hw {
                        self.applied_any = true;
                    }
                    if is_applied {
                        self.specs.insert(pci.clone(), spec);
                        self.update_live_fan_override(&pci, ov.fan.as_ref(), mutated_hw);
                        applied.push(gpu_id);
                    } else {
                        skipped.push(gpu_id);
                    }
                    journal.push(AppliedJournalEntry {
                        pci,
                        pin,
                        prev_spec,
                        prev_fan_override,
                        had_baseline_before,
                        mutated_hw,
                    });
                }
                Err(err) => {
                    // Roll back GPUs `0..k` in reverse order so multi-GPU failure never leaves
                    // hardware partially mutated out of sync with `oc_overrides`/`config.overlay.json`.
                    for entry in journal.into_iter().rev() {
                        if entry.mutated_hw {
                            let restored_prev = if entry.had_baseline_before {
                                match entry.prev_spec.as_ref() {
                                    Some(old) if old.has_hardware_oc() => {
                                        self.controller.apply_pinned(&entry.pin, old).is_ok()
                                    }
                                    Some(old) if old.fan_pct.is_some() => self
                                        .controller
                                        .set_fan_duty_pinned(&entry.pin, old.fan_pct.unwrap())
                                        .is_ok(),
                                    _ => false,
                                }
                            } else {
                                false
                            };
                            if !restored_prev {
                                let _ = self.controller.rollback_device(&entry.pci);
                            }
                        }
                        if let Some(old_spec) = entry.prev_spec {
                            self.specs.insert(entry.pci.clone(), old_spec);
                        } else {
                            self.specs.remove(&entry.pci);
                        }
                        if let Ok(mut guard) = self.fan_overrides.lock() {
                            if let Some(old_ov) = entry.prev_fan_override {
                                guard.insert(entry.pci, old_ov);
                            } else {
                                guard.remove(&entry.pci);
                            }
                        }
                    }
                    self.applied_any = prev_applied_any;
                    return Err(err);
                }
            }
        }
        Ok(OcApplyResponse { applied, skipped })
    }

    /// Live hardware handler for `DELETE /control/oc`: rolls back the requested GPUs to their
    /// captured pre-mining baselines, suppresses stale safety-loop fan overrides, and restores
    /// GPUs `0..k` best-effort if GPU `k` errors during multi-GPU reset.
    pub fn reset_api_oc(
        &mut self,
        entries: &[(u32, PciBusId)],
    ) -> Result<OcApplyResponse, ControlError> {
        if self.dry_run {
            return Ok(OcApplyResponse {
                applied: Vec::new(),
                skipped: entries.iter().map(|(id, _)| *id).collect(),
            });
        }
        let mut journal: Vec<(PciBusId, Option<GpuOcSpec>, Option<LiveFanOverride>)> =
            Vec::with_capacity(entries.len());
        let mut applied = Vec::new();
        for (gpu_id, pci) in entries {
            let prev_spec = self.specs.get(pci).cloned();
            let prev_fan_override = self
                .fan_overrides
                .lock()
                .ok()
                .and_then(|g| g.get(pci).cloned());

            if let Err(e) = self.controller.rollback_device_by_str(pci.as_str()) {
                // Best-effort restore GPUs `0..k` that were already reset in this call.
                for (prev_pci, old_spec, old_ov) in journal.into_iter().rev() {
                    if let (Some(pin), Some(spec)) =
                        (self.pins.get(&prev_pci), old_spec.as_ref())
                    {
                        if spec.has_hardware_oc() {
                            let _ = self.controller.apply_pinned(pin, spec);
                        } else if let Some(duty) = spec.fan_pct {
                            let _ = self.controller.set_fan_duty_pinned(pin, duty);
                        }
                    }
                    if let Some(spec) = old_spec {
                        self.specs.insert(prev_pci.clone(), spec);
                    }
                    if let Ok(mut guard) = self.fan_overrides.lock() {
                        if let Some(ov) = old_ov {
                            guard.insert(prev_pci, ov);
                        } else {
                            guard.remove(&prev_pci);
                        }
                    }
                }
                return Err(ControlError::Internal(format!(
                    "GPU {gpu_id} ({pci}) rollback failed: {e}"
                )));
            }
            self.specs.remove(pci);
            if let Ok(mut guard) = self.fan_overrides.lock() {
                guard.insert(pci.clone(), LiveFanOverride::ResetToHardwareAuto);
            }
            journal.push((pci.clone(), prev_spec, prev_fan_override));
            applied.push(*gpu_id);
        }
        Ok(OcApplyResponse {
            applied,
            skipped: Vec::new(),
        })
    }

    fn update_live_fan_override(
        &self,
        pci: &PciBusId,
        fan: Option<&OverlayFanSetting>,
        fixed_already_applied_on_hw: bool,
    ) {
        let Ok(mut guard) = self.fan_overrides.lock() else {
            return;
        };
        match fan {
            Some(OverlayFanSetting::Fixed(pct)) => {
                guard.insert(
                    pci.clone(),
                    LiveFanOverride::Fixed {
                        duty_pct: *pct,
                        current_duty: fixed_already_applied_on_hw
                            .then_some((*pct).clamp(DEFAULT_FAN_MIN_PCT, 100)),
                    },
                );
            }
            Some(OverlayFanSetting::Auto {
                target_c,
                min_pct,
                max_pct,
            }) => {
                let (def_target, def_min, def_max) = self
                    .base_fan_defaults
                    .get(pci)
                    .copied()
                    .unwrap_or((None, DEFAULT_FAN_MIN_PCT, DEFAULT_FAN_MAX_PCT));
                let eff_target = target_c.or(def_target).unwrap_or(65);
                let eff_min = min_pct.unwrap_or(def_min);
                let eff_max = max_pct.unwrap_or(def_max);

                // Preserve slew state if the active closed-loop targets are unchanged.
                let keep_slew = match guard.get(pci) {
                    Some(LiveFanOverride::Auto {
                        target_c: old_t,
                        min_pct: old_lo,
                        max_pct: old_hi,
                        current_duty,
                        miner_owns_manual_fan,
                        warned_degraded,
                    }) if *old_t == eff_target && *old_lo == eff_min && *old_hi == eff_max => {
                        Some((*current_duty, *miner_owns_manual_fan, *warned_degraded))
                    }
                    _ => None,
                };
                let (current_duty, miner_owns_manual_fan, warned_degraded) =
                    keep_slew.unwrap_or((None, false, false));

                guard.insert(
                    pci.clone(),
                    LiveFanOverride::Auto {
                        target_c: eff_target,
                        min_pct: eff_min,
                        max_pct: eff_max,
                        current_duty,
                        miner_owns_manual_fan,
                        warned_degraded,
                    },
                );
            }
            None => {
                // `DefaultControlBridge::apply_oc` passes the full effective `OverlayGpuOc`
                // (replaced on `PUT`, merged on `PATCH`). When `fan` is removed via `PUT`,
                // clear any live `Fixed`/`Auto` override so `ManagedSafetyLoop` resumes its
                // base policy, while preserving an explicit `ResetToHardwareAuto` state.
                if matches!(
                    guard.get(pci),
                    Some(LiveFanOverride::Fixed { .. } | LiveFanOverride::Auto { .. })
                ) {
                    guard.remove(pci);
                }
            }
        }
    }

    /// Applies ONLY the hardware fan commands and delayed core OC emitted by [`SafetyLoop::tick`],
    /// suitable for running off the main Tokio loop on a background blocking thread.
    pub fn apply_hw_tick_outcome(&mut self, outcome: &SafetyTickOutcome) {
        if self.dry_run {
            return;
        }
        for cmd in &outcome.fan_commands {
            if let Some(pin) = self.pins.get(&cmd.pci_bus_id) {
                if let Err(err) = self.controller.set_fan_duty_pinned(pin, cmd.duty_pct) {
                    tracing::warn!(
                        pci = %cmd.pci_bus_id,
                        duty = cmd.duty_pct,
                        error = %err,
                        "failed to set fan duty"
                    );
                } else {
                    self.applied_any = true;
                }
            }
        }

        for (_gpu_id, pci) in &outcome.delayed_core_ready {
            if let (Some(pin), Some(spec)) = (self.pins.get(pci), self.specs.get(pci)) {
                let patch = spec.core_only_patch();
                if patch.has_core_oc() {
                    match self.controller.apply_pinned(pin, &patch) {
                        Ok(res) if res.status == OcApplyStatus::Applied => {
                            self.applied_any = true;
                        }
                        Ok(_) => {}
                        Err(err) => {
                            tracing::warn!(
                                pci = %pci,
                                error = %err,
                                "failed to apply delayed core OC"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Applies fan commands and delayed core OC emitted by [`SafetyLoop::tick`].
    #[allow(dead_code)]
    pub fn apply_tick_outcome(
        &mut self,
        outcome: &SafetyTickOutcome,
        pool_handle: &PoolManagerHandle,
    ) -> Option<EmergencyShutdownTrigger> {
        apply_schedule_pool_state(outcome, pool_handle);
        self.apply_hw_tick_outcome(outcome);
        outcome.emergency_shutdown.clone()
    }

    /// Rolls back all applied OC/fan settings to their captured baselines.
    pub fn rollback_all(&mut self) {
        if self.dry_run || !self.applied_any {
            return;
        }
        for (pci, res) in self.controller.rollback_all() {
            if let Err(err) = res {
                tracing::warn!(pci = %pci, error = %err, "OC rollback failed");
            }
        }
        self.applied_any = false;
    }

    /// Exit-code-aware rollback respecting `--no-reset-on-exit` ONLY on clean `EXIT_OK` (`0`),
    /// while unconditionally rolling back on fault (`72`), freeze (`74`), thermal emergency, or error.
    pub fn rollback_for_exit(&mut self, exit_code: i32) {
        if self.dry_run || !self.applied_any {
            return;
        }
        let clean_exit = exit_code == EXIT_OK;
        for (pci, res) in self.controller.rollback_for_exit(clean_exit) {
            if let Err(err) = res {
                tracing::warn!(pci = %pci, error = %err, "OC rollback failed");
            }
        }
        self.applied_any = false;
    }
}

impl Drop for ActiveOcManager {
    fn drop(&mut self) {
        self.rollback_all();
    }
}

enum OcBackgroundOp {
    Heartbeat,
    ApplySafetyOutcome(SafetyTickOutcome),
    RollbackDevice {
        pci: String,
        done: Option<tokio::sync::oneshot::Sender<()>>,
    },
    ReapplyDevice {
        pci: PciBusId,
        include_core: bool,
    },
    ApplyDelayedCore {
        pci: PciBusId,
    },
    RollbackAll {
        done: tokio::sync::oneshot::Sender<()>,
    },
    RollbackForExit {
        exit_code: i32,
        done: tokio::sync::oneshot::Sender<()>,
    },
}

/// Dedicated FIFO background thread executing synchronous hardware / `tominer-oc-helper` IPC
/// operations (`heartbeat`, `SafetyLoop` fan/core actuation, per-GPU rollback/re-apply, and exit
/// rollback) without ever blocking Tokio async worker threads.
pub struct OcBackgroundRunner {
    tx: Option<std_mpsc::Sender<OcBackgroundOp>>,
    heartbeat_pending: Arc<AtomicBool>,
}

impl OcBackgroundRunner {
    /// Spawns a background FIFO OC runner bound to `oc_manager` (returns a no-op runner if
    /// `oc_manager` contains `None`).
    pub fn spawn(oc_manager: Arc<Mutex<Option<ActiveOcManager>>>) -> Self {
        let active = oc_manager.lock().ok().is_some_and(|g| g.is_some());
        let heartbeat_pending = Arc::new(AtomicBool::new(false));
        if !active {
            return Self {
                tx: None,
                heartbeat_pending,
            };
        }

        let (tx, rx) = std_mpsc::channel::<OcBackgroundOp>();
        let hb_flag = Arc::clone(&heartbeat_pending);
        if std::thread::Builder::new()
            .name("tominer-oc-worker".to_string())
            .spawn(move || {
                while let Ok(op) = rx.recv() {
                    match op {
                        OcBackgroundOp::Heartbeat => {
                            hb_flag.store(false, Ordering::Release);
                            if let Ok(guard) = oc_manager.lock() {
                                if let Some(ref oc) = *guard {
                                    oc.heartbeat();
                                }
                            }
                        }
                        OcBackgroundOp::ApplySafetyOutcome(outcome) => {
                            if let Ok(mut guard) = oc_manager.lock() {
                                if let Some(ref mut oc) = *guard {
                                    oc.apply_hw_tick_outcome(&outcome);
                                }
                            }
                        }
                        OcBackgroundOp::RollbackDevice { pci, done } => {
                            if let Ok(mut guard) = oc_manager.lock() {
                                if let Some(ref mut oc) = *guard {
                                    oc.rollback_device(&pci);
                                }
                            }
                            if let Some(tx_done) = done {
                                let _ = tx_done.send(());
                            }
                        }
                        OcBackgroundOp::ReapplyDevice { pci, include_core } => {
                            if let Ok(mut guard) = oc_manager.lock() {
                                if let Some(ref mut oc) = *guard {
                                    oc.reapply_device(&pci, include_core);
                                }
                            }
                        }
                        OcBackgroundOp::ApplyDelayedCore { pci } => {
                            if let Ok(mut guard) = oc_manager.lock() {
                                if let Some(ref mut oc) = *guard {
                                    oc.apply_delayed_core_device(&pci);
                                }
                            }
                        }
                        OcBackgroundOp::RollbackAll { done } => {
                            if let Ok(mut guard) = oc_manager.lock() {
                                if let Some(ref mut oc) = *guard {
                                    oc.rollback_all();
                                }
                            }
                            let _ = done.send(());
                        }
                        OcBackgroundOp::RollbackForExit { exit_code, done } => {
                            if let Ok(mut guard) = oc_manager.lock() {
                                if let Some(ref mut oc) = *guard {
                                    oc.rollback_for_exit(exit_code);
                                }
                            }
                            let _ = done.send(());
                        }
                    }
                }
            })
            .is_ok()
        {
            Self {
                tx: Some(tx),
                heartbeat_pending,
            }
        } else {
            Self {
                tx: None,
                heartbeat_pending,
            }
        }
    }

    /// Non-blocking heartbeat dispatch (deduplicated so slow IPC never queues unbounded heartbeats).
    pub fn trigger_heartbeat(&self) {
        let Some(ref tx) = self.tx else {
            return;
        };
        if !self.heartbeat_pending.swap(true, Ordering::AcqRel)
            && tx.send(OcBackgroundOp::Heartbeat).is_err()
        {
            self.heartbeat_pending.store(false, Ordering::Release);
        }
    }

    /// Non-blocking dispatch of hardware fan & delayed-core OC mutations from `SafetyLoop::tick`.
    pub fn enqueue_safety_outcome(&self, outcome: SafetyTickOutcome) {
        if outcome.fan_commands.is_empty() && outcome.delayed_core_ready.is_empty() {
            return;
        }
        if let Some(ref tx) = self.tx {
            let _ = tx.send(OcBackgroundOp::ApplySafetyOutcome(outcome));
        }
    }

    /// Non-blocking single-GPU rollback returning a completion receiver so external watchdog/reboot
    /// hooks can run strictly AFTER hardware rollback completes without stalling the broker loop.
    #[allow(dead_code)]
    pub fn enqueue_rollback_device(&self, pci: String) -> tokio::sync::oneshot::Receiver<()> {
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        if let Some(ref tx) = self.tx {
            if tx
                .send(OcBackgroundOp::RollbackDevice {
                    pci,
                    done: Some(done_tx),
                })
                .is_err()
            {
                let (fallback_tx, fallback_rx) = tokio::sync::oneshot::channel();
                let _ = fallback_tx.send(());
                return fallback_rx;
            }
        } else {
            let _ = done_tx.send(());
        }
        done_rx
    }

    /// Non-blocking per-GPU OC re-apply after an isolated worker respawns and reports ready.
    #[allow(dead_code)]
    pub fn enqueue_reapply_device(&self, pci: PciBusId, include_core: bool) {
        if let Some(ref tx) = self.tx {
            let _ = tx.send(OcBackgroundOp::ReapplyDevice { pci, include_core });
        }
    }

    /// Non-blocking delayed core OC application for a single respawned GPU (`--gpu-core-delay`).
    #[allow(dead_code)]
    pub fn enqueue_delayed_core_device(&self, pci: PciBusId) {
        if let Some(ref tx) = self.tx {
            let _ = tx.send(OcBackgroundOp::ApplyDelayedCore { pci });
        }
    }

    /// Executes `rollback_all()` off the Tokio worker thread and awaits completion up to `timeout`.
    pub async fn rollback_all_async(&self, timeout: Duration) {
        let Some(ref tx) = self.tx else {
            return;
        };
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        if tx.send(OcBackgroundOp::RollbackAll { done: done_tx }).is_ok() {
            let _ = tokio::time::timeout(timeout, done_rx).await;
        }
    }

    /// Executes `rollback_for_exit(exit_code)` off the Tokio worker thread and awaits completion
    /// up to `timeout`.
    pub async fn rollback_for_exit_async(&self, exit_code: i32, timeout: Duration) {
        let Some(ref tx) = self.tx else {
            return;
        };
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        if tx
            .send(OcBackgroundOp::RollbackForExit {
                exit_code,
                done: done_tx,
            })
            .is_ok()
        {
            let _ = tokio::time::timeout(timeout, done_rx).await;
        }
    }
}

/// Applies `SafetyTickOutcome` when no `ActiveOcManager` is present (e.g. schedule-only mode).
pub fn apply_schedule_pool_state(
    outcome: &SafetyTickOutcome,
    pool_handle: &PoolManagerHandle,
) {
    if let Some(off) = outcome.schedule_pool_transition {
        pool_handle.set_all_gpus_scheduled_off(off);
    }
}

fn find_gpu_override<'a>(
    cfg: &'a ResolvedConfig,
    gpu_id: u32,
    pci: &PciBusId,
) -> Option<&'a ResolvedGpuOverride> {
    // Prefer an exact PCI-matched `[[gpu]]` entry over an ID-only entry when both exist.
    cfg.gpu_overrides
        .iter()
        .find(|ov| ov.pci_bus_id.is_some() && ov.matches_gpu(gpu_id, pci))
        .or_else(|| {
            cfg.gpu_overrides
                .iter()
                .find(|ov| ov.matches_gpu(gpu_id, pci))
        })
}

fn load_tier2_tuned_profile(state_dir: &Path, pci: &PciBusId) -> Option<(PathBuf, GpuOcSpec)> {
    let pci_sanitized = pci.as_str().replace(':', "_");
    let mut candidates = Vec::new();

    // 1. Canonical `tominer tune` output directory: `<state_dir>/tuned/<vendor>_<vid>_<did>_<pci>.toml`
    let tuned_dir = state_dir.join("tuned");
    if let Ok(entries) = fs::read_dir(&tuned_dir) {
        let suffix = format!("_{pci_sanitized}.toml");
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("toml") {
                continue;
            }
            let name_matches = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(&suffix));
            if name_matches {
                let mtime = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .ok();
                candidates.push((mtime, path));
            }
        }
    }

    // 2. Direct fallback path `<state_dir>/tuned-<pci_sanitized>.toml`
    let direct = state_dir.join(format!("tuned-{pci_sanitized}.toml"));
    if direct.is_file() {
        let mtime = fs::metadata(&direct).and_then(|m| m.modified()).ok();
        candidates.push((mtime, direct));
    }

    // Prefer newest matching profile if multiple exist.
    candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
    for (_, path) in candidates {
        let raw = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(path = %path.display(), error = %err, "failed to read Tier-2 tuned profile");
                continue;
            }
        };
        match toml::from_str::<TunedProfileToml>(&raw) {
            Ok(profile) => {
                let parsed_pci = PciBusId::parse(&profile.device.pci_bus_id).ok();
                if parsed_pci.as_ref() == Some(pci)
                    || profile.device.pci_bus_id.eq_ignore_ascii_case(pci.as_str())
                {
                    return Some((path, profile.to_oc_spec()));
                }
            }
            Err(err) => {
                tracing::warn!(path = %path.display(), error = %err, "ignoring malformed Tier-2 tuned profile");
            }
        }
    }
    None
}

fn gpu_oc_spec_to_overlay(spec: &GpuOcSpec) -> OverlayGpuOc {
    let fan = match (spec.fan_pct, spec.fan_target_c) {
        (Some(pct), _) => Some(OverlayFanSetting::Fixed(pct)),
        (None, Some(tc)) => Some(OverlayFanSetting::Auto {
            target_c: Some(tc),
            min_pct: None,
            max_pct: None,
        }),
        (None, None) => None,
    };
    let power = spec.power_limit.map(|pl| match pl {
        PowerLimit::Watts(w) => format!("{w}W"),
        PowerLimit::Percent(p) => format!("{p}%"),
    });
    OverlayGpuOc {
        core: spec.core_offset_mhz,
        lcore: spec.lcore_mhz,
        mem: spec.mem_offset_mhz,
        lmem: spec.lmem_mhz,
        vddc_offset: spec.vddc_offset_mv,
        power,
        fan,
    }
}

fn overlay_to_gpu_oc_spec(ov: &OverlayGpuOc) -> Result<GpuOcSpec, ControlError> {
    let power_limit = match ov.power.as_deref() {
        Some(raw) => Some(
            PowerLimit::parse(raw)
                .map_err(|e| ControlError::Internal(format!("invalid power limit '{raw}': {e}")))?,
        ),
        None => None,
    };
    let (fan_pct, fan_target_c) = match ov.fan.as_ref() {
        Some(OverlayFanSetting::Fixed(pct)) => (Some(*pct), None),
        Some(OverlayFanSetting::Auto { target_c, .. }) => (None, *target_c),
        None => (None, None),
    };
    let spec = GpuOcSpec {
        core_offset_mhz: ov.core,
        lcore_mhz: ov.lcore,
        mem_offset_mhz: ov.mem,
        lmem_mhz: ov.lmem,
        vddc_offset_mv: ov.vddc_offset,
        power_limit,
        fan_pct,
        fan_target_c,
    };
    spec.validate()
        .map_err(|e| ControlError::Internal(format!("invalid OC spec: {e}")))?;
    Ok(spec)
}

fn build_manual_oc_spec(
    cfg: &ResolvedConfig,
    idx: usize,
    gpu_id: u32,
    pci: &PciBusId,
) -> GpuOcSpec {
    let mut spec = GpuOcSpec {
        core_offset_mhz: cfg.gpu_core.as_ref().and_then(|s| s.get_for_index(idx).copied()),
        lcore_mhz: cfg.gpu_lcore.as_ref().and_then(|s| s.get_for_index(idx).copied()),
        mem_offset_mhz: cfg.gpu_mem.as_ref().and_then(|s| s.get_for_index(idx).copied()),
        lmem_mhz: cfg.gpu_lmem.as_ref().and_then(|s| s.get_for_index(idx).copied()),
        vddc_offset_mv: cfg
            .gpu_vddc_offset
            .as_ref()
            .and_then(|s| s.get_for_index(idx).copied()),
        power_limit: cfg
            .gpu_power
            .as_ref()
            .and_then(|s| s.get_for_index(idx).copied()),
        fan_pct: cfg.gpu_fan.as_ref().and_then(|s| s.get_for_index(idx).copied()),
        fan_target_c: cfg
            .gpu_fan_target
            .as_ref()
            .and_then(|s| s.get_for_index(idx).copied()),
    };

    let core_cli = spec.core_offset_mhz.is_some() && is_cli_sourced(cfg, "gpu_core");
    let lcore_cli = spec.lcore_mhz.is_some() && is_cli_sourced(cfg, "gpu_lcore");
    let mem_cli = spec.mem_offset_mhz.is_some() && is_cli_sourced(cfg, "gpu_mem");
    let lmem_cli = spec.lmem_mhz.is_some() && is_cli_sourced(cfg, "gpu_lmem");
    let vddc_cli = spec.vddc_offset_mv.is_some() && is_cli_sourced(cfg, "gpu_vddc_offset");
    let power_cli = spec.power_limit.is_some() && is_cli_sourced(cfg, "gpu_power");
    let fan_mode_cli = (spec.fan_pct.is_some() && is_cli_sourced(cfg, "gpu_fan"))
        || (spec.fan_target_c.is_some() && is_cli_sourced(cfg, "gpu_fan_target"));

    if let Some(ov) = find_gpu_override(cfg, gpu_id, pci) {
        if !core_cli && ov.core_offset_mhz.is_some() {
            spec.core_offset_mhz = ov.core_offset_mhz;
        }
        if !lcore_cli && ov.lcore_mhz.is_some() {
            spec.lcore_mhz = ov.lcore_mhz;
        }
        if !mem_cli && ov.mem_offset_mhz.is_some() {
            spec.mem_offset_mhz = ov.mem_offset_mhz;
        }
        if !lmem_cli && ov.lmem_mhz.is_some() {
            spec.lmem_mhz = ov.lmem_mhz;
        }
        if !vddc_cli && ov.vddc_offset_mv.is_some() {
            spec.vddc_offset_mv = ov.vddc_offset_mv;
        }
        if !power_cli && ov.power_limit.is_some() {
            spec.power_limit = ov.power_limit;
        }
        if !fan_mode_cli {
            if ov.fan_pct.is_some() {
                spec.fan_pct = ov.fan_pct;
                spec.fan_target_c = None;
            }
            if ov.fan_target_c.is_some() {
                spec.fan_target_c = ov.fan_target_c;
                if ov.fan_pct.is_none() {
                    spec.fan_pct = None;
                }
            }
        }
    }

    if let Some(ref overlay_map) = cfg.active_overlay_oc {
        if let Some(ov) = overlay_map.get(pci.as_str()) {
            if !core_cli && ov.core.is_some() {
                spec.core_offset_mhz = ov.core;
            }
            if !lcore_cli && ov.lcore.is_some() {
                spec.lcore_mhz = ov.lcore;
            }
            if !mem_cli && ov.mem.is_some() {
                spec.mem_offset_mhz = ov.mem;
            }
            if !lmem_cli && ov.lmem.is_some() {
                spec.lmem_mhz = ov.lmem;
            }
            if !vddc_cli && ov.vddc_offset.is_some() {
                spec.vddc_offset_mv = ov.vddc_offset;
            }
            if !power_cli {
                if let Some(ref p_str) = ov.power {
                    if let Ok(pl) = PowerLimit::parse(p_str) {
                        spec.power_limit = Some(pl);
                    }
                }
            }
            if !fan_mode_cli {
                if let Some(ref fan) = ov.fan {
                    match fan {
                        OverlayFanSetting::Fixed(pct) => {
                            spec.fan_pct = Some(*pct);
                            spec.fan_target_c = None;
                        }
                        OverlayFanSetting::Auto { target_c, .. } => {
                            spec.fan_pct = None;
                            if target_c.is_some() {
                                spec.fan_target_c = *target_c;
                            }
                        }
                    }
                }
            }
        }
    }

    spec
}

fn read_pci_vendor_device_pair(pci: &PciBusId) -> (u16, u16) {
    #[cfg(target_os = "linux")]
    {
        let base = Path::new("/sys/bus/pci/devices").join(pci.as_str());
        let v = fs::read_to_string(base.join("vendor"))
            .ok()
            .and_then(|s| u16::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok());
        let d = fs::read_to_string(base.join("device"))
            .ok()
            .and_then(|s| u16::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok());
        if let (Some(v), Some(d)) = (v, d) {
            return (v, d);
        }
    }
    let _ = pci;
    (0, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tominer_core::config::{CliOverrides, EnvConfig, resolve_config};
    use tominer_core::types::{
        DeviceVendor, GpuLifecycleState, PoolRuntimeSnapshot, RigRuntimeSnapshot,
    };
    use tominer_hwmon::GpuSensorSampler;

    fn test_resolved_config(oc_dry_run: bool, oc_profile: Option<&str>) -> ResolvedConfig {
        let cli = CliOverrides {
            urls: Some(vec!["stratum+tcp://127.0.0.1:3333".to_string()]),
            user: Some("prl1qtest".to_string()),
            oc_dry_run: Some(oc_dry_run),
            oc_profile: oc_profile.map(str::to_string),
            ..Default::default()
        };
        resolve_config(&cli, None, None, &EnvConfig::default()).expect("valid test config")
    }

    #[test]
    fn oc_dry_run_formats_table_and_performs_zero_hardware_writes() {
        let cfg = test_resolved_config(true, Some("eco"));
        let pci = PciBusId::parse("0000:09:00.0").expect("valid pci");
        let gpu = GpuRuntimeSnapshot {
            id: 0,
            name: "AMD Radeon RX 6700 XT".to_string(),
            vendor: DeviceVendor::Amd,
            arch: "gfx1031".to_string(),
            pci_bus_id: pci,
            sensors: Default::default(),
            hashrate: 0.0,
            hashrate_per_watt: None,
            accepted_shares: 0,
            invalid_shares: 0,
            compute_errors: 0,
            status: GpuLifecycleState::Initializing,
            paused_by: Vec::new(),
            error: None,
            quarantined_vram_mib: 0,
            active_lane: None,
        };

        let (plans, specs) =
            resolve_gpu_oc_plans(&cfg, std::slice::from_ref(&gpu)).expect("plans");
        assert_eq!(plans.len(), 1);
        let table = format_dry_run_table(&plans);
        assert!(table.contains("0000:09:00.0"));

        let oc_mgr = ActiveOcManager::initialize(&cfg, &[gpu], &plans, specs, false)
            .expect("dry-run init succeeds");
        assert!(
            oc_mgr.is_none(),
            "--oc-dry-run must return None and perform zero hardware writes"
        );
    }

    #[test]
    fn live_hwmon_snapshot_syncs_into_rig_snapshot_with_null_honesty() {
        let discovered = crate::list_devices::discover_devices(false, true);
        let pcis: Vec<PciBusId> = discovered.iter().map(|d| d.pci_bus_id.clone()).collect();
        let sampler_cfg = SamplerConfig {
            disabled: false,
            disable_amd: false,
            disable_nvidia: true,
            target_pcis: pcis,
            drm_sysfs_root: None,
            poll_interval: SAMPLER_POLL_INTERVAL,
        };
        let sensor_snap = GpuSensorSampler::sample_once(&sampler_cfg);

        let gpu_snaps: Vec<GpuRuntimeSnapshot> = discovered
            .into_iter()
            .map(|d| GpuRuntimeSnapshot {
                id: d.id,
                name: d.name,
                vendor: d.vendor,
                arch: d.arch_target,
                pci_bus_id: d.pci_bus_id,
                sensors: Default::default(),
                hashrate: 1_000_000.0,
                hashrate_per_watt: None,
                accepted_shares: 0,
                invalid_shares: 0,
                compute_errors: 0,
                status: GpuLifecycleState::Initializing,
                paused_by: Vec::new(),
                error: None,
                quarantined_vram_mib: 0,
                active_lane: None,
            })
            .collect();

        let pool = PoolRuntimeSnapshot {
            url: "stratum+tcp://127.0.0.1:3333".to_string(),
            ping_ms: None,
            difficulty: None,
            connected: false,
            user: "prl1qtest".to_string(),
            wallet: "prl1qtest".to_string(),
            worker: String::new(),
            index: 0,
            pools: vec!["stratum+tcp://127.0.0.1:3333".to_string()],
        };
        let rig = Arc::new(ArcSwap::from_pointee(RigRuntimeSnapshot::new(
            "1.0.0",
            pool,
            gpu_snaps,
        )));
        sync_sensors_into_snapshot(&rig, &sensor_snap);

        let after = rig.load();
        for gpu in &after.gpus {
            // Sensor honesty: missing sensors must be None (JSON null), never fabricated 0 °C.
            if let Some(t) = gpu.sensors.temperature_c {
                assert!(t > 0.0 && t < 150.0, "unexpected temperature {t}");
            }
        }
    }

    #[test]
    fn cli_provenance_prevents_toml_and_overlay_overwrite() {
        let mut cfg = test_resolved_config(false, None);
        let pci = PciBusId::parse("0000:01:00.0").unwrap();
        cfg.gpu_lcore = Some(tominer_core::config::PerGpuSetting::Scalar(1800));
        cfg.gpu_fan = Some(tominer_core::config::PerGpuSetting::Scalar(70));
        cfg.provenance.set("gpu_lcore", ConfigSource::Cli);
        cfg.provenance.set("gpu_fan", ConfigSource::Cli);

        cfg.gpu_overrides.push(ResolvedGpuOverride {
            id: Some(0),
            pci_bus_id: Some(pci.clone()),
            oc_profile: None,
            core_offset_mhz: Some(100),
            lcore_mhz: Some(2100),
            mem_offset_mhz: None,
            lmem_mhz: None,
            power_limit: None,
            vddc_offset_mv: None,
            fan_pct: Some(50),
            fan_target_c: Some(60),
            fan_min_pct: None,
            fan_max_pct: None,
            temp_stop_c: None,
            temp_start_c: None,
            schedule: None,
        });

        let mut overlay_map = BTreeMap::new();
        overlay_map.insert(
            pci.as_str().to_string(),
            OverlayGpuOc {
                lcore: Some(2200),
                fan: Some(OverlayFanSetting::Fixed(40)),
                ..Default::default()
            },
        );
        cfg.active_overlay_oc = Some(overlay_map);

        let spec = build_manual_oc_spec(&cfg, 0, 0, &pci);
        assert_eq!(spec.lcore_mhz, Some(1800), "CLI gpu_lcore must win over TOML & overlay");
        assert_eq!(spec.fan_pct, Some(70), "CLI gpu_fan must win over TOML & overlay");
        assert_eq!(spec.fan_target_c, None);
        assert_eq!(spec.core_offset_mhz, Some(100), "non-CLI TOML field still applies");

        let gpu = GpuRuntimeSnapshot {
            id: 0,
            name: "GPU 0".into(),
            vendor: DeviceVendor::Nvidia,
            arch: "sm_89".into(),
            pci_bus_id: pci.clone(),
            sensors: Default::default(),
            hashrate: 0.0,
            hashrate_per_watt: None,
            accepted_shares: 0,
            invalid_shares: 0,
            compute_errors: 0,
            status: GpuLifecycleState::Mining,
            paused_by: Vec::new(),
            error: None,
            quarantined_vram_mib: 0,
            active_lane: None,
        };
        let mut specs = BTreeMap::new();
        specs.insert(pci, spec);
        let policies = build_safety_policies(&cfg, &[gpu], &specs);
        assert_eq!(policies[0].fan_pct, Some(70));
        assert_eq!(policies[0].fan_target_c, None);
    }

    #[test]
    fn api_oc_fan_overrides_sync_with_safety_loop_and_rollback_on_partial_error() {
        use tominer_hwmon::{GpuBaselineSnapshot, OcApplyResult, OcError, TelemetryHealth};

        struct FailOnSecondBackend {
            fail_pci: PciBusId,
            applied: Mutex<Vec<(PciBusId, GpuOcSpec)>>,
            fans: Mutex<Vec<(PciBusId, u8)>>,
            rolled_back: Mutex<Vec<PciBusId>>,
        }

        impl OcBackend for FailOnSecondBackend {
            fn query_device_pin(&self, pci: &PciBusId) -> Result<DevicePin, OcError> {
                Ok(DevicePin {
                    pci_bus_id: pci.clone(),
                    uuid: Some(format!("UUID-{pci}")),
                })
            }
            fn capture_baseline(&self, pin: &DevicePin) -> Result<GpuBaselineSnapshot, OcError> {
                Ok(GpuBaselineSnapshot {
                    pin: pin.clone(),
                    vendor: DeviceVendor::Amd,
                    amd: None,
                    nvml: None,
                    adl2: None,
                    nvapi: None,
                })
            }
            fn apply_oc(
                &self,
                pin: &DevicePin,
                _baseline: &GpuBaselineSnapshot,
                spec: &GpuOcSpec,
            ) -> Result<OcApplyResult, OcError> {
                if pin.pci_bus_id == self.fail_pci {
                    return Err(OcError::Io("injected GPU 1 failure".into()));
                }
                self.applied.lock().unwrap().push((pin.pci_bus_id.clone(), spec.clone()));
                Ok(OcApplyResult {
                    status: OcApplyStatus::Applied,
                    ..Default::default()
                })
            }
            fn set_fan_duty(&self, pin: &DevicePin, duty_pct: u8) -> Result<(), OcError> {
                self.fans.lock().unwrap().push((pin.pci_bus_id.clone(), duty_pct));
                Ok(())
            }
            fn rollback_device(&self, baseline: &GpuBaselineSnapshot) -> Result<(), OcError> {
                self.rolled_back
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(baseline.pin.pci_bus_id.clone());
                Ok(())
            }
        }

        let pci0 = PciBusId::parse("0000:01:00.0").unwrap();
        let pci1 = PciBusId::parse("0000:09:00.0").unwrap();
        let backend = Arc::new(FailOnSecondBackend {
            fail_pci: pci1.clone(),
            applied: Mutex::new(Vec::new()),
            fans: Mutex::new(Vec::new()),
            rolled_back: Mutex::new(Vec::new()),
        });

        let pause_table = Arc::new(RigPauseTable::new([pci0.clone(), pci1.clone()]));
        let policies = vec![
            GpuSafetyPolicy {
                gpu_id: 0,
                pci_bus_id: pci0.clone(),
                fan_pct: Some(50),
                fan_target_c: Some(60),
                fan_min_pct: 30,
                fan_max_pct: 95,
                ..Default::default()
            },
            GpuSafetyPolicy {
                gpu_id: 1,
                pci_bus_id: pci1.clone(),
                ..Default::default()
            },
        ];
        let inner = SafetyLoop::new(pause_table, policies.clone()).unwrap();
        let mut safety = ManagedSafetyLoop::new(inner, policies);

        let mut pins = BTreeMap::new();
        pins.insert(
            pci0.clone(),
            DevicePin {
                pci_bus_id: pci0.clone(),
                uuid: Some(format!("UUID-{pci0}")),
            },
        );
        pins.insert(
            pci1.clone(),
            DevicePin {
                pci_bus_id: pci1.clone(),
                uuid: Some(format!("UUID-{pci1}")),
            },
        );
        let mut mgr = ActiveOcManager {
            controller: OcController::new(backend.clone()),
            pins,
            specs: BTreeMap::new(),
            fan_overrides: safety.fan_overrides_handle(),
            base_fan_defaults: safety.base_fan_defaults(),
            dry_run: false,
            applied_any: false,
        };

        // 1. Partial multi-GPU failure: GPU 0 succeeds, GPU 1 fails -> GPU 0 must roll back!
        let err = mgr.apply_api_oc(&[
            (
                0,
                pci0.clone(),
                OverlayGpuOc {
                    lcore: Some(1900),
                    ..Default::default()
                },
            ),
            (
                1,
                pci1.clone(),
                OverlayGpuOc {
                    lcore: Some(1900),
                    ..Default::default()
                },
            ),
        ]);
        assert!(err.is_err());
        let rolled_back = backend.rolled_back.lock().unwrap().clone();
        // GPU 0 (already applied prior to GPU 1's error) must be rolled back exactly once;
        // GPU 1 may or may not be rolled back by `OcController::apply_pinned` depending on
        // baseline retention semantics for first-apply errors.
        assert_eq!(
            rolled_back.iter().filter(|p| **p == pci0).count(),
            1,
            "GPU 0 must be rolled back exactly once on partial multi-GPU error: {rolled_back:?}"
        );
        assert_eq!(
            rolled_back.last(),
            Some(&pci0),
            "GPU 0 rollback must complete after GPU 1 failure: {rolled_back:?}"
        );
        assert!(!mgr.specs.contains_key(&pci0));

        // 2. Live /control/oc Fixed fan -> SafetyLoop must NOT overwrite it on next tick.
        mgr.apply_api_oc(&[(
            0,
            pci0.clone(),
            OverlayGpuOc {
                fan: Some(OverlayFanSetting::Fixed(77)),
                ..Default::default()
            },
        )])
        .unwrap();
        let hot_snap = RigSensorSnapshot {
            sampled_at_unix_ms: 1000,
            sensors_disabled: false,
            gpus: vec![GpuTelemetrySnapshot {
                pci_bus_id: pci0.as_str().into(),
                sampled_at_unix_ms: 1000,
                health: TelemetryHealth::Ok,
                temperature_c: Some(72.0),
                hotspot_c: None,
                fan_pct: Some(77),
                fan_rpm: None,
                power_w: Some(150.0),
                power_default_w: None,
                power_min_w: None,
                power_max_w: None,
                core_clock_mhz: None,
                mem_clock_mhz: None,
                utilization_pct: None,
            }],
        };
        let out_fixed = safety.tick(100, &hot_snap);
        assert!(
            out_fixed.fan_commands.is_empty(),
            "SafetyLoop must not overwrite live fixed fan: {:?}",
            out_fixed.fan_commands
        );

        // 3. Live /control/oc Auto fan -> SafetyLoop drives closed-loop stepping immediately.
        mgr.apply_api_oc(&[(
            0,
            pci0.clone(),
            OverlayGpuOc {
                fan: Some(OverlayFanSetting::Auto {
                    target_c: Some(62),
                    min_pct: Some(40),
                    max_pct: Some(90),
                }),
                ..Default::default()
            },
        )])
        .unwrap();
        let out_auto = safety.tick(110, &hot_snap);
        assert_eq!(out_auto.fan_commands.len(), 1);
        assert_eq!(out_auto.fan_commands[0].duty_pct, 80); // 77 + 3 slew step

        // 3b. PUT /control/oc without `fan` (`ov.fan == None`) clears live Fixed/Auto override
        // so `ManagedSafetyLoop` resumes its base policy (`target_c = 60` -> steps fan up).
        mgr.apply_api_oc(&[(
            0,
            pci0.clone(),
            OverlayGpuOc {
                lcore: Some(1950),
                fan: None,
                ..Default::default()
            },
        )])
        .unwrap();
        let out_base_resumed = safety.tick(115, &hot_snap);
        assert_eq!(
            out_base_resumed.fan_commands.len(),
            1,
            "clearing live fan override via PUT without fan must resume base SafetyLoop policy"
        );

        // 4. Live /control/oc reset -> SafetyLoop stops overriding hardware auto-fan, and a
        // subsequent clock-only PUT (`fan: None`) preserves `ResetToHardwareAuto`.
        mgr.reset_api_oc(&[(0, pci0.clone())]).unwrap();
        let out_reset = safety.tick(120, &hot_snap);
        assert!(out_reset.fan_commands.is_empty());

        // 5. Re-apply after single-GPU rollback restores configured OC on GPU 0 (M5),
        // while keeping `ResetToHardwareAuto` active when `fan` is omitted.
        mgr.apply_api_oc(&[(
            0,
            pci0.clone(),
            OverlayGpuOc {
                lcore: Some(2050),
                ..Default::default()
            },
        )])
        .unwrap();
        let out_still_hw_auto = safety.tick(125, &hot_snap);
        assert!(
            out_still_hw_auto.fan_commands.is_empty(),
            "clock-only PUT after DELETE /control/oc must preserve ResetToHardwareAuto"
        );
        let before_reapply = backend.applied.lock().unwrap().len();
        mgr.rollback_device(pci0.as_str());
        mgr.reapply_device(&pci0, true);
        assert_eq!(backend.applied.lock().unwrap().len(), before_reapply + 1);
    }
}
