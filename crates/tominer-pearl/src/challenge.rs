//! GPU `pearl.challenge` BLAKE3 solver with deduplication LRU (`256`), per-connection flood
//! protection (`4` queued, `30/60s`), cooperative cancellation, and CPU verification (Doc 05 §3.6).

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use thiserror::Error;
use tokio_util::sync::CancellationToken;
use tominer_core::protocol::{ChallengeSolution, ChallengeTask, CHALLENGE_TIME_BUDGET};
use tominer_hal::{GpuDevice, HalError, LaunchDims, ModuleHandle, StreamHandle};

/// Deduplication LRU capacity (`256` entries).
pub const CHALLENGE_LRU_CAP: usize = 256;
/// Maximum queued pending challenges per connection (`4`).
pub const CHALLENGE_MAX_QUEUED: usize = 4;
/// Maximum accepted challenges per `60 s` sliding window per connection (`30`).
pub const CHALLENGE_RATE_LIMIT_PER_MIN: usize = 30;
const RATE_WINDOW: Duration = Duration::from_secs(60);

const CHALLENGE_GRID_X: u32 = 256;
const CHALLENGE_BLOCK_X: u32 = 256;
const NONCES_PER_THREAD_BATCH: u64 = 16;

/// Errors returned by [`GpuChallengeRunner`].
#[derive(Debug, Error)]
pub enum ChallengeError {
    #[error("challenge seed length {0} out of range 1..=256")]
    InvalidSeedLen(usize),

    #[error("challenge difficulty {0} exceeds maximum 64 bits")]
    InvalidDifficulty(u64),

    #[error("per-connection challenge rate limit exceeded ({CHALLENGE_RATE_LIMIT_PER_MIN}/60s)")]
    RateLimited,

    #[error("per-connection challenge queue depth limit exceeded ({CHALLENGE_MAX_QUEUED})")]
    QueueFull,

    #[error("GPU challenge kernel HAL error: {0}")]
    Hal(#[from] HalError),

    #[error("GPU returned invalid challenge nonce {nonce}: CPU blake3 had {actual_bits} leading zero bits < {required_bits}")]
    CpuVerifyFailed {
        nonce: u64,
        actual_bits: u64,
        required_bits: u64,
    },
}

/// Admission decision from [`ChallengeGuard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChallengeAdmission {
    /// New challenge admitted for GPU solving.
    Solve,
    /// Duplicate seed already solved on this connection; return cached solution immediately.
    Cached(ChallengeSolution),
    /// Duplicate seed currently in-flight; suppress duplicate work.
    DuplicateInFlight,
}

struct CacheEntry {
    /// Active in-flight difficulties for `(conn_id, seed)`, ordered by admission (strictly
    /// increasing on difficulty upgrades so `last()` is the highest active difficulty).
    in_flight: Vec<u64>,
    /// Best verified solution cached for this `(conn_id, seed)`, if any.
    solved: Option<(u64, ChallengeSolution)>,
}

impl CacheEntry {
    fn max_in_flight(&self) -> Option<u64> {
        self.in_flight.iter().copied().max()
    }
}

fn solution_leading_zero_bits(sol: &ChallengeSolution) -> u64 {
    let Ok(raw) = hex::decode(&sol.hash_hex) else {
        return 0;
    };
    let Ok(bytes): Result<[u8; 32], _> = raw.try_into() else {
        return 0;
    };
    leading_zero_bits(&bytes)
}

#[derive(Default)]
struct GuardState {
    lru_order: VecDeque<(u64, Vec<u8>)>,
    lru_cache: HashMap<(u64, Vec<u8>), CacheEntry>,
    conn_timestamps: HashMap<u64, VecDeque<Instant>>,
    conn_queued: HashMap<u64, usize>,
}

impl GuardState {
    fn prune_stale_connections(&mut self, now: Instant) {
        self.conn_timestamps.retain(|_, ts_q| {
            while let Some(&front) = ts_q.front() {
                if now.saturating_duration_since(front) > RATE_WINDOW {
                    ts_q.pop_front();
                } else {
                    break;
                }
            }
            !ts_q.is_empty()
        });
        self.conn_queued.retain(|_, q| *q > 0);
    }
}

/// Deduplication LRU (`256`) and per-connection rate/depth guard (`4` queued, `30/60s`).
#[derive(Default)]
pub struct ChallengeGuard {
    inner: Mutex<GuardState>,
}

impl ChallengeGuard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluates whether a `(conn_id, task)` should be solved, served from cache, or rejected.
    pub fn admit(
        &self,
        conn_id: u64,
        task: &ChallengeTask,
    ) -> Result<ChallengeAdmission, ChallengeError> {
        if task.seed_bytes.is_empty() || task.seed_bytes.len() > 256 {
            return Err(ChallengeError::InvalidSeedLen(task.seed_bytes.len()));
        }
        if task.difficulty > 64 {
            return Err(ChallengeError::InvalidDifficulty(task.difficulty));
        }

        let mut g = self.inner.lock().expect("ChallengeGuard lock");
        let now = Instant::now();
        g.prune_stale_connections(now);
        let key = (conn_id, task.seed_bytes.clone());

        if let Some(existing) = g.lru_cache.get(&key) {
            if let Some((hash_bits, solution)) = &existing.solved {
                if *hash_bits >= task.difficulty {
                    let mut cached = solution.clone();
                    cached.challenge_id = task.challenge_id;
                    return Ok(ChallengeAdmission::Cached(cached));
                }
            }
            if let Some(in_flight_diff) = existing.max_in_flight() {
                if in_flight_diff >= task.difficulty {
                    return Ok(ChallengeAdmission::DuplicateInFlight);
                }
            }
        }

        // Enforce per-connection queue depth cap (`4`).
        let queued = g.conn_queued.get(&conn_id).copied().unwrap_or(0);
        if queued >= CHALLENGE_MAX_QUEUED {
            return Err(ChallengeError::QueueFull);
        }

        // Enforce per-connection rolling rate limit (`30 / 60 s`).
        let ts_q = g.conn_timestamps.entry(conn_id).or_default();
        if ts_q.len() >= CHALLENGE_RATE_LIMIT_PER_MIN {
            return Err(ChallengeError::RateLimited);
        }
        ts_q.push_back(now);
        *g.conn_queued.entry(conn_id).or_insert(0) += 1;

        // Deduplicate any prior LRU slot for `key` (e.g. upgrading to higher difficulty) and
        // preserve any concurrent lower-difficulty in-flight entries so cancelling the older
        // solve cannot wipe out the newly admitted upgrade.
        let mut prior_in_flight = g
            .lru_cache
            .remove(&key)
            .map(|e| e.in_flight)
            .unwrap_or_default();
        prior_in_flight.push(task.difficulty);

        g.lru_order.retain(|k| k != &key);
        while g.lru_order.len() >= CHALLENGE_LRU_CAP {
            if let Some(evicted) = g.lru_order.pop_front() {
                g.lru_cache.remove(&evicted);
            }
        }
        g.lru_order.push_back(key.clone());
        g.lru_cache.insert(
            key,
            CacheEntry {
                in_flight: prior_in_flight,
                solved: None,
            },
        );

        Ok(ChallengeAdmission::Solve)
    }

    /// Marks an admitted challenge complete, caching `solution` if solved and decrementing queue depth.
    pub fn finish(&self, conn_id: u64, seed_bytes: &[u8], solution: Option<ChallengeSolution>) {
        self.finish_inner(conn_id, seed_bytes, None, solution);
    }

    /// Marks an admitted challenge with explicit `difficulty` complete, removing that exact
    /// difficulty from the in-flight set even when difficulty upgrades complete out of order.
    pub fn finish_with_difficulty(
        &self,
        conn_id: u64,
        seed_bytes: &[u8],
        difficulty: u64,
        solution: Option<ChallengeSolution>,
    ) {
        self.finish_inner(conn_id, seed_bytes, Some(difficulty), solution);
    }

    /// Explicitly drops all per-connection tracking maps when a connection closes.
    pub fn remove_connection(&self, conn_id: u64) {
        let mut g = self.inner.lock().expect("ChallengeGuard lock");
        g.conn_queued.remove(&conn_id);
        g.conn_timestamps.remove(&conn_id);
        g.lru_order.retain(|(cid, _)| *cid != conn_id);
        g.lru_cache.retain(|(cid, _), _| *cid != conn_id);
    }

    fn finish_inner(
        &self,
        conn_id: u64,
        seed_bytes: &[u8],
        difficulty_hint: Option<u64>,
        solution: Option<ChallengeSolution>,
    ) {
        let mut g = self.inner.lock().expect("ChallengeGuard lock");
        if let Some(q) = g.conn_queued.get_mut(&conn_id) {
            *q = q.saturating_sub(1);
            if *q == 0 {
                g.conn_queued.remove(&conn_id);
            }
        }
        let now = Instant::now();
        g.prune_stale_connections(now);

        let key = (conn_id, seed_bytes.to_vec());
        let mut remove_entry = false;
        if let Some(entry) = g.lru_cache.get_mut(&key) {
            if let Some(sol) = solution {
                let hash_bits = solution_leading_zero_bits(&sol);
                let removed_idx = if let Some(d) = difficulty_hint {
                    entry.in_flight.iter().position(|&x| x == d)
                } else {
                    // Prefer the highest in-flight difficulty satisfied by `hash_bits`, else oldest.
                    entry
                        .in_flight
                        .iter()
                        .rposition(|&x| hash_bits >= x)
                        .or_else(|| (!entry.in_flight.is_empty()).then_some(0))
                };
                let matched_diff = removed_idx.map(|i| entry.in_flight.remove(i));
                let satisfies = matched_diff.is_none_or(|d| hash_bits >= d);
                let better_than_prev = entry
                    .solved
                    .as_ref()
                    .is_none_or(|(prev_bits, _)| hash_bits >= *prev_bits);
                if satisfies && better_than_prev {
                    entry.solved = Some((hash_bits, sol));
                }
                if entry.in_flight.is_empty() && entry.solved.is_none() {
                    remove_entry = true;
                }
            } else {
                // Cancelled or failed: remove only this attempt's in-flight slot so a concurrent
                // higher-difficulty upgrade on the same seed stays tracked.
                if let Some(d) = difficulty_hint {
                    if let Some(pos) = entry.in_flight.iter().position(|&x| x == d) {
                        entry.in_flight.remove(pos);
                    }
                } else if !entry.in_flight.is_empty() {
                    entry.in_flight.remove(0);
                }
                if entry.in_flight.is_empty() && entry.solved.is_none() {
                    remove_entry = true;
                }
            }
        }

        if remove_entry {
            g.lru_cache.remove(&key);
            g.lru_order.retain(|k| k != &key);
        }
    }
}

/// Counts leading zero bits in a 32-byte BLAKE3 digest.
pub fn leading_zero_bits(bytes: &[u8; 32]) -> u64 {
    let mut total = 0u64;
    for &b in bytes {
        if b == 0 {
            total += 8;
        } else {
            total += u64::from(b.leading_zeros());
            break;
        }
    }
    total
}

/// Verifies a `pearl.challenge` `(seed, nonce)` solution on CPU using standard unkeyed BLAKE3.
pub fn verify_challenge_solution_cpu(
    seed_bytes: &[u8],
    nonce: u64,
    difficulty: u64,
) -> Result<[u8; 32], ChallengeError> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(seed_bytes);
    hasher.update(&nonce.to_le_bytes());
    let hash = *hasher.finalize().as_bytes();
    let bits = leading_zero_bits(&hash);
    if bits < difficulty {
        return Err(ChallengeError::CpuVerifyFailed {
            nonce,
            actual_bits: bits,
            required_bits: difficulty,
        });
    }
    Ok(hash)
}

/// GPU BLAKE3 `pearl.challenge` runner launching `prl_challenge_blake3_search`.
#[derive(Default)]
pub struct GpuChallengeRunner {
    guard: ChallengeGuard,
    /// `(window start, GPU time spent)` for the current [`RATE_WINDOW`].
    budget: Mutex<Option<(Instant, Duration)>>,
}

impl GpuChallengeRunner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn guard(&self) -> &ChallengeGuard {
        &self.guard
    }

    /// GPU time still available for challenges in the current [`RATE_WINDOW`].
    fn remaining_budget(&self, now: Instant) -> Duration {
        let mut budget = self.budget.lock().expect("challenge budget lock");
        let (start, spent) = budget.unwrap_or((now, Duration::ZERO));
        let expired = now.saturating_duration_since(start) >= RATE_WINDOW;
        let current = if expired { (now, Duration::ZERO) } else { (start, spent) };
        *budget = Some(current);
        CHALLENGE_TIME_BUDGET.saturating_sub(current.1)
    }

    fn charge_budget(&self, used: Duration) {
        if let Some((_, spent)) = self.budget.lock().expect("challenge budget lock").as_mut() {
            *spent = spent.saturating_add(used);
        }
    }

    /// Solves `task` on `dev`, spending at most [`CHALLENGE_TIME_BUDGET`] per [`RATE_WINDOW`]
    /// across all challenges. Returns `Ok(None)` when cancelled or out of time.
    pub fn solve_on_gpu(
        &self,
        dev: &dyn GpuDevice,
        challenge_mod: ModuleHandle,
        stream: StreamHandle,
        task: &ChallengeTask,
        cancel: &CancellationToken,
    ) -> Result<Option<ChallengeSolution>, ChallengeError> {
        let started = Instant::now();
        let deadline = started + self.remaining_budget(started);
        let result = self.solve_until(dev, challenge_mod, stream, task, cancel, deadline);
        self.charge_budget(started.elapsed());
        if matches!(result, Ok(None)) && !cancel.is_cancelled() {
            tracing::warn!(
                difficulty = task.difficulty,
                "gave up on pool challenge: per-minute GPU time budget used; resuming mining"
            );
        }
        result
    }

    /// Searches with `prl_challenge_blake3_search` until solved, cancelled, or `deadline`, with
    /// mandatory CPU `blake3` verification before returning a solution.
    fn solve_until(
        &self,
        dev: &dyn GpuDevice,
        challenge_mod: ModuleHandle,
        stream: StreamHandle,
        task: &ChallengeTask,
        cancel: &CancellationToken,
        deadline: Instant,
    ) -> Result<Option<ChallengeSolution>, ChallengeError> {
        if task.seed_bytes.is_empty() || task.seed_bytes.len() > 256 {
            return Err(ChallengeError::InvalidSeedLen(task.seed_bytes.len()));
        }
        if task.difficulty > 64 {
            return Err(ChallengeError::InvalidDifficulty(task.difficulty));
        }

        if cancel.is_cancelled() || Instant::now() >= deadline {
            return Ok(None);
        }

        let func = dev.get_function(challenge_mod, "prl_challenge_blake3_search")?;

        struct ChallengeGpuResources<'a> {
            dev: &'a dyn GpuDevice,
            stream: StreamHandle,
            seed_buf: Option<tominer_hal::DeviceBuf>,
            cancel_pinned: Option<tominer_hal::PinnedBuf>,
            found_buf: Option<tominer_hal::DeviceBuf>,
            out_nonce_buf: Option<tominer_hal::DeviceBuf>,
            out_hash_buf: Option<tominer_hal::DeviceBuf>,
            done_event: Option<tominer_hal::EventHandle>,
        }

        impl Drop for ChallengeGpuResources<'_> {
            fn drop(&mut self) {
                // Signal any in-flight challenge kernel to exit and synchronize `stream` before
                // freeing device/pinned buffers so early cancel or event errors never cause a
                // GPU use-after-free.
                if let Some(buf) = self.cancel_pinned {
                    if !buf.host_ptr.is_null() {
                        // SAFETY: `cancel_pinned.host_ptr` is a valid 64-byte aligned host-pinned
                        // buffer still owned by `self` until freed below.
                        let cancel_atomic = unsafe { &*(buf.host_ptr as *const AtomicU32) };
                        cancel_atomic.store(1, Ordering::Release);
                    }
                }
                let _ = self.dev.stream_synchronize(self.stream);
                // SAFETY: `self.stream` was synchronized above; each `Option::take` ensures
                // every handle owned by `ChallengeGpuResources` is released at most once.
                unsafe {
                    if let Some(ev) = self.done_event.take() {
                        let _ = self.dev.destroy_event(ev);
                    }
                    if let Some(buf) = self.out_hash_buf.take() {
                        let _ = self.dev.free_device(buf);
                    }
                    if let Some(buf) = self.out_nonce_buf.take() {
                        let _ = self.dev.free_device(buf);
                    }
                    if let Some(buf) = self.found_buf.take() {
                        let _ = self.dev.free_device(buf);
                    }
                    if let Some(buf) = self.cancel_pinned.take() {
                        let _ = self.dev.free_pinned_mapped(buf);
                    }
                    if let Some(buf) = self.seed_buf.take() {
                        let _ = self.dev.free_device(buf);
                    }
                }
            }
        }

        let mut res = ChallengeGpuResources {
            dev,
            stream,
            seed_buf: None,
            cancel_pinned: None,
            found_buf: None,
            out_nonce_buf: None,
            out_hash_buf: None,
            done_event: None,
        };
        let seed_buf = dev.alloc_device(256, 64)?;
        res.seed_buf = Some(seed_buf);
        let cancel_pinned = dev.alloc_pinned_mapped(64)?;
        res.cancel_pinned = Some(cancel_pinned);
        let found_buf = dev.alloc_device(4, 64)?;
        res.found_buf = Some(found_buf);
        let out_nonce_buf = dev.alloc_device(8, 64)?;
        res.out_nonce_buf = Some(out_nonce_buf);
        let out_hash_buf = dev.alloc_device(32, 64)?;
        res.out_hash_buf = Some(out_hash_buf);
        let done_event = dev.create_event(false)?;
        res.done_event = Some(done_event);

        // SAFETY: `cancel_pinned.host_ptr` is a valid 64-byte aligned host-pinned buffer.
        let cancel_atomic = unsafe { &*(cancel_pinned.host_ptr as *const AtomicU32) };
        cancel_atomic.store(0, Ordering::Release);

        if cancel.is_cancelled() {
            return Ok(None);
        }

        dev.memcpy_htod(seed_buf, &task.seed_bytes)?;
        dev.memset_d32_async(found_buf, 0, 1, stream)?;

        let threads_per_batch = (CHALLENGE_GRID_X as u64) * (CHALLENGE_BLOCK_X as u64);
        let nonces_per_batch = threads_per_batch * NONCES_PER_THREAD_BATCH;
        let mut nonce_start: u64 = 0;

        loop {
            if cancel.is_cancelled() || Instant::now() >= deadline {
                cancel_atomic.store(1, Ordering::Release);
                return Ok(None);
            }

            let mut p_seed = seed_buf.ptr;
            let mut seed_len = task.seed_bytes.len() as u32;
            let mut diff = task.difficulty as u32;
            let mut n_start = nonce_start;
            let mut n_per_thread = NONCES_PER_THREAD_BATCH;
            let mut p_cancel = cancel_pinned.device_ptr;
            let mut p_found = found_buf.ptr;
            let mut p_nonce = out_nonce_buf.ptr;
            let mut p_hash = out_hash_buf.ptr;

            let mut args: [*mut c_void; 9] = [
                (&mut p_seed as *mut u64).cast(),
                (&mut seed_len as *mut u32).cast(),
                (&mut diff as *mut u32).cast(),
                (&mut n_start as *mut u64).cast(),
                (&mut n_per_thread as *mut u64).cast(),
                (&mut p_cancel as *mut u64).cast(),
                (&mut p_found as *mut u64).cast(),
                (&mut p_nonce as *mut u64).cast(),
                (&mut p_hash as *mut u64).cast(),
            ];

            // SAFETY: `args` matches `prl_challenge_blake3_search(const uint8_t*, uint32_t, uint32_t, uint64_t, uint64_t, const uint32_t*, uint32_t*, uint64_t*, uint8_t*)`.
            unsafe {
                dev.launch_kernel(
                    func,
                    LaunchDims::linear(CHALLENGE_GRID_X, CHALLENGE_BLOCK_X),
                    0,
                    stream,
                    &mut args,
                )?;
            }
            dev.event_record(done_event, stream)?;
            while !dev.event_query(done_event)? {
                if cancel.is_cancelled() {
                    cancel_atomic.store(1, Ordering::Release);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            if cancel.is_cancelled() {
                return Ok(None);
            }

            let mut found_bytes = [0u8; 4];
            dev.memcpy_dtoh(&mut found_bytes, found_buf)?;
            if u32::from_le_bytes(found_bytes) != 0 {
                let mut nonce_bytes = [0u8; 8];
                let mut gpu_hash = [0u8; 32];
                dev.memcpy_dtoh(&mut nonce_bytes, out_nonce_buf)?;
                dev.memcpy_dtoh(&mut gpu_hash, out_hash_buf)?;
                let nonce = u64::from_le_bytes(nonce_bytes);

                let cpu_hash =
                    verify_challenge_solution_cpu(&task.seed_bytes, nonce, task.difficulty)?;
                if cpu_hash != gpu_hash {
                    return Err(ChallengeError::CpuVerifyFailed {
                        nonce,
                        actual_bits: leading_zero_bits(&cpu_hash),
                        required_bits: task.difficulty,
                    });
                }

                return Ok(Some(ChallengeSolution {
                    challenge_id: task.challenge_id,
                    seed_hex: task.seed_hex.clone(),
                    nonce,
                    hash_hex: hex::encode(cpu_hash),
                }));
            }

            let Some(next_start) = next_nonce_batch_start(nonce_start, nonces_per_batch) else {
                // Entire 64-bit nonce space exhausted without finding a match (possible at diff 64).
                return Ok(None);
            };
            nonce_start = next_start;
        }
    }
}

#[inline]
const fn next_nonce_batch_start(nonce_start: u64, nonces_per_batch: u64) -> Option<u64> {
    nonce_start.checked_add(nonces_per_batch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tominer_hal::{mock::MockBackend, ComputeBackend, StreamPriority};

    fn make_task(id: u64, seed: &[u8], difficulty: u64) -> ChallengeTask {
        ChallengeTask {
            challenge_id: id,
            seed_hex: hex::encode(seed),
            seed_bytes: seed.to_vec(),
            difficulty,
        }
    }

    #[test]
    fn challenge_guard_checks_difficulty_rewrites_challenge_id_and_prunes_lru() {
        let guard = ChallengeGuard::new();
        let seed = b"challenge-seed-v1";
        let t1 = make_task(10, seed, 8);
        assert_eq!(guard.admit(1, &t1).unwrap(), ChallengeAdmission::Solve);

        // Build a synthetic solution with exactly 12 leading zero bits (0x00, 0x0F, ...).
        let mut hash_12 = [0xFFu8; 32];
        hash_12[0] = 0x00;
        hash_12[1] = 0x0F;
        let sol = ChallengeSolution {
            challenge_id: 10,
            seed_hex: t1.seed_hex.clone(),
            nonce: 42,
            hash_hex: hex::encode(hash_12),
        };
        guard.finish(1, seed, Some(sol));

        // Same seed at difficulty <= 12 returns cached solution with updated challenge_id.
        let t2 = make_task(11, seed, 12);
        match guard.admit(1, &t2).unwrap() {
            ChallengeAdmission::Cached(c) => {
                assert_eq!(c.challenge_id, 11);
                assert_eq!(c.nonce, 42);
            }
            other => panic!("expected Cached with rewritten challenge_id, got {other:?}"),
        }

        // Same seed at higher difficulty (16 > 12) must NOT return the under-difficulty cache.
        let t3 = make_task(12, seed, 16);
        assert_eq!(guard.admit(1, &t3).unwrap(), ChallengeAdmission::Solve);

        // Cancelling (finish(_, None)) prunes `lru_order` cleanly (zero duplicate entries).
        guard.finish(1, seed, None);
        {
            let g = guard.inner.lock().unwrap();
            assert!(!g.lru_order.iter().any(|k| k == &(1, seed.to_vec())));
            assert!(!g.lru_cache.contains_key(&(1, seed.to_vec())));
        }
    }

    #[test]
    fn challenge_guard_prunes_conn_maps_and_handles_upgrade_cancel_race() {
        let guard = ChallengeGuard::new();
        let seed = b"upgrade-race-seed";

        // Admit diff=8, then concurrent upgrade diff=16 on same seed.
        assert_eq!(
            guard.admit(7, &make_task(1, seed, 8)).unwrap(),
            ChallengeAdmission::Solve
        );
        assert_eq!(
            guard.admit(7, &make_task(2, seed, 16)).unwrap(),
            ChallengeAdmission::Solve
        );

        // Older diff=8 attempt cancels -> must NOT evict active diff=16 in-flight entry!
        guard.finish(7, seed, None);
        assert_eq!(
            guard.admit(7, &make_task(3, seed, 16)).unwrap(),
            ChallengeAdmission::DuplicateInFlight
        );

        // Diff=16 finishes with a 16-bit solution -> cached properly and conn_queued pruned!
        let mut hash_16 = [0xFFu8; 32];
        hash_16[0] = 0x00;
        hash_16[1] = 0x00;
        let sol_16 = ChallengeSolution {
            challenge_id: 2,
            seed_hex: hex::encode(seed),
            nonce: 99,
            hash_hex: hex::encode(hash_16),
        };
        guard.finish(7, seed, Some(sol_16));

        match guard.admit(7, &make_task(4, seed, 16)).unwrap() {
            ChallengeAdmission::Cached(c) => {
                assert_eq!(c.challenge_id, 4);
                assert_eq!(c.nonce, 99);
            }
            other => panic!("expected Cached(sol_16) after upgrade finish, got {other:?}"),
        }

        {
            let g = guard.inner.lock().unwrap();
            assert!(
                !g.conn_queued.contains_key(&7),
                "conn_queued entry must be pruned once queue depth returns to 0"
            );
        }

        guard.remove_connection(7);
        {
            let g = guard.inner.lock().unwrap();
            assert!(!g.conn_timestamps.contains_key(&7));
            assert!(!g.lru_cache.contains_key(&(7, seed.to_vec())));
            assert!(!g.lru_order.iter().any(|(cid, _)| *cid == 7));
        }
    }

    #[test]
    fn gpu_challenge_batch_step_terminates_without_u64_wraparound() {
        let nonces_per_batch =
            (CHALLENGE_GRID_X as u64) * (CHALLENGE_BLOCK_X as u64) * NONCES_PER_THREAD_BATCH;
        assert_eq!(0u64.wrapping_sub(nonces_per_batch) % nonces_per_batch, 0);
        let last_start = u64::MAX - nonces_per_batch + 1;
        assert_eq!(next_nonce_batch_start(0, nonces_per_batch), Some(nonces_per_batch));
        assert_eq!(next_nonce_batch_start(last_start, nonces_per_batch), None);
    }

    #[test]
    fn challenge_budget_is_capped_per_window_and_then_refills() {
        let runner = GpuChallengeRunner::new();
        let t0 = Instant::now();
        assert_eq!(runner.remaining_budget(t0), CHALLENGE_TIME_BUDGET);

        runner.charge_budget(Duration::from_secs(3));
        assert_eq!(
            runner.remaining_budget(t0 + Duration::from_secs(10)),
            CHALLENGE_TIME_BUDGET - Duration::from_secs(3)
        );

        runner.charge_budget(CHALLENGE_TIME_BUDGET);
        assert_eq!(runner.remaining_budget(t0 + Duration::from_secs(20)), Duration::ZERO);
        assert_eq!(runner.remaining_budget(t0 + RATE_WINDOW), CHALLENGE_TIME_BUDGET);
    }

    #[test]
    fn solve_on_gpu_respects_early_cancel_before_memset() {
        let backend = MockBackend::single_rx6700xt();
        let devs = backend.enumerate_devices().unwrap();
        let dev = backend.open_device(&devs[0]).unwrap();
        let stream = dev.create_stream(StreamPriority::High).unwrap();
        let task = make_task(1, b"early-cancel-seed", 8);
        let cancel = CancellationToken::new();
        cancel.cancel();

        let runner = GpuChallengeRunner::new();
        let res = runner
            .solve_on_gpu(
                dev.as_ref(),
                tominer_hal::ModuleHandle(1),
                stream,
                &task,
                &cancel,
            )
            .expect("early cancel must return Ok(None)");
        assert!(res.is_none());
    }
}
