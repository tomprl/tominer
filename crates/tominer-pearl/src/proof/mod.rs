//! Off-hot-loop `PlainProof` verification worker and Rayon CPU `pow_ref` submission gate.

pub mod frame;
pub mod tail_patch;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use thiserror::Error;
use tominer_core::protocol::{ActiveJob, PlainProof, VerifiedShare};
use tominer_core::types::PciBusId;
use tominer_hal::HitRecord;
use tracing::{debug, warn};

use crate::pow_ref::{verify_plain_proof, VerifyError};
use crate::scheduler::StalePolicy;

pub use frame::FrozenNonceFrame;
pub use tail_patch::{decode_plain_proof_wire, encode_plain_proof_wire, MAX_COMPRESSED_PROOF_BYTES};

/// Default bounded capacity of the async GPU->CPU `CandidateHit` verification channel.
pub const DEFAULT_CANDIDATE_QUEUE_CAP: usize = 256;

/// Verifies a [`PlainProof`] against `job` and optional GPU `sample_words` via Rayon CPU `pow_ref`.
pub fn verify_candidate(
    job: &ActiveJob,
    proof: &PlainProof,
    expected_sample_words: Option<&[i32; 8]>,
) -> Result<[u8; 32], VerifyError> {
    verify_plain_proof(job, proof, expected_sample_words)
}

/// Configuration for [`ProofWorker`].
#[derive(Debug, Clone)]
pub struct ProofWorkerConfig {
    pub queue_capacity: usize,
    pub stale_policy: StalePolicy,
}

impl Default for ProofWorkerConfig {
    fn default() -> Self {
        Self {
            queue_capacity: DEFAULT_CANDIDATE_QUEUE_CAP,
            stale_policy: StalePolicy::default(),
        }
    }
}

/// Candidate hit forwarded from GPU slice completion off the hot loop to [`ProofWorker`].
#[derive(Debug, Clone)]
pub struct CandidateHit {
    pub gpu_index: u32,
    pub pci_bus_id: PciBusId,
    pub job: Arc<ActiveJob>,
    pub frame: Arc<FrozenNonceFrame>,
    pub hit_record: HitRecord,
    pub plain_proof: PlainProof,
    pub reported_hs: f64,
}

/// Outcome event emitted by [`ProofWorker`] to the pool submission bridge.
#[derive(Debug, Clone)]
pub enum ProofWorkerEvent {
    Verified(Box<VerifiedShare>),
    StaleDropped {
        gpu_index: u32,
        job_id: String,
        job_generation: u64,
        nonce: u64,
    },
    PowRefMismatch {
        gpu_index: u32,
        pci_bus_id: PciBusId,
        job_id: String,
        nonce: u64,
        detail: String,
    },
}

/// Errors while submitting a candidate hit to [`ProofWorker`].
#[derive(Debug, Error)]
pub enum ProofSubmitError {
    #[error("proof worker candidate queue is full")]
    QueueFull,

    #[error("proof worker thread has shut down")]
    Closed,
}

#[derive(Debug, Clone, Copy)]
struct RotationState {
    last_seen_gen: u64,
    gen_rotated_at: Option<Instant>,
}

impl RotationState {
    fn new(initial_gen: u64) -> Self {
        Self {
            last_seen_gen: initial_gen,
            gen_rotated_at: None,
        }
    }

    fn observe_gen(&mut self, gen: u64, now: Instant) -> (u64, Option<Instant>) {
        if gen > self.last_seen_gen {
            if self.last_seen_gen != 0 {
                self.gen_rotated_at = Some(now);
            }
            self.last_seen_gen = gen;
        }
        (self.last_seen_gen, self.gen_rotated_at)
    }
}

/// Dedicated background thread executing CPU `pow_ref` verification on candidate hits
/// before releasing verified shares to `tominer-stratum::share_writer`.
pub struct ProofWorker {
    tx: Option<mpsc::SyncSender<CandidateHit>>,
    rotation: Arc<Mutex<RotationState>>,
    join: Option<JoinHandle<()>>,
}

impl ProofWorker {
    /// Spawns the `proof-worker` OS thread.
    pub fn spawn<F>(
        config: ProofWorkerConfig,
        current_job_gen: Arc<AtomicU64>,
        on_event: F,
    ) -> std::io::Result<Self>
    where
        F: FnMut(ProofWorkerEvent) + Send + 'static,
    {
        let cap = config.queue_capacity.max(1);
        let (tx, rx) = mpsc::sync_channel::<CandidateHit>(cap);
        let initial_gen = current_job_gen.load(Ordering::Acquire);
        let rotation = Arc::new(Mutex::new(RotationState::new(initial_gen)));
        let rot_worker = Arc::clone(&rotation);
        let handle = thread::Builder::new()
            .name("proof-worker".to_string())
            .spawn(move || {
                run_proof_worker(rx, config.stale_policy, current_job_gen, rot_worker, on_event)
            })?;

        Ok(Self {
            tx: Some(tx),
            rotation,
            join: Some(handle),
        })
    }

    /// Proactively records a job-generation rotation timestamp right when the new job arrives,
    /// ensuring the stale-share grace window is anchored to actual rotation time rather than
    /// candidate arrival time.
    ///
    /// Existing callers that only bump `current_job_gen` without calling this hook remain
    /// supported via `ProofWorker`'s lightweight background generation watcher.
    pub fn notify_job_rotated(&self, new_gen: u64) {
        if let Ok(mut st) = self.rotation.lock() {
            let _ = st.observe_gen(new_gen, Instant::now());
        }
    }

    /// Returns the recorded timestamp of the most recent job-generation rotation, if any.
    pub fn last_rotation_at(&self) -> Option<Instant> {
        self.rotation.lock().ok().and_then(|st| st.gen_rotated_at)
    }

    /// Non-blocking enqueue of a GPU candidate hit. Never stalls a GPU worker stream.
    pub fn try_submit_candidate(&self, hit: CandidateHit) -> Result<(), ProofSubmitError> {
        let Some(ref tx) = self.tx else {
            return Err(ProofSubmitError::Closed);
        };
        tx.try_send(hit).map_err(|e| match e {
            mpsc::TrySendError::Full(_) => ProofSubmitError::QueueFull,
            mpsc::TrySendError::Disconnected(_) => ProofSubmitError::Closed,
        })
    }

    /// Closes the candidate queue and joins the background verification thread.
    pub fn shutdown(mut self) {
        self.tx.take();
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ProofWorker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn observe_current_gen(
    current_job_gen: &AtomicU64,
    rotation: &Mutex<RotationState>,
) -> (u64, Option<Instant>) {
    let atomic_gen = current_job_gen.load(Ordering::Acquire);
    let now = Instant::now();
    match rotation.lock() {
        Ok(mut st) => st.observe_gen(atomic_gen, now),
        Err(poisoned) => poisoned.into_inner().observe_gen(atomic_gen, now),
    }
}

fn run_proof_worker<F>(
    rx: mpsc::Receiver<CandidateHit>,
    stale_policy: StalePolicy,
    current_job_gen: Arc<AtomicU64>,
    rotation: Arc<Mutex<RotationState>>,
    mut on_event: F,
) where
    F: FnMut(ProofWorkerEvent),
{
    // Proactively poll `current_job_gen` while idle so `gen_rotated_at` tracks real job rotation
    // time (within <= 25 ms for default 5 s grace) even if callers never invoke `notify_job_rotated`.
    let poll_interval = if stale_policy.send_stales {
        (stale_policy.grace_window / 10)
            .clamp(Duration::from_millis(5), Duration::from_millis(25))
    } else {
        Duration::from_millis(50)
    };

    loop {
        let hit = match rx.recv_timeout(poll_interval) {
            Ok(hit) => hit,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = observe_current_gen(&current_job_gen, &rotation);
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };

        let (active_gen, gen_rotated_at) = observe_current_gen(&current_job_gen, &rotation);

        if stale_policy.should_drop(hit.frame.job_generation, active_gen, gen_rotated_at) {
            debug!(
                gpu = hit.gpu_index,
                job_id = %hit.frame.job_id,
                hit_gen = hit.frame.job_generation,
                active_gen,
                "dropping stale candidate hit prior to proof assembly"
            );
            on_event(ProofWorkerEvent::StaleDropped {
                gpu_index: hit.gpu_index,
                job_id: hit.frame.job_id.clone(),
                job_generation: hit.frame.job_generation,
                nonce: hit.hit_record.nonce,
            });
            continue;
        }

        match verify_plain_proof(
            &hit.job,
            &hit.plain_proof,
            Some(&hit.hit_record.sample_words),
        ) {
            Ok(_digest) => {
                on_event(ProofWorkerEvent::Verified(Box::new(VerifiedShare {
                    pci_bus_id: hit.pci_bus_id.clone(),
                    job_id: hit.frame.job_id.clone(),
                    job_generation: hit.frame.job_generation,
                    plain_proof: hit.plain_proof,
                    reported_hs: hit.reported_hs,
                })));
            }
            Err(err) => {
                warn!(
                    gpu = hit.gpu_index,
                    pci = %hit.pci_bus_id,
                    job_id = %hit.frame.job_id,
                    nonce = format!("0x{:016x}", hit.hit_record.nonce),
                    row = hit.hit_record.tile_row,
                    col = hit.hit_record.tile_col,
                    error = %err,
                    "CPU pow_ref verification gate rejected GPU candidate"
                );
                on_event(ProofWorkerEvent::PowRefMismatch {
                    gpu_index: hit.gpu_index,
                    pci_bus_id: hit.pci_bus_id.clone(),
                    job_id: hit.frame.job_id.clone(),
                    nonce: hit.hit_record.nonce,
                    detail: err.to_string(),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{a_leaf_count, b_leaf_count, nonce_leaf_index, QualifiedProfile};
    use crate::pow_ref::{
        build_dense_zero_plain_proof, compute_commitment_hash, compute_header_hash,
        compute_jackpot, compute_jackpot_hash, compute_noise_for_indices, derive_job_key,
        MiningConfiguration, ZeroMatrixMerkleTree,
    };
    use crate::scheduler::NoncePartition;
    use tominer_core::protocol::SeedDerivation;

    fn make_valid_candidate(job_gen: u64) -> CandidateHit {
        let mut header = [0u8; 76];
        header[..4].copy_from_slice(&0x2000_0000u32.to_le_bytes());
        let params = QualifiedProfile::SelfTestCompact.params();
        let cfg = MiningConfiguration::from_params(&params).unwrap();
        let job_key = derive_job_key(&header, &cfg);
        let a_tree = ZeroMatrixMerkleTree::build_zero_tree(job_key, a_leaf_count(&params) as usize);
        let b_tree = ZeroMatrixMerkleTree::build_zero_tree(job_key, b_leaf_count(&params) as usize);
        let nonce_leaf = nonce_leaf_index(&params) as usize;
        let mut easy_target = [0u8; 32];
        easy_target[2] = 0x1f;
        easy_target[3] = 0xff;
        let job = ActiveJob {
            job_generation: job_gen,
            job_id: format!("job-gen-{job_gen}"),
            header_76b: header,
            target_be: easy_target,
            clean_jobs: true,
            cert_version: 3,
            height: Some(100),
            diff: Some(1.0),
            params,
        };
        let nonce = NoncePartition::new(0, 0, 0x11).next_range(1);
        let (tile_row, tile_col) = (0u32, 0u32);
        let proof = build_dense_zero_plain_proof(
            &params, &a_tree, &b_tree, nonce_leaf, nonce, tile_row, tile_col,
        )
        .unwrap();
        let commitment = compute_commitment_hash(
            &job_key,
            &proof.a.proof.root,
            &proof.bt.proof.root,
            params.m,
            params.n,
            SeedDerivation::Salted,
        );
        let a_rows: Vec<usize> = (0..16).collect();
        let b_cols: Vec<usize> = (0..16).collect();
        let (na, nbt) = compute_noise_for_indices(
            params.k as usize,
            params.rank as usize,
            commitment,
            &a_rows,
            &b_cols,
        );
        let zeros = vec![vec![0i8; params.k as usize]; 16];
        let jp = compute_jackpot(16, 16, params.k as usize, 128, &zeros, &zeros, &na, &nbt);
        let digest = compute_jackpot_hash(&jp, &commitment.1);
        let mut sample_words = [0i32; 8];
        for i in 0..8 {
            sample_words[i] = jp[i] as i32;
        }
        let frame = Arc::new(FrozenNonceFrame {
            job_generation: job_gen,
            job_id: job.job_id.clone(),
            header_hash: compute_header_hash(&header),
            params,
            root_a: proof.a.proof.root,
            root_b: proof.bt.proof.root,
        });
        CandidateHit {
            gpu_index: 0,
            pci_bus_id: PciBusId::parse("0000:09:00.0").unwrap(),
            job: Arc::new(job),
            frame,
            hit_record: HitRecord {
                nonce,
                tile_row,
                tile_col,
                ticket_digest: digest,
                sample_words,
                job_gen,
                _pad: 0,
            },
            plain_proof: proof,
            reported_hs: 1.0,
        }
    }

    #[test]
    fn stale_grace_window_tracks_actual_rotation_time_not_candidate_arrival() {
        // Pre-build both candidates before starting timers so debug-mode CPU contention never
        // causes candidate construction time to exceed the grace window.
        let stale_hit = make_valid_candidate(1);
        let within_grace_hit = make_valid_candidate(2);

        let current_gen = Arc::new(AtomicU64::new(1));
        let (ev_tx, ev_rx) = mpsc::channel();
        let grace = Duration::from_millis(250);
        let worker = ProofWorker::spawn(
            ProofWorkerConfig {
                queue_capacity: 8,
                stale_policy: StalePolicy {
                    send_stales: true,
                    grace_window: grace,
                },
            },
            Arc::clone(&current_gen),
            move |ev| {
                let _ = ev_tx.send(ev);
            },
        )
        .expect("spawn ProofWorker");

        // Rotate job generation 1 -> 2 with ZERO candidates arriving during the grace window.
        current_gen.store(2, Ordering::Release);
        // Sleep past grace window before submitting a stale gen-1 candidate.
        std::thread::sleep(Duration::from_millis(360));

        assert!(
            worker.last_rotation_at().is_some(),
            "background watcher must have recorded gen 1 -> 2 rotation proactively"
        );

        worker.try_submit_candidate(stale_hit).unwrap();
        let ev = ev_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            matches!(ev, ProofWorkerEvent::StaleDropped { job_generation: 1, .. }),
            "gen-1 candidate arriving after grace window must be dropped, got {ev:?}"
        );

        // Now test explicit `notify_job_rotated` and candidate arriving immediately within grace.
        current_gen.store(3, Ordering::Release);
        worker.notify_job_rotated(3);
        worker.try_submit_candidate(within_grace_hit).unwrap();
        let ev2 = ev_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            matches!(ev2, ProofWorkerEvent::Verified(_)),
            "gen-2 candidate arriving immediately after gen-3 rotation must pass grace window, got {ev2:?}"
        );

        worker.shutdown();
    }
}
