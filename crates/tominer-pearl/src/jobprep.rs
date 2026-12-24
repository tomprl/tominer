//! Tier-1 GPU PearlHash Jobprep, Merkle Commitment & Low-Rank Noise Expansion (`tominer-pearl`).
//!
//! Offloads `8,192 B` zero-CV precomputation, `A`/`B_T` zero-matrix Merkle leaf CVs and binary
//! tree folding (with exact `pearl-blake3` odd-node promotion), once-per-job `B_tensor` expansion,
//! and per-nonce `A_tensor` low-rank noise expansion directly to GPU global memory.

use std::ffi::c_void;

use thiserror::Error;
use tominer_core::protocol::{
    PearlMiningParams, PeriodicPatternSpec, PlainProof, SeedDerivation, MIN_PEARL_RANK,
};
use tominer_hal::{DeviceBuf, GpuDevice, HalError, LaunchDims, ModuleHandle, StreamHandle};

use crate::params::{
    a_leaf_count, b_leaf_count, nonce_leaf_index, validate_params, MERKLE_CHUNK_BYTES,
    MERKLE_STREAM_SLAB_LEAVES, MERKLE_STREAM_SLAB_LOG2, ZERO_SEED_CHUNKS,
};

pub(crate) fn is_mock_device(dev: &dyn GpuDevice) -> bool {
    dev.identity().name.starts_with("Mock ")
}
use crate::pow_ref::{
    blake3_keyed_chunk_cv, blake3_keyed_const_chunk_cv, blake3_keyed_parent_cv,
    build_dense_const_plain_proof_with_config, compute_commitment_hash, compute_const_cv_cache,
    compute_const_leaf_range_parallel_bytes, compute_header_hash, derive_job_key,
    encode_nonce_leaf, fold_merkle_tree, merkle_level_len, words_to_bytes_le, MiningConfiguration,
    NonceSpineCache, PeriodicPattern, VerifyError, ZeroCvCache, ZeroMatrixMerkleTree,
};

/// Maximum node count at `cut_level` downloaded to the host in compact live-mining mode (`<= 64 KiB`
/// per top level, cutting per-job host RAM from `~530 MiB` to `< 300 KiB` with `<= 2 ms` lazy open).
const SPARSE_TOP_LEVEL_CUT: usize = 2_048;

/// Dynamic shared memory requirement for the `128x384` `1x8`-warp compact128 GEMM CTA
/// (`101,376 B` = exact `99 KiB`: `98,304 B` 2x barrier-fused payload + `3,072 B` upward
/// 4 KiB-alignment slack for Blackwell `sm_120`, where `dyn_smem` starts at `0x0400`).
pub const COMPACT128_CTA_SMEM_BYTES: usize = 101_376;

/// Dynamic shared memory requirement for the Turing (`sm_75`) `128x256` `1x8`-warp compact128 CTA
/// (`61,440 B` = `60 KiB`: `57,472 B` planar `U_B` + `U_A` + ping-pong `A_stage` + alignment slack,
/// well within Turing's `64 KiB` opt-in limit).
pub const COMPACT128_SM75_CTA_SMEM_BYTES: usize = 61_440;

/// Options controlling [`prepare_gpu_job_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobPrepOptions {
    /// Block/job consensus `cert_version` (`<= 3`).
    pub cert_version: u32,
    /// When `true` (Tier-1 startup self-test ONLY), downloads all leaf CVs and cross-checks GPU
    /// Merkle folding against CPU `fold_merkle_tree`. Disabled during live mining (`false`).
    pub verify_merkle_parity: bool,
    /// Optional explicit row pattern override (e.g. strided 16-row `PeriodicPatternSpec`).
    pub rows_pattern_spec: Option<PeriodicPatternSpec>,
    /// Optional explicit col pattern override (e.g. strided 12-col `PeriodicPatternSpec`).
    pub cols_pattern_spec: Option<PeriodicPatternSpec>,
    /// Use `P0-1` rank-128 compact basis buffer sizing (`U_A`, `U_B`) instead of dense `N * K`.
    pub compact128: bool,
    /// Use rank-128 basis-only allocation (`U_A`, `U_B`, skipping dense `noise_b_t` expansion)
    /// for backends such as AMD RDNA2 basis-gather (`prl_gemm_rdna2_dot4_basis_slice` /
    /// `prl_gemm_rdna2_dot4_basis_strided_8x16`) without requiring strided `16x12` `compact128`
    /// geometry.
    pub basis_only: bool,
    /// Use constant `base_fill = +63` (`0x3F`) matrix base fill (enables SWAR unsigned `[0..63]`
    /// difference packing on RDNA2 strided `8x16` as well as CUDA `compact128`).
    pub use_base_fill_63: bool,
}

impl Default for JobPrepOptions {
    fn default() -> Self {
        Self {
            cert_version: 3,
            verify_merkle_parity: false,
            rows_pattern_spec: None,
            cols_pattern_spec: None,
            compact128: false,
            basis_only: false,
            use_base_fill_63: false,
        }
    }
}

/// Device buffer sizing breakdown for the `P0-1` rank-128 basis-resident pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Compact128BufferLayout {
    pub batch_nonces: u32,
    pub search_m: u32,
    pub n: u32,
    pub k: u32,
    pub u_a_bytes: usize,
    pub u_b_bytes: usize,
    pub pairs_a_bytes: usize,
    pub pairs_b_bytes: usize,
    pub schedule_b_bytes: usize,
    pub schedule_joint_bytes: usize,
    /// Factored `W_0 = lo8(U_A * G^s)` bytes (`batch * search_m * k`, exact `ldmatrix` swizzled layout).
    pub w0_bytes: usize,
    /// Sparse carry `c = (U_A * G^s - W_0) >> 8` list bytes (`batch * (search_m/128) * (k/128) * 8 * 64 * 4`).
    pub ov_bytes: usize,
}

impl Compact128BufferLayout {
    /// Computes checked `P0-1` buffer sizes for `(params, batch_nonces)`.
    pub fn compute(params: &PearlMiningParams, batch_nonces: u32) -> Result<Self, JobPrepError> {
        validate_params(params).map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
        if params.rank != MIN_PEARL_RANK {
            return Err(JobPrepError::InvalidGeometry(format!(
                "compact128 requires rank={}, got {}",
                MIN_PEARL_RANK, params.rank
            )));
        }
        if batch_nonces == 0 {
            return Err(JobPrepError::InvalidGeometry(
                "compact128 batch_nonces must be >= 1".into(),
            ));
        }
        let search_m = params.search_m();
        let rank = params.rank as usize;
        let batch = batch_nonces as usize;
        let k = params.k as usize;
        let n = params.n as usize;

        let u_a_bytes = batch
            .checked_mul(search_m as usize)
            .and_then(|v| v.checked_mul(rank))
            .ok_or_else(|| JobPrepError::InvalidGeometry("compact128 u_a overflow".into()))?;
        let u_b_bytes = n
            .checked_mul(rank)
            .ok_or_else(|| JobPrepError::InvalidGeometry("compact128 u_b overflow".into()))?;
        let pairs_b_bytes = k
            .checked_mul(2)
            .ok_or_else(|| JobPrepError::InvalidGeometry("compact128 pairs_b overflow".into()))?;
        let pairs_a_bytes = batch
            .checked_mul(pairs_b_bytes)
            .ok_or_else(|| JobPrepError::InvalidGeometry("compact128 pairs_a overflow".into()))?;
        let schedule_b_bytes = k
            .checked_add(256)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| JobPrepError::InvalidGeometry("compact128 sched_b overflow".into()))?;
        let schedule_joint_bytes = batch
            .checked_mul(schedule_b_bytes)
            .ok_or_else(|| {
                JobPrepError::InvalidGeometry("compact128 sched_joint overflow".into())
            })?;
        let w0_bytes = 64usize;
        let ov_bytes = 64usize;

        Ok(Self {
            batch_nonces,
            search_m,
            n: params.n,
            k: params.k,
            u_a_bytes,
            u_b_bytes,
            pairs_a_bytes,
            pairs_b_bytes,
            schedule_b_bytes,
            schedule_joint_bytes,
            w0_bytes,
            ov_bytes,
        })
    }

    /// Total global device memory (bytes) required across all `compact128` basis & factored buffers.
    pub const fn total_device_bytes(&self) -> usize {
        self.u_a_bytes
            .saturating_add(self.u_b_bytes)
            .saturating_add(self.pairs_a_bytes)
            .saturating_add(self.pairs_b_bytes)
            .saturating_add(self.schedule_b_bytes)
            .saturating_add(self.schedule_joint_bytes)
            .saturating_add(self.w0_bytes)
            .saturating_add(self.ov_bytes)
    }

    /// Returns CTA dynamic shared memory required (`101,376 B` = exact `99 KiB`, including `sm_120` alignment slack).
    pub const fn smem_bytes_per_cta() -> usize {
        COMPACT128_CTA_SMEM_BYTES
    }
}

/// Validates that `(config, params)` satisfies all `P0-1`/`P0-2` compact128 CTA invariants:
/// - `sm_80+` `128x384`: `search_m % 128 == 0`, `n % 384 == 0`, `k % 128 == 0`, `rank == 128`, strided `16x12`.
/// - `sm_75` `128x256`: `search_m % 128 == 0`, `n % 256 == 0`, `k % 128 == 0`, `rank == 128`, strided `16x8`.
pub fn validate_compact128_geometry(
    config: &MiningConfiguration,
    params: &PearlMiningParams,
) -> Result<(), JobPrepError> {
    validate_params(params).map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
    if params.rank != MIN_PEARL_RANK || (config.rank as u32) != MIN_PEARL_RANK {
        return Err(JobPrepError::InvalidGeometry(format!(
            "compact128 requires rank == {} (got {}/{})",
            MIN_PEARL_RANK, params.rank, config.rank
        )));
    }
    if params.search_m() < 128 || params.search_m() % 128 != 0 {
        return Err(JobPrepError::InvalidGeometry(format!(
            "compact128 requires search_m={} >= 128 and divisible by 128",
            params.search_m()
        )));
    }
    if params.k < 2048 || params.k % 128 != 0 {
        return Err(JobPrepError::InvalidGeometry(format!(
            "compact128 requires k={} >= 2048 and divisible by 128",
            params.k
        )));
    }
    let is_16x12 = config.rows_pattern == PeriodicPattern::strided_16_rows()
        && config.cols_pattern == PeriodicPattern::strided_12_cols();
    let is_turing_16x8 = config.rows_pattern == PeriodicPattern::strided_16_rows()
        && config.cols_pattern == PeriodicPattern::strided_turing_8_cols();
    if is_16x12 {
        if params.n < 384 || params.n % 384 != 0 {
            return Err(JobPrepError::InvalidGeometry(format!(
                "compact128 (16x12) requires n={} >= 384 and divisible by 384",
                params.n
            )));
        }
    } else if is_turing_16x8 {
        if params.n < 256 || params.n % 256 != 0 {
            return Err(JobPrepError::InvalidGeometry(format!(
                "compact128 (Turing 16x8) requires n={} >= 256 and divisible by 256",
                params.n
            )));
        }
    } else {
        return Err(JobPrepError::InvalidGeometry(
            "compact128 requires canonical strided 16x12 or Turing 16x8 PeriodicPatterns".into(),
        ));
    }
    Ok(())
}

/// Errors during Tier-1 GPU job preparation or per-nonce noise expansion.
#[derive(Debug, Error)]
pub enum JobPrepError {
    #[error("invalid Pearl mining geometry: {0}")]
    InvalidGeometry(String),

    #[error("GPU HAL error during jobprep: {0}")]
    Hal(#[from] HalError),

    #[error("proof verification/construction error: {0}")]
    Verify(#[from] VerifyError),

    #[error("GPU Merkle parity mismatch against CPU reference: {0}")]
    MerkleParity(String),
}

/// GPU buffers, precomputed `ZeroMatrixMerkleTree`s, and per-job `B_tensor` noise allocation
/// retained for the lifetime of an active mining job on a single GPU.
pub struct PreparedGpuJob {
    pub header_hash: [u8; 32],
    pub job_key: [u8; 32],
    pub params: PearlMiningParams,
    pub config: MiningConfiguration,
    pub a_tree: ZeroMatrixMerkleTree,
    pub b_tree: ZeroMatrixMerkleTree,
    pub root_a: [u8; 32],
    pub root_b: [u8; 32],
    pub b_noise_seed: [u8; 32],
    pub zero_cv_cache: ZeroCvCache,
    pub nonce_leaf_idx: usize,
    pub cert_version: u32,
    pub compact128: bool,
    pub basis_only: bool,
    /// Constant base matrix fill entry (`0i8` for standard dense/HIP/Turing lanes, `63i8` (`0x3F`)
    /// when `compact128` is enabled).
    pub base_fill: i8,
    pub noise_a_buf: DeviceBuf,
    pub noise_b_t_buf: DeviceBuf,
    pub a_noise_seed_buf: DeviceBuf,
    pub k_job_buf: DeviceBuf,
    perm_a_buf: DeviceBuf,
    perm_b_buf: DeviceBuf,
    b_noise_seed_buf: DeviceBuf,
    freed: bool,
}

impl PreparedGpuJob {
    /// Returns the active 52-byte consensus [`MiningConfiguration`] (including strided patterns).
    pub const fn mining_config(&self) -> &MiningConfiguration {
        &self.config
    }

    /// Returns the constant fill byte (`0i8` for dense/HIP/Turing lanes, `63i8` for `compact128`).
    pub const fn base_fill(&self) -> i8 {
        self.base_fill
    }

    /// Expands `B_tensor` once for `cert_version` if it changed since initial job prep.
    pub fn ensure_cert_version_on_stream(
        &mut self,
        dev: &dyn GpuDevice,
        jobprep_mod: ModuleHandle,
        stream: StreamHandle,
        cert_version: u32,
    ) -> Result<(), JobPrepError> {
        let derivation = SeedDerivation::try_from_cert_version(cert_version)
            .map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
        if cert_version == self.cert_version {
            return Ok(());
        }
        let (b_noise_seed, _) = compute_commitment_hash(
            &self.job_key,
            &self.root_a,
            &self.root_b,
            self.params.m,
            self.params.n,
            derivation,
        );
        self.b_noise_seed = b_noise_seed;
        self.cert_version = cert_version;
        if !is_mock_device(dev) && !self.compact128 && !self.basis_only {
            if self.b_noise_seed_buf.ptr == 0
                || self.perm_b_buf.ptr == 0
                || self.noise_b_t_buf.ptr == 0
            {
                return Err(JobPrepError::InvalidGeometry(
                    "dense B noise buffers were already released".into(),
                ));
            }
            expand_b_noise_on_stream(
                dev,
                jobprep_mod,
                stream,
                self.b_noise_seed_buf,
                self.perm_b_buf,
                self.noise_b_t_buf,
                &b_noise_seed,
                self.params.n,
                self.params.k,
                self.params.rank,
            )?;
            dev.stream_synchronize(stream)?;
        }
        Ok(())
    }

    /// Computes the per-nonce salted commitment `a_noise_seed` for `nonce` in `< 1 us` via
    /// `NonceSpineCache` without mutating any GPU buffers.
    pub fn compute_nonce_seed(
        &self,
        nonce: u64,
        cert_version: u32,
    ) -> Result<[u8; 32], JobPrepError> {
        let nonce_chunk = encode_nonce_leaf(nonce);
        let nonce_cv =
            blake3_keyed_chunk_cv(&self.job_key, &nonce_chunk, self.nonce_leaf_idx as u64);
        let hash_a = self
            .a_tree
            .root_with_patched_leaf(self.nonce_leaf_idx, nonce_cv);
        let derivation = SeedDerivation::try_from_cert_version(cert_version)
            .map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
        let (_b_seed, a_noise_seed) = compute_commitment_hash(
            &self.job_key,
            &hash_a,
            &self.root_b,
            self.params.m,
            self.params.n,
            derivation,
        );
        Ok(a_noise_seed)
    }

    /// Computes per-nonce salted commitment `a_noise_seed` for `nonce` (in row `m - 1` of `A`)
    /// and asynchronously launches GPU `A_tensor` permutation + noise expansion into `noise_a_buf`
    /// on `stream`.
    pub fn prepare_nonce_on_stream(
        &self,
        dev: &dyn GpuDevice,
        jobprep_mod: ModuleHandle,
        stream: StreamHandle,
        nonce: u64,
        cert_version: u32,
    ) -> Result<[u8; 32], JobPrepError> {
        let a_noise_seed = self.compute_nonce_seed(nonce, cert_version)?;

        if !is_mock_device(dev) && !self.compact128 && !self.basis_only {
            if self.a_noise_seed_buf.ptr == 0
                || self.perm_a_buf.ptr == 0
                || self.noise_a_buf.ptr == 0
            {
                return Err(JobPrepError::InvalidGeometry(
                    "dense A noise buffers were already released".into(),
                ));
            }
            // SAFETY: `self.a_noise_seed_buf` and `stream` are valid handles; `stream_synchronize`
            // immediately completes the 32-byte HtoD DMA before stack-local `a_noise_seed` can
            // go out of scope (preventing async DMA stack use-after-return under HIP/ROCm), while
            // the follow-up permutation and noise-expansion kernels still execute asynchronously.
            unsafe {
                dev.memcpy_htod_async(self.a_noise_seed_buf, &a_noise_seed, stream)?;
            }
            dev.stream_synchronize(stream)?;

            let gen_perm_fn = dev.get_function(jobprep_mod, "prl_jobprep_gen_perm")?;
            let expand_fn = dev.get_function(jobprep_mod, "prl_jobprep_expand_noise")?;

            let mut p_key = self.a_noise_seed_buf.ptr;
            let mut is_b: u32 = 0;
            let mut k_val = self.params.k;
            let mut rank_val = self.params.rank;
            let mut p_perm = self.perm_a_buf.ptr;
            let mut perm_args: [*mut c_void; 5] = [
                (&mut p_key as *mut u64).cast(),
                (&mut is_b as *mut u32).cast(),
                (&mut k_val as *mut u32).cast(),
                (&mut rank_val as *mut u32).cast(),
                (&mut p_perm as *mut u64).cast(),
            ];
            let num_perm_hashes = self.params.k.div_ceil(8);
            let perm_grid_x = num_perm_hashes.div_ceil(256).max(1);
            // SAFETY: `perm_args` matches `prl_jobprep_gen_perm(const u32*, u32, u32, u32, u32*)`.
            unsafe {
                dev.launch_kernel(
                    gen_perm_fn,
                    LaunchDims::linear(perm_grid_x, 256),
                    0,
                    stream,
                    &mut perm_args,
                )?;
            }

            let mut p_key2 = self.a_noise_seed_buf.ptr;
            let mut is_b2: u32 = 0;
            let mut p_perm2 = self.perm_a_buf.ptr;
            let mut num_rows = self.params.search_m();
            let mut k_val2 = self.params.k;
            let mut rank_val2 = self.params.rank;
            let mut p_out = self.noise_a_buf.ptr;
            let mut expand_args: [*mut c_void; 7] = [
                (&mut p_key2 as *mut u64).cast(),
                (&mut is_b2 as *mut u32).cast(),
                (&mut p_perm2 as *mut u64).cast(),
                (&mut num_rows as *mut u32).cast(),
                (&mut k_val2 as *mut u32).cast(),
                (&mut rank_val2 as *mut u32).cast(),
                (&mut p_out as *mut u64).cast(),
            ];
            // SAFETY: `expand_args` matches `prl_jobprep_expand_noise(const u32*, u32, const u32*, u32, u32, u32, int8_t*)`.
            unsafe {
                dev.launch_kernel(
                    expand_fn,
                    LaunchDims::linear(num_rows, 256),
                    0,
                    stream,
                    &mut expand_args,
                )?;
            }
        }

        Ok(a_noise_seed)
    }

    /// Assembles a complete [`PlainProof`] for `(nonce, tile_row, tile_col)` using the
    /// precomputed constant-matrix Merkle trees (`base_fill`) with the `nonce` leaf patched into `A`.
    pub fn open_plain_proof(
        &self,
        nonce: u64,
        tile_row: u32,
        tile_col: u32,
    ) -> Result<PlainProof, VerifyError> {
        build_dense_const_plain_proof_with_config(
            &self.config,
            self.params.m,
            self.params.n,
            &self.a_tree,
            &self.b_tree,
            self.nonce_leaf_idx,
            nonce,
            tile_row,
            tile_col,
            self.base_fill,
        )
    }

    /// Releases `noise_b_t_buf` early (e.g. after packing B into a backend-specific layout on
    /// RDNA3/4) to reclaim dense `N * K` VRAM while preserving all Merkle trees and metadata.
    pub fn release_noise_b_t(&mut self, dev: &dyn GpuDevice) {
        if self.noise_b_t_buf.ptr != 0 {
            // SAFETY: Caller synchronizes GPU streams before releasing per-job buffers;
            // pointer is immediately zeroed to prevent double-free.
            let _ = unsafe { dev.free_device(self.noise_b_t_buf) };
            self.noise_b_t_buf = DeviceBuf { ptr: 0, bytes: 0 };
        }
    }

    /// Releases `noise_a_buf` early when a backend owns dedicated packed per-slot A buffers.
    pub fn release_noise_a(&mut self, dev: &dyn GpuDevice) {
        if self.noise_a_buf.ptr != 0 {
            // SAFETY: Uniquely owned buffer zeroed immediately to prevent double-free.
            let _ = unsafe { dev.free_device(self.noise_a_buf) };
            self.noise_a_buf = DeviceBuf { ptr: 0, bytes: 0 };
        }
    }

    /// Releases per-nonce dense A scratch buffers (`noise_a_buf`, `perm_a_buf`, `a_noise_seed_buf`)
    /// when a ping-pong backend owns dedicated 2-slot A buffers and only retains `noise_b_t_buf`.
    pub fn release_per_nonce_scratch(&mut self, dev: &dyn GpuDevice) {
        self.release_noise_a(dev);
        if self.perm_a_buf.ptr != 0 {
            // SAFETY: Uniquely owned scratch buffer zeroed immediately to prevent double-free.
            let _ = unsafe { dev.free_device(self.perm_a_buf) };
            self.perm_a_buf = DeviceBuf { ptr: 0, bytes: 0 };
        }
        if self.a_noise_seed_buf.ptr != 0 {
            // SAFETY: Uniquely owned scratch buffer zeroed immediately to prevent double-free.
            let _ = unsafe { dev.free_device(self.a_noise_seed_buf) };
            self.a_noise_seed_buf = DeviceBuf { ptr: 0, bytes: 0 };
        }
    }

    /// Releases all GPU device buffers owned by this job.
    pub fn free_all(mut self, dev: &dyn GpuDevice) {
        self.free_inner(dev);
    }

    fn free_inner(&mut self, dev: &dyn GpuDevice) {
        if self.freed {
            return;
        }
        self.freed = true;
        for buf in [
            self.noise_a_buf,
            self.noise_b_t_buf,
            self.a_noise_seed_buf,
            self.k_job_buf,
            self.perm_a_buf,
            self.perm_b_buf,
            self.b_noise_seed_buf,
        ] {
            if buf.ptr != 0 {
                // SAFETY: `self.freed` guards single-free and early-released fields were zeroed.
                let _ = unsafe { dev.free_device(buf) };
            }
        }
    }
}

/// Allocates persistent per-job buffers, constructs the GPU Merkle trees for zero matrices `A`
/// and `B_T`, and expands `B_tensor` noise once into GPU VRAM (`cert_version: 3` salted default).
pub fn prepare_gpu_job(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    header_76b: &[u8; 76],
    params: PearlMiningParams,
) -> Result<PreparedGpuJob, JobPrepError> {
    prepare_gpu_job_with_version(dev, jobprep_mod, stream, header_76b, params, 3)
}

/// Same as [`prepare_gpu_job`], parameterized by explicit `cert_version` (`<= 3`, salted vs legacy)
/// with live-mining fast Merkle spine extraction (`verify_merkle_parity = false`).
pub fn prepare_gpu_job_with_version(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    header_76b: &[u8; 76],
    params: PearlMiningParams,
    cert_version: u32,
) -> Result<PreparedGpuJob, JobPrepError> {
    prepare_gpu_job_with_options(
        dev,
        jobprep_mod,
        stream,
        header_76b,
        params,
        JobPrepOptions {
            cert_version,
            ..Default::default()
        },
    )
}

/// Full job preparation entry point supporting [`JobPrepOptions`]:
/// - Enforces consensus `cert_version <= 3` and `rank >= 128` guards.
/// - When `opts.verify_merkle_parity` is `false` (live mining), avoids downloading all
///   `64–267 MiB` of matrix leaves and running full CPU `fold_merkle_tree`, instead caching only
///   the O(log N) (`<= 768 B`) [`NonceSpineCache`] and compact top levels (`<= 2048` nodes).
/// - When `opts.compact128` is `true`, validates `128x384` strided geometry and allocates `U_A`/`U_B`
///   compact buffers instead of dense `N * K` VRAM.
pub fn prepare_gpu_job_with_options(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    header_76b: &[u8; 76],
    params: PearlMiningParams,
    opts: JobPrepOptions,
) -> Result<PreparedGpuJob, JobPrepError> {
    let derivation = SeedDerivation::try_from_cert_version(opts.cert_version)
        .map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
    validate_params(&params).map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
    if params.rank < MIN_PEARL_RANK {
        return Err(JobPrepError::InvalidGeometry(format!(
            "rank={} violates consensus minimum >= {}",
            params.rank, MIN_PEARL_RANK
        )));
    }
    let config = MiningConfiguration::from_params_with_patterns(
        &params,
        opts.rows_pattern_spec.as_ref(),
        opts.cols_pattern_spec.as_ref(),
    )
    .map_err(|e| JobPrepError::InvalidGeometry(e.to_string()))?;
    if opts.compact128 {
        validate_compact128_geometry(&config, &params)?;
    }

    let base_fill: i8 = if opts.compact128 || opts.use_base_fill_63 {
        63
    } else {
        0
    };
    let header_hash = compute_header_hash(header_76b);
    let job_key = derive_job_key(header_76b, &config);
    let zero_cv_cache = compute_const_cv_cache(&job_key, base_fill);

    let a_leaves = a_leaf_count(&params) as usize;
    let b_leaves = b_leaf_count(&params) as usize;
    let a_total_bytes = (params.m as usize)
        .checked_mul(params.k as usize)
        .ok_or_else(|| JobPrepError::InvalidGeometry("a_total_bytes overflow".into()))?;
    let b_total_bytes = (params.n as usize)
        .checked_mul(params.k as usize)
        .ok_or_else(|| JobPrepError::InvalidGeometry("b_total_bytes overflow".into()))?;
    let nonce_leaf_idx = nonce_leaf_index(&params) as usize;
    let search_m = params.search_m() as usize;

    let skip_dense_bufs = opts.compact128 || opts.basis_only;

    struct DeviceBufGuard<'a> {
        dev: &'a dyn GpuDevice,
        buf: Option<DeviceBuf>,
    }

    impl<'a> DeviceBufGuard<'a> {
        fn alloc(dev: &'a dyn GpuDevice, bytes: usize, align: usize) -> Result<Self, JobPrepError> {
            Ok(Self {
                dev,
                buf: Some(dev.alloc_device(bytes, align)?),
            })
        }

        fn empty(dev: &'a dyn GpuDevice) -> Self {
            Self {
                dev,
                buf: Some(DeviceBuf { ptr: 0, bytes: 0 }),
            }
        }

        fn buf(&self) -> DeviceBuf {
            self.buf.expect("DeviceBufGuard buffer still owned")
        }

        fn into_inner(mut self) -> DeviceBuf {
            self.buf.take().expect("DeviceBufGuard buffer still owned")
        }
    }

    impl Drop for DeviceBufGuard<'_> {
        fn drop(&mut self) {
            if let Some(buf) = self.buf.take() {
                if buf.ptr != 0 {
                    // SAFETY: `Option::take` ensures unique single-free on rollback or scope exit.
                    let _ = unsafe { self.dev.free_device(buf) };
                }
            }
        }
    }

    let (
        k_job_guard,
        a_noise_seed_guard,
        b_noise_seed_guard,
        perm_a_guard,
        perm_b_guard,
        noise_a_guard,
        noise_b_t_guard,
    ) = if skip_dense_bufs {
        // Basis-resident / packed backends (`Compact128JobState`, `Rdna2BasisJobState`,
        // `HipWmmaPackedJobState`) own all device basis/packed buffers themselves and never
        // touch `PreparedGpuJob`'s dense buffers; skip allocating ~33 MiB of dead duplicate VRAM.
        (
            DeviceBufGuard::empty(dev),
            DeviceBufGuard::empty(dev),
            DeviceBufGuard::empty(dev),
            DeviceBufGuard::empty(dev),
            DeviceBufGuard::empty(dev),
            DeviceBufGuard::empty(dev),
            DeviceBufGuard::empty(dev),
        )
    } else {
        let noise_a_bytes = search_m
            .checked_mul(params.k as usize)
            .ok_or_else(|| JobPrepError::InvalidGeometry("noise_a size overflow".into()))?;
        let noise_b_bytes = (params.n as usize)
            .checked_mul(params.k as usize)
            .ok_or_else(|| JobPrepError::InvalidGeometry("noise_b size overflow".into()))?;
        let perm_bytes = (params.k as usize)
            .checked_mul(8)
            .ok_or_else(|| JobPrepError::InvalidGeometry("perm buffer size overflow".into()))?;
        (
            DeviceBufGuard::alloc(dev, 32, 64)?,
            DeviceBufGuard::alloc(dev, 32, 64)?,
            DeviceBufGuard::alloc(dev, 32, 64)?,
            DeviceBufGuard::alloc(dev, perm_bytes.max(64), 64)?,
            DeviceBufGuard::alloc(dev, perm_bytes.max(64), 64)?,
            DeviceBufGuard::alloc(dev, noise_a_bytes.max(64), 256)?,
            DeviceBufGuard::alloc(dev, noise_b_bytes.max(64), 256)?,
        )
    };

    let k_job_buf = k_job_guard.buf();
    let b_noise_seed_buf = b_noise_seed_guard.buf();
    let perm_b_buf = perm_b_guard.buf();
    let noise_b_t_buf = noise_b_t_guard.buf();

    let build_cpu_const_trees = || -> Result<(ZeroMatrixMerkleTree, ZeroMatrixMerkleTree), JobPrepError> {
        if opts.verify_merkle_parity {
            let full_a = ZeroMatrixMerkleTree::build_const_tree(
                job_key,
                a_leaves,
                base_fill,
                a_total_bytes,
            );
            let full_b = ZeroMatrixMerkleTree::build_const_tree(
                job_key,
                b_leaves,
                base_fill,
                b_total_bytes,
            );
            Ok((full_a, full_b))
        } else {
            let sparse_a = ZeroMatrixMerkleTree::build_const_tree_compact(
                job_key,
                a_leaves,
                base_fill,
                a_total_bytes,
                SPARSE_TOP_LEVEL_CUT,
                Some(nonce_leaf_idx),
            )
            .map_err(JobPrepError::InvalidGeometry)?;
            let sparse_b = ZeroMatrixMerkleTree::build_const_tree_compact(
                job_key,
                b_leaves,
                base_fill,
                b_total_bytes,
                SPARSE_TOP_LEVEL_CUT,
                None,
            )
            .map_err(JobPrepError::InvalidGeometry)?;
            Ok((sparse_a, sparse_b))
        }
    };

    let init_res = (|| -> Result<(ZeroMatrixMerkleTree, ZeroMatrixMerkleTree, [u8; 32]), JobPrepError> {
        if is_mock_device(dev) {
            let (a_tree, b_tree) = build_cpu_const_trees()?;
            let root_b = b_tree.root();
            let (b_noise_seed, _) = compute_commitment_hash(
                &job_key,
                &a_tree.root(),
                &root_b,
                params.m,
                params.n,
                derivation,
            );
            return Ok((a_tree, b_tree, b_noise_seed));
        }

        // When `base_fill != 0` (`compact128`), use GPU `prl_jobprep_const_leaf_cvs` if exported
        // by `jobprep_mod`; otherwise fall back cleanly to CPU `build_const_tree_compact` (e.g.
        // HIP bundles that only ship `prl_jobprep_zero_leaf_cvs`).
        let const_leaf_fn = if base_fill != 0 {
            match dev.get_function(jobprep_mod, "prl_jobprep_const_leaf_cvs") {
                Ok(f) => Some(f),
                Err(_) => {
                    let (a_tree, b_tree) = build_cpu_const_trees()?;
                    let root_b = b_tree.root();
                    let (b_noise_seed, _) = compute_commitment_hash(
                        &job_key,
                        &a_tree.root(),
                        &root_b,
                        params.m,
                        params.n,
                        derivation,
                    );
                    if !opts.compact128 && !opts.basis_only {
                        expand_b_noise_on_stream(
                            dev,
                            jobprep_mod,
                            stream,
                            b_noise_seed_buf,
                            perm_b_buf,
                            noise_b_t_buf,
                            &b_noise_seed,
                            params.n,
                            params.k,
                            params.rank,
                        )?;
                        dev.stream_synchronize(stream)?;
                    }
                    return Ok((a_tree, b_tree, b_noise_seed));
                }
            }
        } else {
            None
        };

        let tmp_k_job_guard = if skip_dense_bufs {
            Some(DeviceBufGuard::alloc(dev, 32, 64)?)
        } else {
            None
        };
        let k_job_buf = tmp_k_job_guard
            .as_ref()
            .map_or(k_job_buf, DeviceBufGuard::buf);

        // SAFETY: `k_job_buf` and `stream` are valid; synchronize immediately so stack-local
        // `job_key` is never read after an early `?` error return or scope exit.
        unsafe {
            dev.memcpy_htod_async(k_job_buf, &job_key, stream)?;
        }
        dev.stream_synchronize(stream)?;

        if base_fill == 0 {
            // Verify GPU `prl_jobprep_zero_cv` matches host `compute_zero_cv_cache` in an inner
            // scope so these tiny scratch buffers are freed before allocating the Merkle slabs.
            let zero_cvs_guard = DeviceBufGuard::alloc(dev, ZERO_SEED_CHUNKS * 32, 64)?;
            let zero_root_guard = DeviceBufGuard::alloc(dev, 32, 64)?;
            let zero_cvs_buf = zero_cvs_guard.buf();
            let zero_root_buf = zero_root_guard.buf();
            let fn_zero_cv = dev.get_function(jobprep_mod, "prl_jobprep_zero_cv")?;
            let mut p_k = k_job_buf.ptr;
            let mut p_cvs = zero_cvs_buf.ptr;
            let mut p_root = zero_root_buf.ptr;
            let mut args: [*mut c_void; 3] = [
                (&mut p_k as *mut u64).cast(),
                (&mut p_cvs as *mut u64).cast(),
                (&mut p_root as *mut u64).cast(),
            ];
            // SAFETY: `args` matches `prl_jobprep_zero_cv(const u32*, u32*, u32*)`.
            unsafe {
                dev.launch_kernel(fn_zero_cv, LaunchDims::linear(1, 32), 0, stream, &mut args)?;
            }
            dev.stream_synchronize(stream)?;
            let mut raw_root = [0u8; 32];
            dev.memcpy_dtoh(&mut raw_root, zero_root_buf)?;
            if raw_root != zero_cv_cache.subtree_root {
                return Err(JobPrepError::MerkleParity(format!(
                    "prl_jobprep_zero_cv root {} != CPU {}",
                    hex::encode(raw_root),
                    hex::encode(zero_cv_cache.subtree_root)
                )));
            }
        }

        // Build chunk CVs and fold `A` + `B_T` on GPU in bounded streaming slabs keeping peak
        // temporary GPU Merkle workspace strictly `<= 28 MiB` (well within the `64 MiB` cap),
        // matching `crate::params::estimate_merkle_workspace_bytes`.
        let max_leaves = a_leaves.max(b_leaves);
        let slab_cap = max_leaves.clamp(1, MERKLE_STREAM_SLAB_LEAVES);
        let slab_leaves_guard = DeviceBufGuard::alloc(dev, slab_cap * 32, 256)?;
        let scratch_a_guard = DeviceBufGuard::alloc(dev, slab_cap.div_ceil(2).max(1) * 32, 256)?;
        let scratch_b_guard = DeviceBufGuard::alloc(dev, slab_cap.div_ceil(4).max(1) * 32, 256)?;
        let slab_leaves_buf = slab_leaves_guard.buf();
        let scratch_a_buf = scratch_a_guard.buf();
        let scratch_b_buf = scratch_b_guard.buf();

        let trees_res = (|| -> Result<(ZeroMatrixMerkleTree, ZeroMatrixMerkleTree), JobPrepError> {
            let fn_merkle = dev.get_function(jobprep_mod, "prl_jobprep_merkle_level")?;
            let fn_zero_leaf = if base_fill == 0 {
                Some(dev.get_function(jobprep_mod, "prl_jobprep_zero_leaf_cvs")?)
            } else {
                None
            };
            let fn_const_leaf_range = dev
                .get_function(jobprep_mod, "prl_jobprep_const_leaf_cvs_range")
                .ok();
            let can_share_leaves = base_fill == 0
                || (a_total_bytes % MERKLE_CHUNK_BYTES == 0
                    && b_total_bytes % MERKLE_CHUNK_BYTES == 0);

            let mut merkle_ctx = StreamingMerkleGpuCtx {
                dev,
                stream,
                fn_merkle,
                fn_zero_leaf,
                fn_const_leaf: const_leaf_fn,
                fn_const_leaf_range,
                k_job_buf,
                slab_leaves_buf,
                scratch_a_buf,
                scratch_b_buf,
                job_key,
                base_fill,
                slab_log2: MERKLE_STREAM_SLAB_LOG2 as usize,
                cut_limit: SPARSE_TOP_LEVEL_CUT,
                host_slab_staging: Vec::new(),
            };

            let shared_slab0_len = if can_share_leaves {
                let first_len = max_leaves.min(slab_cap);
                let shared_total_bytes = max_leaves.saturating_mul(MERKLE_CHUNK_BYTES);
                if merkle_ctx.populate_slab(0, first_len, shared_total_bytes)? {
                    dev.stream_synchronize(stream)?;
                }
                first_len
            } else {
                0
            };

            let a_tree = merkle_ctx.build_tree(
                a_leaves,
                a_total_bytes,
                Some(nonce_leaf_idx),
                shared_slab0_len,
                opts.verify_merkle_parity,
            )?;
            // `a_tree` only overwrites `slab_leaves_buf` if it spanned > 1 slab or folded
            // top levels back through `slab_leaves_buf` (which only happens when `a_leaves > slab_cap`).
            let b_preloaded = if a_leaves <= slab_cap {
                shared_slab0_len
            } else {
                0
            };
            let b_tree = merkle_ctx.build_tree(
                b_leaves,
                b_total_bytes,
                None,
                b_preloaded,
                opts.verify_merkle_parity,
            )?;
            Ok((a_tree, b_tree))
        })();

        if trees_res.is_err() {
            let _ = dev.stream_synchronize(stream);
        }
        drop(scratch_b_guard);
        drop(scratch_a_guard);
        drop(slab_leaves_guard);
        drop(tmp_k_job_guard);

        let (a_tree, b_tree) = trees_res?;
        let root_a = a_tree.root();
        let root_b = b_tree.root();
        let (b_noise_seed, _) = compute_commitment_hash(
            &job_key,
            &root_a,
            &root_b,
            params.m,
            params.n,
            derivation,
        );

        if !opts.compact128 && !opts.basis_only {
            expand_b_noise_on_stream(
                dev,
                jobprep_mod,
                stream,
                b_noise_seed_buf,
                perm_b_buf,
                noise_b_t_buf,
                &b_noise_seed,
                params.n,
                params.k,
                params.rank,
            )?;
            dev.stream_synchronize(stream)?;
        }

        Ok((a_tree, b_tree, b_noise_seed))
    })();

    let (a_tree, b_tree, b_noise_seed) = init_res?;
    let root_a = a_tree.root();
    let root_b = b_tree.root();
    Ok(PreparedGpuJob {
        header_hash,
        job_key,
        params,
        config,
        a_tree,
        b_tree,
        root_a,
        root_b,
        b_noise_seed,
        zero_cv_cache,
        nonce_leaf_idx,
        cert_version: opts.cert_version,
        compact128: opts.compact128,
        basis_only: opts.basis_only,
        base_fill,
        noise_a_buf: noise_a_guard.into_inner(),
        noise_b_t_buf: noise_b_t_guard.into_inner(),
        a_noise_seed_buf: a_noise_seed_guard.into_inner(),
        k_job_buf: k_job_guard.into_inner(),
        perm_a_buf: perm_a_guard.into_inner(),
        perm_b_buf: perm_b_guard.into_inner(),
        b_noise_seed_buf: b_noise_seed_guard.into_inner(),
        freed: false,
    })
}

#[allow(clippy::too_many_arguments)]
fn expand_b_noise_on_stream(
    dev: &dyn GpuDevice,
    jobprep_mod: ModuleHandle,
    stream: StreamHandle,
    b_noise_seed_buf: DeviceBuf,
    perm_b_buf: DeviceBuf,
    noise_b_t_buf: DeviceBuf,
    b_noise_seed: &[u8; 32],
    n: u32,
    k: u32,
    rank: u32,
) -> Result<(), JobPrepError> {
    // SAFETY: `b_noise_seed_buf` and `stream` are valid; synchronize immediately so caller's
    // `b_noise_seed` borrow completes before any follow-up call can fail or return early.
    unsafe {
        dev.memcpy_htod_async(b_noise_seed_buf, b_noise_seed, stream)?;
    }
    dev.stream_synchronize(stream)?;

    let gen_perm_fn = dev.get_function(jobprep_mod, "prl_jobprep_gen_perm")?;
    let expand_fn = dev.get_function(jobprep_mod, "prl_jobprep_expand_noise")?;

    let mut p_key = b_noise_seed_buf.ptr;
    let mut is_b: u32 = 1;
    let mut k_val = k;
    let mut rank_val = rank;
    let mut p_perm = perm_b_buf.ptr;
    let mut perm_args: [*mut c_void; 5] = [
        (&mut p_key as *mut u64).cast(),
        (&mut is_b as *mut u32).cast(),
        (&mut k_val as *mut u32).cast(),
        (&mut rank_val as *mut u32).cast(),
        (&mut p_perm as *mut u64).cast(),
    ];
    let perm_grid_x = k.div_ceil(8).div_ceil(256).max(1);
    // SAFETY: `perm_args` matches `prl_jobprep_gen_perm(const u32*, u32, u32, u32, u32*)`.
    unsafe {
        dev.launch_kernel(
            gen_perm_fn,
            LaunchDims::linear(perm_grid_x, 256),
            0,
            stream,
            &mut perm_args,
        )?;
    }

    let mut p_key2 = b_noise_seed_buf.ptr;
    let mut is_b2: u32 = 1;
    let mut p_perm2 = perm_b_buf.ptr;
    let mut num_rows = n;
    let mut k_val2 = k;
    let mut rank_val2 = rank;
    let mut p_out = noise_b_t_buf.ptr;
    let mut expand_args: [*mut c_void; 7] = [
        (&mut p_key2 as *mut u64).cast(),
        (&mut is_b2 as *mut u32).cast(),
        (&mut p_perm2 as *mut u64).cast(),
        (&mut num_rows as *mut u32).cast(),
        (&mut k_val2 as *mut u32).cast(),
        (&mut rank_val2 as *mut u32).cast(),
        (&mut p_out as *mut u64).cast(),
    ];
    // SAFETY: `expand_args` matches `prl_jobprep_expand_noise(const u32*, u32, const u32*, u32, u32, u32, int8_t*)`.
    unsafe {
        dev.launch_kernel(
            expand_fn,
            LaunchDims::linear(n, 256),
            0,
            stream,
            &mut expand_args,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_zero_leaf_cvs(
    dev: &dyn GpuDevice,
    fn_leaf: tominer_hal::FunctionHandle,
    stream: StreamHandle,
    k_job_buf: DeviceBuf,
    out_leaves_buf: DeviceBuf,
    total_leaves: usize,
) -> Result<(), HalError> {
    let mut p_k = k_job_buf.ptr;
    let mut p_out = out_leaves_buf.ptr;
    let mut total_l = total_leaves as u64;
    let mut leaf_args: [*mut c_void; 3] = [
        (&mut p_k as *mut u64).cast(),
        (&mut p_out as *mut u64).cast(),
        (&mut total_l as *mut u64).cast(),
    ];
    let grid_x = (total_leaves as u64).div_ceil(256).max(1) as u32;
    // SAFETY: `leaf_args` matches `prl_jobprep_zero_leaf_cvs(const u32*, u32*, u64)`.
    unsafe {
        dev.launch_kernel(
            fn_leaf,
            LaunchDims::linear(grid_x, 256),
            0,
            stream,
            &mut leaf_args,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_const_leaf_cvs(
    dev: &dyn GpuDevice,
    fn_const_leaf: tominer_hal::FunctionHandle,
    stream: StreamHandle,
    k_job_buf: DeviceBuf,
    out_leaves_buf: DeviceBuf,
    total_leaves: usize,
    total_bytes: usize,
    base_fill: i8,
) -> Result<(), HalError> {
    let mut p_k = k_job_buf.ptr;
    let mut p_out = out_leaves_buf.ptr;
    let mut total_l = total_leaves as u64;
    let mut total_b = total_bytes as u64;
    let mut fill_u32 = u32::from(base_fill as u8);
    let mut leaf_args: [*mut c_void; 5] = [
        (&mut p_k as *mut u64).cast(),
        (&mut p_out as *mut u64).cast(),
        (&mut total_l as *mut u64).cast(),
        (&mut total_b as *mut u64).cast(),
        (&mut fill_u32 as *mut u32).cast(),
    ];
    let grid_x = (total_leaves as u64).div_ceil(256).max(1) as u32;
    // SAFETY: `leaf_args` matches `prl_jobprep_const_leaf_cvs(const u32*, u32*, u64, u64, u32)`.
    unsafe {
        dev.launch_kernel(
            fn_const_leaf,
            LaunchDims::linear(grid_x, 256),
            0,
            stream,
            &mut leaf_args,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_const_leaf_cvs_range(
    dev: &dyn GpuDevice,
    fn_const_leaf_range: tominer_hal::FunctionHandle,
    stream: StreamHandle,
    k_job_buf: DeviceBuf,
    out_leaves_buf: DeviceBuf,
    start_leaf: usize,
    leaf_count: usize,
    total_bytes: usize,
    base_fill: i8,
) -> Result<(), HalError> {
    let mut p_k = k_job_buf.ptr;
    let mut p_out = out_leaves_buf.ptr;
    let mut start_l = start_leaf as u64;
    let mut count_l = leaf_count as u64;
    let mut total_b = total_bytes as u64;
    let mut fill_u32 = u32::from(base_fill as u8);
    let mut leaf_args: [*mut c_void; 6] = [
        (&mut p_k as *mut u64).cast(),
        (&mut p_out as *mut u64).cast(),
        (&mut start_l as *mut u64).cast(),
        (&mut count_l as *mut u64).cast(),
        (&mut total_b as *mut u64).cast(),
        (&mut fill_u32 as *mut u32).cast(),
    ];
    let grid_x = (leaf_count as u64).div_ceil(256).max(1) as u32;
    // SAFETY: `leaf_args` matches `prl_jobprep_const_leaf_cvs_range(const u32*, u32*, u64, u64, u64, u32)`.
    unsafe {
        dev.launch_kernel(
            fn_const_leaf_range,
            LaunchDims::linear(grid_x, 256),
            0,
            stream,
            &mut leaf_args,
        )
    }
}

/// Bounded streaming GPU Merkle tree folder keeping peak GPU workspace strictly
/// `<= (1 << slab_log2) * 56 B` (`28 MiB` at default `slab_log2 = 19`).
struct StreamingMerkleGpuCtx<'a> {
    dev: &'a dyn GpuDevice,
    stream: StreamHandle,
    fn_merkle: tominer_hal::FunctionHandle,
    fn_zero_leaf: Option<tominer_hal::FunctionHandle>,
    fn_const_leaf: Option<tominer_hal::FunctionHandle>,
    fn_const_leaf_range: Option<tominer_hal::FunctionHandle>,
    k_job_buf: DeviceBuf,
    slab_leaves_buf: DeviceBuf,
    scratch_a_buf: DeviceBuf,
    scratch_b_buf: DeviceBuf,
    job_key: [u8; 32],
    base_fill: i8,
    slab_log2: usize,
    cut_limit: usize,
    host_slab_staging: Vec<u8>,
}

impl StreamingMerkleGpuCtx<'_> {
    /// Populates `self.slab_leaves_buf` with leaf CVs for `[start_leaf .. start_leaf + slab_len)`.
    /// Returns `true` if GPU work is pending asynchronously on `self.stream`.
    fn populate_slab(
        &mut self,
        start_leaf: usize,
        slab_len: usize,
        total_bytes: usize,
    ) -> Result<bool, JobPrepError> {
        if start_leaf == 0 {
            if let Some(fn_const) = self.fn_const_leaf {
                launch_const_leaf_cvs(
                    self.dev,
                    fn_const,
                    self.stream,
                    self.k_job_buf,
                    self.slab_leaves_buf,
                    slab_len,
                    total_bytes,
                    self.base_fill,
                )?;
                return Ok(true);
            }
            if let Some(fn_zero) = self.fn_zero_leaf {
                launch_zero_leaf_cvs(
                    self.dev,
                    fn_zero,
                    self.stream,
                    self.k_job_buf,
                    self.slab_leaves_buf,
                    slab_len,
                )?;
                return Ok(true);
            }
        } else if let Some(fn_range) = self.fn_const_leaf_range {
            launch_const_leaf_cvs_range(
                self.dev,
                fn_range,
                self.stream,
                self.k_job_buf,
                self.slab_leaves_buf,
                start_leaf,
                slab_len,
                total_bytes,
                self.base_fill,
            )?;
            return Ok(true);
        }

        // Bounded CPU Rayon SIMD fallback for slabs `>= 1` when the bundle does not ship a
        // range-offset leaf CV kernel: hashes `[start_leaf .. start_leaf + slab_len)` into a
        // single reusable host staging slab and uploads to GPU for `prl_jobprep_merkle_level`.
        let byte_len = slab_len * 32;
        if self.host_slab_staging.len() < byte_len {
            self.host_slab_staging.resize(byte_len, 0);
        }
        compute_const_leaf_range_parallel_bytes(
            &self.job_key,
            self.base_fill,
            total_bytes,
            start_leaf,
            start_leaf + slab_len,
            &mut self.host_slab_staging[..byte_len],
        );
        let dst = DeviceBuf {
            ptr: self.slab_leaves_buf.ptr,
            bytes: byte_len,
        };
        // SAFETY: `dst` is a valid prefix of `self.slab_leaves_buf` and `stream_synchronize`
        // completes the DMA before `self.host_slab_staging` is mutated or dropped.
        unsafe {
            self.dev
                .memcpy_htod_async(dst, &self.host_slab_staging[..byte_len], self.stream)?;
        }
        self.dev.stream_synchronize(self.stream)?;
        Ok(false)
    }

    fn build_tree(
        &mut self,
        leaf_count: usize,
        total_bytes: usize,
        nonce_leaf_idx_opt: Option<usize>,
        preloaded_slab0_len: usize,
        verify_merkle_parity: bool,
    ) -> Result<ZeroMatrixMerkleTree, JobPrepError> {
        if leaf_count < 2 {
            return Err(JobPrepError::InvalidGeometry(
                "Merkle tree requires >= 2 leaves".into(),
            ));
        }
        if let Some(idx) = nonce_leaf_idx_opt {
            if idx >= leaf_count {
                return Err(JobPrepError::InvalidGeometry(format!(
                    "nonce_leaf_idx={idx} out of bounds for leaf_count={leaf_count}"
                )));
            }
        }

        let slab_size = 1usize << self.slab_log2;

        // Fast single-slab path when the entire matrix fits inside the bounded GPU workspace.
        if leaf_count <= slab_size {
            if leaf_count > preloaded_slab0_len
                && self.populate_slab(0, leaf_count, total_bytes)?
            {
                self.dev.stream_synchronize(self.stream)?;
            }
            if verify_merkle_parity {
                let mut raw = vec![0u8; leaf_count * 32];
                let slice_buf = DeviceBuf {
                    ptr: self.slab_leaves_buf.ptr,
                    bytes: leaf_count * 32,
                };
                self.dev.memcpy_dtoh(&mut raw, slice_buf)?;
                let leaf_cvs = bytes_slice_to_cvs(&raw);
                if self.base_fill != 0 {
                    for &check_idx in &[0usize, leaf_count - 1] {
                        let expected_cv = blake3_keyed_const_chunk_cv(
                            &self.job_key,
                            self.base_fill,
                            total_bytes,
                            check_idx as u64,
                        );
                        if leaf_cvs[check_idx] != expected_cv {
                            return Err(JobPrepError::MerkleParity(format!(
                                "prl_jobprep_const_leaf_cvs leaf[{check_idx}] mismatch"
                            )));
                        }
                    }
                }
                return fold_tree_on_gpu(
                    self.dev,
                    self.fn_merkle,
                    self.stream,
                    self.k_job_buf,
                    self.job_key,
                    self.slab_leaves_buf,
                    self.scratch_a_buf,
                    self.scratch_b_buf,
                    &leaf_cvs,
                    self.base_fill,
                    total_bytes,
                );
            }
            return fold_tree_on_gpu_compact(
                self.dev,
                self.fn_merkle,
                self.stream,
                self.k_job_buf,
                self.job_key,
                self.slab_leaves_buf,
                self.scratch_a_buf,
                self.scratch_b_buf,
                leaf_count,
                nonce_leaf_idx_opt,
                self.base_fill,
                total_bytes,
            );
        }

        // Multi-slab bounded streaming GPU Merkle folding (`leaf_count > slab_size`).
        // Because `slab_size = 2^slab_log2` is an exact power of two and every slab except the
        // last has exact length `slab_size`, pairs never cross slab boundaries for any level
        // `0 <= d < slab_fold_levels <= slab_log2`, and odd trailing nodes in the final slab
        // promote identically to global odd trailing nodes with `is_root = false`.
        let eff_limit = self.cut_limit.max(2);
        let mut cut_level = 1usize;
        while merkle_level_len(leaf_count, cut_level) > eff_limit {
            cut_level += 1;
        }
        let slab_fold_levels = cut_level.min(self.slab_log2);
        let num_slabs = leaf_count.div_ceil(slab_size);
        let expected_mid_len = merkle_level_len(leaf_count, slab_fold_levels);
        let mut mid_nodes: Vec<[u8; 32]> = Vec::with_capacity(expected_mid_len);

        let nonce_slab_opt = nonce_leaf_idx_opt.map(|idx| idx / slab_size);
        let mut lower_spine_siblings: Vec<Option<[u8; 32]>> = Vec::new();

        for slab_idx in 0..num_slabs {
            let start_leaf = slab_idx * slab_size;
            let slab_len = (leaf_count - start_leaf).min(slab_size);
            let mut needs_sync = if slab_idx == 0 && slab_len <= preloaded_slab0_len {
                false
            } else {
                self.populate_slab(start_leaf, slab_len, total_bytes)?
            };

            let mut cur_len = slab_len;
            let mut in_buf = self.slab_leaves_buf;
            let mut out_buf = self.scratch_a_buf;
            let mut cur_spine_idx = if Some(slab_idx) == nonce_slab_opt {
                Some(nonce_leaf_idx_opt.unwrap() - start_leaf)
            } else {
                None
            };

            for _lvl in 0..slab_fold_levels {
                if let Some(c_idx) = cur_spine_idx {
                    let sib_opt = if c_idx % 2 == 1 {
                        Some(c_idx - 1)
                    } else if c_idx + 1 < cur_len {
                        Some(c_idx + 1)
                    } else {
                        None
                    };
                    if let Some(sib_idx) = sib_opt {
                        if needs_sync {
                            self.dev.stream_synchronize(self.stream)?;
                            needs_sync = false;
                        }
                        let mut sib_bytes = [0u8; 32];
                        let sib_slice = DeviceBuf {
                            ptr: in_buf.ptr + (sib_idx as u64) * 32,
                            bytes: 32,
                        };
                        self.dev.memcpy_dtoh(&mut sib_bytes, sib_slice)?;
                        lower_spine_siblings.push(Some(sib_bytes));
                    } else {
                        lower_spine_siblings.push(None);
                    }
                    cur_spine_idx = Some(c_idx / 2);
                }

                if cur_len > 1 {
                    debug_assert_ne!(in_buf.ptr, out_buf.ptr);
                    launch_merkle_level(
                        self.dev,
                        self.fn_merkle,
                        self.stream,
                        self.k_job_buf,
                        in_buf,
                        out_buf,
                        cur_len as u64,
                        false,
                    )?;
                    needs_sync = true;
                    in_buf = out_buf;
                    out_buf = if in_buf.ptr == self.scratch_a_buf.ptr {
                        self.scratch_b_buf
                    } else {
                        self.scratch_a_buf
                    };
                    cur_len = cur_len.div_ceil(2);
                }
            }

            if needs_sync {
                self.dev.stream_synchronize(self.stream)?;
            }
            let mut raw = vec![0u8; cur_len * 32];
            let out_slice = DeviceBuf {
                ptr: in_buf.ptr,
                bytes: cur_len * 32,
            };
            self.dev.memcpy_dtoh(&mut raw, out_slice)?;
            mid_nodes.extend(bytes_slice_to_cvs(&raw));
        }

        if mid_nodes.len() != expected_mid_len {
            return Err(JobPrepError::MerkleParity(format!(
                "streaming Merkle level {slab_fold_levels} produced {} nodes, expected {expected_mid_len}",
                mid_nodes.len()
            )));
        }

        // If `cut_level > slab_fold_levels` (only possible for > 1 TiB matrices or small test
        // slab sizes), fold `mid_nodes` up to `cut_level`, extending `lower_spine_siblings`.
        let mut cut_nodes = mid_nodes;
        if slab_fold_levels < cut_level {
            let mut c_idx_opt = nonce_leaf_idx_opt.map(|idx| idx >> slab_fold_levels);
            for _lvl in slab_fold_levels..cut_level {
                if let Some(c_idx) = c_idx_opt {
                    let sib = if c_idx % 2 == 1 {
                        Some(cut_nodes[c_idx - 1])
                    } else if c_idx + 1 < cut_nodes.len() {
                        Some(cut_nodes[c_idx + 1])
                    } else {
                        None
                    };
                    lower_spine_siblings.push(sib);
                    c_idx_opt = Some(c_idx / 2);
                }
                let mut next = Vec::with_capacity(cut_nodes.len().div_ceil(2));
                for pair in cut_nodes.chunks(2) {
                    if pair.len() == 2 {
                        next.push(blake3_keyed_parent_cv(
                            &self.job_key,
                            &pair[0],
                            &pair[1],
                            false,
                        ));
                    } else {
                        next.push(pair[0]);
                    }
                }
                cut_nodes = next;
            }
        }

        // Fold `cut_nodes` (`2 <= len <= cut_limit`) up to root on GPU using the existing bounded
        // workspace (or directly in memory if `cut_nodes.len() > slab_size`, e.g. tiny test slab).
        let top_levels = if cut_nodes.len() <= slab_size && cut_nodes.len() >= 2 {
            self.fold_cut_nodes_on_gpu(cut_nodes)?
        } else {
            fold_merkle_tree(&self.job_key, &cut_nodes)
        };

        let spine = if let Some(orig_leaf_idx) = nonce_leaf_idx_opt {
            let mut siblings = lower_spine_siblings;
            let mut c_idx = orig_leaf_idx >> cut_level;
            for level_vec in top_levels.iter().take(top_levels.len().saturating_sub(1)) {
                let sib = if c_idx % 2 == 1 {
                    Some(level_vec[c_idx - 1])
                } else if c_idx + 1 < level_vec.len() {
                    Some(level_vec[c_idx + 1])
                } else {
                    None
                };
                siblings.push(sib);
                c_idx /= 2;
            }
            Some(NonceSpineCache {
                key: self.job_key,
                total_leaves: leaf_count,
                leaf_idx: orig_leaf_idx,
                unpatched_root: top_levels
                    .last()
                    .and_then(|l| l.first())
                    .copied()
                    .unwrap_or([0u8; 32]),
                siblings,
            })
        } else {
            None
        };

        let tree = ZeroMatrixMerkleTree::from_top_levels_and_spine_with_fill(
            self.job_key,
            leaf_count,
            cut_level,
            top_levels,
            spine,
            self.base_fill,
            total_bytes,
        )
        .map_err(JobPrepError::InvalidGeometry)?;

        if verify_merkle_parity {
            let expected = ZeroMatrixMerkleTree::build_const_tree_compact(
                self.job_key,
                leaf_count,
                self.base_fill,
                total_bytes,
                self.cut_limit,
                nonce_leaf_idx_opt,
            )
            .map_err(JobPrepError::InvalidGeometry)?;
            if tree.root() != expected.root()
                || tree.levels != expected.levels
                || tree.nonce_spine() != expected.nonce_spine()
            {
                return Err(JobPrepError::MerkleParity(format!(
                    "streaming GPU Merkle parity mismatch for leaves={leaf_count}: GPU root {} != CPU {}",
                    hex::encode(tree.root()),
                    hex::encode(expected.root())
                )));
            }
        }

        Ok(tree)
    }

    fn fold_cut_nodes_on_gpu(
        &mut self,
        cut_nodes: Vec<[u8; 32]>,
    ) -> Result<Vec<Vec<[u8; 32]>>, JobPrepError> {
        let mut cut_bytes = Vec::with_capacity(cut_nodes.len() * 32);
        for cv in &cut_nodes {
            cut_bytes.extend_from_slice(cv);
        }
        let dst = DeviceBuf {
            ptr: self.slab_leaves_buf.ptr,
            bytes: cut_bytes.len(),
        };
        // SAFETY: `dst` is a valid prefix of `self.slab_leaves_buf` and `stream_synchronize`
        // completes the upload before `cut_bytes` is dropped.
        unsafe {
            self.dev
                .memcpy_htod_async(dst, &cut_bytes, self.stream)?;
        }
        self.dev.stream_synchronize(self.stream)?;

        let mut cur_len = cut_nodes.len();
        let mut top_levels = vec![cut_nodes];
        let mut in_buf = self.slab_leaves_buf;
        let mut out_buf = self.scratch_a_buf;

        while cur_len >= 2 {
            let is_root = cur_len == 2;
            debug_assert_ne!(in_buf.ptr, out_buf.ptr);
            launch_merkle_level(
                self.dev,
                self.fn_merkle,
                self.stream,
                self.k_job_buf,
                in_buf,
                out_buf,
                cur_len as u64,
                is_root,
            )?;
            let next_len = cur_len.div_ceil(2);
            self.dev.stream_synchronize(self.stream)?;
            let mut raw = vec![0u8; next_len * 32];
            let out_slice = DeviceBuf {
                ptr: out_buf.ptr,
                bytes: next_len * 32,
            };
            self.dev.memcpy_dtoh(&mut raw, out_slice)?;
            top_levels.push(bytes_slice_to_cvs(&raw));

            in_buf = out_buf;
            out_buf = if in_buf.ptr == self.scratch_a_buf.ptr {
                self.scratch_b_buf
            } else {
                self.scratch_a_buf
            };
            cur_len = next_len;
        }

        Ok(top_levels)
    }
}

#[allow(clippy::too_many_arguments)]
fn fold_tree_on_gpu(
    dev: &dyn GpuDevice,
    fn_merkle: tominer_hal::FunctionHandle,
    stream: StreamHandle,
    k_job_buf: DeviceBuf,
    job_key: [u8; 32],
    zero_leaves_buf: DeviceBuf,
    scratch_a: DeviceBuf,
    scratch_b: DeviceBuf,
    leaves: &[[u8; 32]],
    base_fill: i8,
    total_bytes: usize,
) -> Result<ZeroMatrixMerkleTree, JobPrepError> {
    if leaves.is_empty() {
        return Err(JobPrepError::InvalidGeometry("empty Merkle leaf slice".into()));
    }
    if leaves.len() == 1 {
        return ZeroMatrixMerkleTree::from_levels_with_fill(
            job_key,
            vec![leaves.to_vec()],
            base_fill,
            total_bytes,
        )
        .map_err(JobPrepError::InvalidGeometry);
    }

    let mut levels: Vec<Vec<[u8; 32]>> = Vec::new();
    levels.push(leaves.to_vec());

    let mut cur_len = leaves.len();
    let mut in_buf = zero_leaves_buf;
    let mut out_buf = scratch_a;

    while cur_len > 2 {
        let next_len = cur_len.div_ceil(2);
        debug_assert_ne!(in_buf.ptr, out_buf.ptr);
        launch_merkle_level(
            dev,
            fn_merkle,
            stream,
            k_job_buf,
            in_buf,
            out_buf,
            cur_len as u64,
            false,
        )?;
        dev.stream_synchronize(stream)?;
        let mut raw = vec![0u8; next_len * 32];
        dev.memcpy_dtoh(&mut raw, out_buf)?;
        levels.push(bytes_slice_to_cvs(&raw));

        in_buf = out_buf;
        out_buf = if in_buf.ptr == scratch_a.ptr {
            scratch_b
        } else {
            scratch_a
        };
        cur_len = next_len;
    }

    if cur_len == 2 {
        debug_assert_ne!(in_buf.ptr, out_buf.ptr);
        launch_merkle_level(
            dev,
            fn_merkle,
            stream,
            k_job_buf,
            in_buf,
            out_buf,
            2,
            true,
        )?;
        dev.stream_synchronize(stream)?;
        let mut root_raw = [0u8; 32];
        dev.memcpy_dtoh(&mut root_raw, out_buf)?;
        levels.push(vec![root_raw]);
    }

    let expected = fold_merkle_tree(&job_key, leaves);
    if levels.last() != expected.last() {
        let first_div = levels
            .iter()
            .zip(expected.iter())
            .enumerate()
            .find_map(|(lvl, (g, e))| {
                if g != e {
                    let pos = g.iter().zip(e.iter()).position(|(a, b)| a != b);
                    Some((lvl, g.len(), e.len(), pos))
                } else {
                    None
                }
            });
        return Err(JobPrepError::MerkleParity(format!(
            "leaves={} div={first_div:?} GPU root {:?} != CPU {:?}",
            leaves.len(),
            levels.last().and_then(|l| l.first()).map(hex::encode),
            expected.last().and_then(|l| l.first()).map(hex::encode)
        )));
    }

    ZeroMatrixMerkleTree::from_levels_with_fill(job_key, levels, base_fill, total_bytes)
        .map_err(JobPrepError::InvalidGeometry)
}

#[allow(clippy::too_many_arguments)]
fn fold_tree_on_gpu_compact(
    dev: &dyn GpuDevice,
    fn_merkle: tominer_hal::FunctionHandle,
    stream: StreamHandle,
    k_job_buf: DeviceBuf,
    job_key: [u8; 32],
    zero_leaves_buf: DeviceBuf,
    scratch_a: DeviceBuf,
    scratch_b: DeviceBuf,
    leaf_count: usize,
    nonce_leaf_idx_opt: Option<usize>,
    base_fill: i8,
    total_bytes: usize,
) -> Result<ZeroMatrixMerkleTree, JobPrepError> {
    if leaf_count < 2 {
        return Err(JobPrepError::InvalidGeometry(
            "Merkle tree requires >= 2 leaves".into(),
        ));
    }

    let mut cur_len = leaf_count;
    let mut in_buf = zero_leaves_buf;
    let mut out_buf = scratch_a;
    let mut lvl = 0usize;
    let mut cur_spine_idx = nonce_leaf_idx_opt;
    let mut spine_siblings: Vec<Option<[u8; 32]>> = Vec::new();
    let mut cut_level: Option<usize> = None;
    let mut top_levels: Vec<Vec<[u8; 32]>> = Vec::new();

    while cur_len >= 2 {
        if cut_level.is_none() {
            if let Some(c_idx) = cur_spine_idx {
                let sib_opt = if c_idx % 2 == 1 {
                    Some(c_idx - 1)
                } else if c_idx + 1 < cur_len {
                    Some(c_idx + 1)
                } else {
                    None
                };
                if let Some(sib_idx) = sib_opt {
                    if lvl > 0 {
                        dev.stream_synchronize(stream)?;
                    }
                    let mut sib_bytes = [0u8; 32];
                    let sib_slice = DeviceBuf {
                        ptr: in_buf.ptr + (sib_idx as u64) * 32,
                        bytes: 32,
                    };
                    dev.memcpy_dtoh(&mut sib_bytes, sib_slice)?;
                    spine_siblings.push(Some(sib_bytes));
                } else {
                    spine_siblings.push(None);
                }
                cur_spine_idx = Some(c_idx / 2);
            }
        }

        let is_root = cur_len == 2;
        debug_assert_ne!(in_buf.ptr, out_buf.ptr);
        launch_merkle_level(
            dev,
            fn_merkle,
            stream,
            k_job_buf,
            in_buf,
            out_buf,
            cur_len as u64,
            is_root,
        )?;
        let next_len = cur_len.div_ceil(2);
        if cut_level.is_some() || next_len <= SPARSE_TOP_LEVEL_CUT {
            if cut_level.is_none() {
                cut_level = Some(lvl + 1);
            }
            dev.stream_synchronize(stream)?;
            let mut raw = vec![0u8; next_len * 32];
            dev.memcpy_dtoh(&mut raw, out_buf)?;
            top_levels.push(bytes_slice_to_cvs(&raw));
        }

        in_buf = out_buf;
        out_buf = if in_buf.ptr == scratch_a.ptr {
            scratch_b
        } else {
            scratch_a
        };
        cur_len = next_len;
        lvl += 1;
    }

    let cut_val = cut_level.ok_or_else(|| {
        JobPrepError::InvalidGeometry("compact Merkle fold did not reach root level".into())
    })?;
    let spine = if let Some(orig_leaf_idx) = nonce_leaf_idx_opt {
        let mut c_idx = cur_spine_idx.unwrap_or(0);
        for level_vec in top_levels.iter().take(top_levels.len().saturating_sub(1)) {
            let sib = if c_idx % 2 == 1 {
                Some(level_vec[c_idx - 1])
            } else if c_idx + 1 < level_vec.len() {
                Some(level_vec[c_idx + 1])
            } else {
                None
            };
            spine_siblings.push(sib);
            c_idx /= 2;
        }
        Some(NonceSpineCache {
            key: job_key,
            total_leaves: leaf_count,
            leaf_idx: orig_leaf_idx,
            unpatched_root: top_levels.last().and_then(|l| l.first()).copied().unwrap_or([0u8; 32]),
            siblings: spine_siblings,
        })
    } else {
        None
    };

    ZeroMatrixMerkleTree::from_top_levels_and_spine_with_fill(
        job_key,
        leaf_count,
        cut_val,
        top_levels,
        spine,
        base_fill,
        total_bytes,
    )
    .map_err(JobPrepError::InvalidGeometry)
}

#[allow(clippy::too_many_arguments)]
fn launch_merkle_level(
    dev: &dyn GpuDevice,
    fn_merkle: tominer_hal::FunctionHandle,
    stream: StreamHandle,
    k_job_buf: DeviceBuf,
    in_buf: DeviceBuf,
    out_buf: DeviceBuf,
    in_count: u64,
    is_root: bool,
) -> Result<(), HalError> {
    let out_count = in_count.div_ceil(2);
    let grid_x = out_count.div_ceil(256).max(1) as u32;
    let mut p_k = k_job_buf.ptr;
    let mut p_in = in_buf.ptr;
    let mut p_out = out_buf.ptr;
    let mut count = in_count;
    let mut root_flag: u32 = u32::from(is_root);
    let mut args: [*mut c_void; 5] = [
        (&mut p_k as *mut u64).cast(),
        (&mut p_in as *mut u64).cast(),
        (&mut p_out as *mut u64).cast(),
        (&mut count as *mut u64).cast(),
        (&mut root_flag as *mut u32).cast(),
    ];
    // SAFETY: `args` matches `prl_jobprep_merkle_level(const u32*, const u32*, u32*, u64, u32)`.
    unsafe {
        dev.launch_kernel(fn_merkle, LaunchDims::linear(grid_x, 256), 0, stream, &mut args)
    }
}

fn bytes_slice_to_cvs(bytes: &[u8]) -> Vec<[u8; 32]> {
    bytes
        .chunks_exact(32)
        .map(|ch| ch.try_into().unwrap())
        .collect()
}

/// Converts a 32-byte digest into `[u32; 8]` little-endian words (matching kernel parameter layout).
#[inline]
pub fn digest_to_le_words(digest: &[u8; 32]) -> [u32; 8] {
    let mut out = [0u32; 8];
    for (i, w) in out.iter_mut().enumerate() {
        *w = u32::from_le_bytes(digest[i * 4..i * 4 + 4].try_into().unwrap());
    }
    out
}

#[inline]
pub fn le_words_to_digest(words: &[u32; 8]) -> [u8; 32] {
    words_to_bytes_le(words)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::QualifiedProfile;

    #[test]
    fn consensus_guards_and_compact128_helpers() {
        let p = QualifiedProfile::Gen16x12.params();
        let cfg = MiningConfiguration::from_mining_config(&QualifiedProfile::Gen16x12.mining_config())
            .expect("strided 16x12 config");
        assert!(validate_compact128_geometry(&cfg, &p).is_ok());

        let layout = Compact128BufferLayout::compute(&p, 2).expect("layout");
        assert_eq!(layout.u_b_bytes, 261_120 * 128);
        assert_eq!(layout.u_a_bytes, 2 * 5_120 * 128);
        assert_eq!(layout.w0_bytes, 64);
        assert!(layout.total_device_bytes() < 36 * 1024 * 1024);
        assert_eq!(Compact128BufferLayout::smem_bytes_per_cta(), 101_376);

        // Contiguous 16x12 fails compact128 strided validation.
        let contiguous_cfg = MiningConfiguration::from_params(&p).unwrap();
        assert!(validate_compact128_geometry(&contiguous_cfg, &p).is_err());

        // cert_version > 3 rejected cleanly.
        let backend = tominer_hal::mock::MockBackend::single_rx6700xt();
        use tominer_hal::ComputeBackend;
        let ids = backend.enumerate_devices().unwrap();
        let dev = backend.open_device(&ids[0]).unwrap();
        let mod_h = dev.load_module_bytes(&[0u8; 4]).unwrap();
        let stream = dev.create_stream(tominer_hal::StreamPriority::Low).unwrap();
        let err = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &[0u8; 76],
            QualifiedProfile::SelfTestCompact.params(),
            JobPrepOptions {
                cert_version: 4,
                verify_merkle_parity: false,
                ..Default::default()
            },
        )
        .err()
        .expect("cert_version 4 must fail");
        assert!(err.to_string().contains("cert_version"));

        // Live-mining mock prep produces sparse spine-cached A tree (< 768 B spine) without full leaves.
        let job = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &[0u8; 76],
            QualifiedProfile::SelfTestCompact.params(),
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: false,
                ..Default::default()
            },
        )
        .expect("live mock prep");
        assert!(job.a_tree.cut_level() > 0);
        assert!(job.a_tree.nonce_spine().is_some());
        let proof = job.open_plain_proof(99, 0, 0).expect("open proof");
        assert_eq!(proof.noise_rank, 128);
        assert_eq!(job.base_fill, 0);
        job.free_all(dev.as_ref());
    }

    #[test]
    fn compact128_base_fill_63_prep_and_proof_roundtrip() {
        use crate::pow_ref::{
            compute_commitment_hash, compute_jackpot, compute_noise_for_indices, verify_plain_proof,
        };
        use tominer_core::protocol::{ActiveJob, PearlMiningConfig, SeedDerivation};
        use tominer_hal::ComputeBackend;

        let backend = tominer_hal::mock::MockBackend::single_rx6700xt();
        let ids = backend.enumerate_devices().unwrap();
        let dev = backend.open_device(&ids[0]).unwrap();
        let mod_h = dev.load_module_bytes(&[0u8; 4]).unwrap();
        let stream = dev.create_stream(tominer_hal::StreamPriority::Low).unwrap();

        let p = PearlMiningParams {
            m: 129,
            n: 768,
            k: 2_048,
            rank: 128,
            rows_pattern: 16,
            cols_pattern: 12,
        };
        let cfg = PearlMiningConfig::with_strided_16x12(p);
        let mut header = [0u8; 76];
        header[..4].copy_from_slice(&0x2000_0009u32.to_le_bytes());
        let mut easy_target = [0u8; 32];
        easy_target[2] = 0x29;
        easy_target[3] = 0xff;

        let full_job = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &header,
            p,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: true,
                rows_pattern_spec: cfg.rows_pattern_spec.clone(),
                cols_pattern_spec: cfg.cols_pattern_spec.clone(),
                compact128: true,
                basis_only: false,
                use_base_fill_63: false,
            },
        )
        .expect("full compact128 jobprep");

        let compact_job = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &header,
            p,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: false,
                rows_pattern_spec: cfg.rows_pattern_spec,
                cols_pattern_spec: cfg.cols_pattern_spec,
                compact128: true,
                basis_only: false,
                use_base_fill_63: false,
            },
        )
        .expect("compact compact128 jobprep");

        assert_eq!(full_job.base_fill, 63);
        assert_eq!(full_job.base_fill(), 63);
        assert_eq!(compact_job.base_fill, 63);
        assert_eq!(compact_job.a_tree.base_fill(), 63);
        assert_eq!(compact_job.b_tree.base_fill(), 63);
        assert!(compact_job.a_tree.cut_level() > 0);
        assert!(compact_job.a_tree.nonce_spine().is_some());

        assert_eq!(full_job.root_a, compact_job.root_a);
        assert_eq!(full_job.root_b, compact_job.root_b);
        assert_eq!(full_job.b_noise_seed, compact_job.b_noise_seed);

        let nonce = 77u64;
        let a_seed_full = full_job.compute_nonce_seed(nonce, 3).unwrap();
        let a_seed_compact = compact_job.compute_nonce_seed(nonce, 3).unwrap();
        assert_eq!(a_seed_full, a_seed_compact);

        let proof_full = full_job.open_plain_proof(nonce, 0, 0).expect("open full proof");
        let proof_compact = compact_job
            .open_plain_proof(nonce, 0, 0)
            .expect("open compact proof");
        assert_eq!(proof_full, proof_compact);
        assert!(proof_compact
            .a
            .proof
            .leaf_data
            .iter()
            .all(|l| l.iter().all(|&b| b == 0x3F)));
        assert!(proof_compact
            .bt
            .proof
            .leaf_data
            .iter()
            .all(|l| l.iter().all(|&b| b == 0x3F)));

        let active_job = ActiveJob {
            job_generation: 1,
            job_id: "compact128-const63".into(),
            header_76b: header,
            target_be: easy_target,
            clean_jobs: true,
            cert_version: 3,
            height: Some(155_000),
            diff: Some(1.0),
            params: p,
        };
        let commitment = compute_commitment_hash(
            &compact_job.job_key,
            &proof_compact.a.proof.root,
            &proof_compact.bt.proof.root,
            p.m,
            p.n,
            SeedDerivation::Salted,
        );
        assert_eq!(commitment.0, compact_job.b_noise_seed);
        assert_eq!(commitment.1, a_seed_compact);

        let a_rows: Vec<usize> = compact_job
            .config
            .rows_pattern
            .indices_with_offset(0)
            .into_iter()
            .map(|r| r as usize)
            .collect();
        let b_cols: Vec<usize> = compact_job
            .config
            .cols_pattern
            .indices_with_offset(0)
            .into_iter()
            .map(|c| c as usize)
            .collect();
        let (na, nbt) =
            compute_noise_for_indices(p.k as usize, p.rank as usize, commitment, &a_rows, &b_cols);
        let plus63_a = vec![vec![63i8; p.k as usize]; 16];
        let plus63_b = vec![vec![63i8; p.k as usize]; 12];
        let jp63 = compute_jackpot(16, 12, p.k as usize, 128, &plus63_a, &plus63_b, &na, &nbt);
        let mut samples = [0i32; 8];
        for i in 0..8 {
            samples[i] = jp63[i] as i32;
        }

        verify_plain_proof(&active_job, &proof_compact, Some(&samples))
            .expect("compact128 +63 proof and sample_words must verify");

        full_job.free_all(dev.as_ref());
        compact_job.free_all(dev.as_ref());
    }

    #[test]
    fn compact128_and_basis_only_skip_dead_duplicate_vram_allocations() {
        use tominer_core::protocol::PearlMiningConfig;
        use tominer_hal::ComputeBackend;

        let backend = tominer_hal::mock::MockBackend::single_rx6700xt();
        let ids = backend.enumerate_devices().unwrap();
        let dev = backend.open_device(&ids[0]).unwrap();
        let mod_h = dev.load_module_bytes(&[0u8; 4]).unwrap();
        let stream = dev.create_stream(tominer_hal::StreamPriority::Low).unwrap();
        let header = [0x33u8; 76];

        let (free_initial, _) = dev.free_and_total_vram().unwrap();

        // 1. compact128 (Gen16x12 live path): 0 bytes of persistent VRAM held in PreparedGpuJob
        //    (previously wasted ~33.0 MiB in dead noise_b_t/noise_a/perm_a/perm_b buffers).
        let gen16 = QualifiedProfile::Gen16x12.mining_config();
        let mut c128_job = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &header,
            gen16.params,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: false,
                rows_pattern_spec: gen16.rows_pattern_spec,
                cols_pattern_spec: gen16.cols_pattern_spec,
                compact128: true,
                basis_only: false,
                use_base_fill_63: false,
            },
        )
        .expect("Gen16x12 compact128 prep");
        let (free_after_c128, _) = dev.free_and_total_vram().unwrap();
        assert_eq!(
            free_after_c128, free_initial,
            "compact128 PreparedGpuJob must allocate 0 persistent device bytes"
        );
        assert_eq!(c128_job.noise_a_buf, DeviceBuf { ptr: 0, bytes: 0 });
        assert_eq!(c128_job.noise_b_t_buf, DeviceBuf { ptr: 0, bytes: 0 });
        assert_eq!(c128_job.a_noise_seed_buf, DeviceBuf { ptr: 0, bytes: 0 });
        assert_eq!(c128_job.k_job_buf, DeviceBuf { ptr: 0, bytes: 0 });
        assert_eq!(c128_job.perm_a_buf, DeviceBuf { ptr: 0, bytes: 0 });
        assert_eq!(c128_job.perm_b_buf, DeviceBuf { ptr: 0, bytes: 0 });
        assert_eq!(c128_job.b_noise_seed_buf, DeviceBuf { ptr: 0, bytes: 0 });
        // Safe no-op calls on skipped buffers:
        let seed = c128_job
            .prepare_nonce_on_stream(dev.as_ref(), mod_h, stream, 42, 3)
            .expect("prepare_nonce_on_stream on compact128");
        assert_eq!(seed, c128_job.compute_nonce_seed(42, 3).unwrap());
        c128_job
            .ensure_cert_version_on_stream(dev.as_ref(), mod_h, stream, 2)
            .expect("ensure_cert_version_on_stream on compact128");
        let _proof = c128_job.open_plain_proof(42, 0, 0).expect("open_plain_proof");
        c128_job.free_all(dev.as_ref());
        assert_eq!(dev.free_and_total_vram().unwrap().0, free_initial);

        // 2. basis_only (RDNA2 strided 8x16 Main8192 + RDNA3/4 WMMA packed): also 0 persistent VRAM!
        let r2_cfg = PearlMiningConfig::with_strided_rdna2_8x16(QualifiedProfile::Main8192.params());
        let basis_job = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &header,
            r2_cfg.params,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: false,
                rows_pattern_spec: r2_cfg.rows_pattern_spec,
                cols_pattern_spec: r2_cfg.cols_pattern_spec,
                compact128: false,
                basis_only: true,
                use_base_fill_63: true,
            },
        )
        .expect("Main8192 basis_only prep");
        assert_eq!(
            dev.free_and_total_vram().unwrap().0,
            free_initial,
            "basis_only PreparedGpuJob must allocate 0 persistent device bytes"
        );
        assert_eq!(basis_job.noise_a_buf.ptr, 0);
        assert_eq!(basis_job.noise_b_t_buf.ptr, 0);
        assert_eq!(basis_job.perm_a_buf.ptr, 0);
        assert_eq!(basis_job.perm_b_buf.ptr, 0);
        basis_job.free_all(dev.as_ref());
        assert_eq!(dev.free_and_total_vram().unwrap().0, free_initial);

        // 3. Dense mode still allocates noise_a + noise_b_t, and release_per_nonce_scratch reclaims A.
        let dense_p = QualifiedProfile::SelfTestCompact.params();
        let mut dense_job = prepare_gpu_job_with_options(
            dev.as_ref(),
            mod_h,
            stream,
            &header,
            dense_p,
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: false,
                ..Default::default()
            },
        )
        .expect("dense prep");
        assert_ne!(dense_job.noise_a_buf.ptr, 0);
        assert_ne!(dense_job.noise_b_t_buf.ptr, 0);
        let free_dense_full = dev.free_and_total_vram().unwrap().0;
        assert!(free_dense_full < free_initial);
        let expected_reclaimed = (dense_job.noise_a_buf.bytes
            + dense_job.perm_a_buf.bytes
            + dense_job.a_noise_seed_buf.bytes) as u64;
        dense_job.release_per_nonce_scratch(dev.as_ref());
        assert_eq!(dense_job.noise_a_buf.ptr, 0);
        assert_eq!(dense_job.perm_a_buf.ptr, 0);
        assert_eq!(dense_job.a_noise_seed_buf.ptr, 0);
        assert_ne!(dense_job.noise_b_t_buf.ptr, 0);
        assert_eq!(
            dev.free_and_total_vram().unwrap().0,
            free_dense_full + expected_reclaimed
        );
        dense_job.free_all(dev.as_ref());
        assert_eq!(dev.free_and_total_vram().unwrap().0, free_initial);
    }

    #[test]
    fn prepare_nonce_on_stream_synchronizes_htod_before_returning() {
        use std::sync::Mutex;
        use tominer_hal::{
            CompiledLane, ComputeBackend, EventHandle, EventSync, FunctionHandle, GpuIdentity,
            HalError, LaneProfile, MemoryClockSnapshot, MockBackend, PinnedBuf, StreamPriority,
            SyncPolicy, VerifiedBundle, VramQuarantine,
        };

        struct RecordingDevice {
            inner: Box<dyn GpuDevice>,
            id: GpuIdentity,
            ops: Mutex<Vec<&'static str>>,
        }

        impl GpuDevice for RecordingDevice {
            fn identity(&self) -> &GpuIdentity { &self.id }
            fn make_current(&self) -> Result<(), HalError> { self.inner.make_current() }
            fn free_and_total_vram(&self) -> Result<(u64, u64), HalError> { self.inner.free_and_total_vram() }
            fn alloc_device(&self, bytes: usize, align: usize) -> Result<DeviceBuf, HalError> { self.inner.alloc_device(bytes, align) }
            unsafe fn free_device(&self, buf: DeviceBuf) -> Result<(), HalError> { unsafe { self.inner.free_device(buf) } }
            fn alloc_pinned_mapped(&self, bytes: usize) -> Result<PinnedBuf, HalError> { self.inner.alloc_pinned_mapped(bytes) }
            unsafe fn free_pinned_mapped(&self, buf: PinnedBuf) -> Result<(), HalError> { unsafe { self.inner.free_pinned_mapped(buf) } }
            fn memcpy_htod(&self, dst: DeviceBuf, src: &[u8]) -> Result<(), HalError> { self.inner.memcpy_htod(dst, src) }
            fn memcpy_dtoh(&self, dst: &mut [u8], src: DeviceBuf) -> Result<(), HalError> { self.inner.memcpy_dtoh(dst, src) }
            unsafe fn memcpy_htod_async(&self, dst: DeviceBuf, src: &[u8], stream: StreamHandle) -> Result<(), HalError> {
                self.ops.lock().unwrap().push("htod_async");
                unsafe { self.inner.memcpy_htod_async(dst, src, stream) }
            }
            unsafe fn memcpy_dtoh_async(&self, dst: &mut [u8], src: DeviceBuf, stream: StreamHandle) -> Result<(), HalError> {
                unsafe { self.inner.memcpy_dtoh_async(dst, src, stream) }
            }
            fn memset_d32_async(&self, dst: DeviceBuf, value: u32, count: usize, stream: StreamHandle) -> Result<(), HalError> {
                self.inner.memset_d32_async(dst, value, count, stream)
            }
            fn load_module_bytes(&self, code_obj: &[u8]) -> Result<ModuleHandle, HalError> { self.inner.load_module_bytes(code_obj) }
            unsafe fn unload_module(&self, module: ModuleHandle) -> Result<(), HalError> { unsafe { self.inner.unload_module(module) } }
            fn get_function(&self, module: ModuleHandle, name: &str) -> Result<FunctionHandle, HalError> { self.inner.get_function(module, name) }
            unsafe fn launch_kernel(&self, func: FunctionHandle, dims: LaunchDims, shared_mem_bytes: u32, stream: StreamHandle, kernel_params: &mut [*mut c_void]) -> Result<(), HalError> {
                self.ops.lock().unwrap().push("launch");
                unsafe { self.inner.launch_kernel(func, dims, shared_mem_bytes, stream, kernel_params) }
            }
            fn create_stream(&self, priority: StreamPriority) -> Result<StreamHandle, HalError> { self.inner.create_stream(priority) }
            unsafe fn destroy_stream(&self, stream: StreamHandle) -> Result<(), HalError> { unsafe { self.inner.destroy_stream(stream) } }
            fn stream_synchronize(&self, stream: StreamHandle) -> Result<(), HalError> {
                self.ops.lock().unwrap().push("stream_sync");
                self.inner.stream_synchronize(stream)
            }
            fn stream_wait_event(&self, stream: StreamHandle, event: EventHandle) -> Result<(), HalError> { self.inner.stream_wait_event(stream, event) }
            fn device_synchronize(&self) -> Result<(), HalError> { self.inner.device_synchronize() }
            fn create_event(&self, blocking: bool) -> Result<EventHandle, HalError> { self.inner.create_event(blocking) }
            unsafe fn destroy_event(&self, event: EventHandle) -> Result<(), HalError> { unsafe { self.inner.destroy_event(event) } }
            fn event_record(&self, event: EventHandle, stream: StreamHandle) -> Result<(), HalError> { self.inner.event_record(event, stream) }
            fn event_query(&self, event: EventHandle) -> Result<bool, HalError> { self.inner.event_query(event) }
            fn event_synchronize(&self, event: EventHandle) -> Result<(), HalError> { self.inner.event_synchronize(event) }
            fn configure_l2_persistence(&self, stream: StreamHandle, base_ptr: u64, bytes: usize, hit_ratio: f32) -> Result<usize, HalError> {
                self.inner.configure_l2_persistence(stream, base_ptr, bytes, hit_ratio)
            }
            fn reset_l2_persistence(&self, stream: StreamHandle) -> Result<(), HalError> { self.inner.reset_l2_persistence(stream) }
            fn probe_loaded_clocks(&self, stream: StreamHandle) -> Result<MemoryClockSnapshot, HalError> { self.inner.probe_loaded_clocks(stream) }
            fn load_lane(&self, bundle: &VerifiedBundle, clock: MemoryClockSnapshot, override_profile: Option<LaneProfile>) -> Result<Box<dyn CompiledLane>, HalError> {
                self.inner.load_lane(bundle, clock, override_profile)
            }
            fn vram_quarantine(&self) -> &dyn VramQuarantine { self.inner.vram_quarantine() }
            fn create_event_sync(&self, policy: SyncPolicy) -> Result<Box<dyn EventSync>, HalError> { self.inner.create_event_sync(policy) }
        }

        let backend = MockBackend::single_rx6700xt();
        let raw_id = backend.enumerate_devices().unwrap()[0].clone();
        let inner = backend.open_device(&raw_id).unwrap();
        let stream = inner.create_stream(StreamPriority::Low).unwrap();
        let mod_h = inner.load_module_bytes(b"fake").unwrap();
        let header = [0x22u8; 76];
        let job = prepare_gpu_job_with_options(
            inner.as_ref(),
            mod_h,
            stream,
            &header,
            QualifiedProfile::SelfTestCompact.params(),
            JobPrepOptions {
                cert_version: 3,
                verify_merkle_parity: false,
                ..Default::default()
            },
        )
        .unwrap();

        let mut non_mock_id = raw_id;
        non_mock_id.name = "Simulated HIP GPU".into();
        let rec = RecordingDevice {
            inner,
            id: non_mock_id,
            ops: Mutex::new(Vec::new()),
        };

        let seed = job
            .prepare_nonce_on_stream(&rec, mod_h, stream, 7, 3)
            .expect("prepare_nonce_on_stream");
        let ops = rec.ops.lock().unwrap().clone();
        assert_eq!(
            ops,
            vec!["htod_async", "stream_sync", "launch", "launch"],
            "stack-local a_noise_seed HtoD DMA must be synchronized before returning or launching kernels"
        );
        let mut dev_seed = [0u8; 32];
        rec.memcpy_dtoh(&mut dev_seed, job.a_noise_seed_buf).unwrap();
        assert_eq!(dev_seed, seed);
        job.free_all(&rec);
    }

    /// Non-mock simulated GPU device executing `prl_jobprep_*` Merkle kernels on real byte-addressed
    /// allocations while recording exact live and peak VRAM bytes.
    struct SimMerkleGpuDevice {
        id: tominer_hal::GpuIdentity,
        expose_range_kernel: bool,
        state: std::sync::Mutex<SimGpuMem>,
    }

    struct SimGpuMem {
        next_ptr: u64,
        allocs: std::collections::BTreeMap<u64, Vec<u8>>,
        current_bytes: usize,
        peak_bytes: usize,
        merkle_launches: usize,
        range_launches: usize,
    }

    impl SimMerkleGpuDevice {
        fn new(expose_range_kernel: bool) -> Self {
            use tominer_hal::{ComputeBackend, MockBackend};
            let backend = MockBackend::single_rx6700xt();
            let mut id = backend.enumerate_devices().unwrap()[0].clone();
            id.name = "Simulated Merkle GPU".into();
            Self {
                id,
                expose_range_kernel,
                state: std::sync::Mutex::new(SimGpuMem {
                    next_ptr: 0x1000_0000,
                    allocs: std::collections::BTreeMap::new(),
                    current_bytes: 0,
                    peak_bytes: 0,
                    merkle_launches: 0,
                    range_launches: 0,
                }),
            }
        }

        fn reset_peak_to_current(&self) {
            let mut st = self.state.lock().unwrap();
            st.peak_bytes = st.current_bytes;
        }

        fn peak_bytes(&self) -> usize {
            self.state.lock().unwrap().peak_bytes
        }

        fn current_bytes(&self) -> usize {
            self.state.lock().unwrap().current_bytes
        }

        fn merkle_launches(&self) -> usize {
            self.state.lock().unwrap().merkle_launches
        }

        fn range_launches(&self) -> usize {
            self.state.lock().unwrap().range_launches
        }

        fn read_slice(mem: &SimGpuMem, ptr: u64, len: usize) -> Vec<u8> {
            let (&base, buf) = mem
                .allocs
                .range(..=ptr)
                .next_back()
                .expect("valid device ptr");
            let off = (ptr - base) as usize;
            buf[off..off + len].to_vec()
        }

        fn write_slice(mem: &mut SimGpuMem, ptr: u64, data: &[u8]) {
            let (&base, buf) = mem
                .allocs
                .range_mut(..=ptr)
                .next_back()
                .expect("valid device ptr");
            let off = (ptr - base) as usize;
            buf[off..off + data.len()].copy_from_slice(data);
        }
    }

    const FN_ZERO_CV: u64 = 1;
    const FN_ZERO_LEAF_CVS: u64 = 2;
    const FN_CONST_LEAF_CVS: u64 = 3;
    const FN_CONST_LEAF_CVS_RANGE: u64 = 4;
    const FN_MERKLE_LEVEL: u64 = 5;
    const FN_GEN_PERM: u64 = 6;
    const FN_EXPAND_NOISE: u64 = 7;

    impl GpuDevice for SimMerkleGpuDevice {
        fn identity(&self) -> &tominer_hal::GpuIdentity {
            &self.id
        }
        fn make_current(&self) -> Result<(), HalError> {
            Ok(())
        }
        fn free_and_total_vram(&self) -> Result<(u64, u64), HalError> {
            let used = self.current_bytes() as u64;
            let total: u64 = 12 * 1024 * 1024 * 1024;
            Ok((total.saturating_sub(used), total))
        }
        fn alloc_device(&self, bytes: usize, _align: usize) -> Result<DeviceBuf, HalError> {
            let mut st = self.state.lock().unwrap();
            let ptr = st.next_ptr;
            // Leave generous address spacing between allocations so ptr lookup is exact.
            let step = (bytes as u64).max(4096).next_multiple_of(4096) + 4096;
            st.next_ptr = st.next_ptr.checked_add(step).expect("sim addr overflow");
            st.allocs.insert(ptr, vec![0u8; bytes]);
            st.current_bytes += bytes;
            if st.current_bytes > st.peak_bytes {
                st.peak_bytes = st.current_bytes;
            }
            Ok(DeviceBuf { ptr, bytes })
        }
        unsafe fn free_device(&self, buf: DeviceBuf) -> Result<(), HalError> {
            let mut st = self.state.lock().unwrap();
            if let Some(removed) = st.allocs.remove(&buf.ptr) {
                st.current_bytes = st.current_bytes.saturating_sub(removed.len());
            }
            Ok(())
        }
        fn alloc_pinned_mapped(&self, _bytes: usize) -> Result<tominer_hal::PinnedBuf, HalError> {
            Err(HalError::InvalidArg("sim".into()))
        }
        unsafe fn free_pinned_mapped(&self, _buf: tominer_hal::PinnedBuf) -> Result<(), HalError> {
            Ok(())
        }
        fn memcpy_htod(&self, dst: DeviceBuf, src: &[u8]) -> Result<(), HalError> {
            if src.len() > dst.bytes {
                return Err(HalError::InvalidArg("htod overflow".into()));
            }
            let mut st = self.state.lock().unwrap();
            Self::write_slice(&mut st, dst.ptr, src);
            Ok(())
        }
        fn memcpy_dtoh(&self, dst: &mut [u8], src: DeviceBuf) -> Result<(), HalError> {
            if dst.len() > src.bytes {
                return Err(HalError::InvalidArg("dtoh overflow".into()));
            }
            let st = self.state.lock().unwrap();
            let data = Self::read_slice(&st, src.ptr, dst.len());
            dst.copy_from_slice(&data);
            Ok(())
        }
        unsafe fn memcpy_htod_async(
            &self,
            dst: DeviceBuf,
            src: &[u8],
            _stream: StreamHandle,
        ) -> Result<(), HalError> {
            self.memcpy_htod(dst, src)
        }
        unsafe fn memcpy_dtoh_async(
            &self,
            dst: &mut [u8],
            src: DeviceBuf,
            _stream: StreamHandle,
        ) -> Result<(), HalError> {
            self.memcpy_dtoh(dst, src)
        }
        fn memset_d32_async(
            &self,
            _dst: DeviceBuf,
            _value: u32,
            _count: usize,
            _stream: StreamHandle,
        ) -> Result<(), HalError> {
            Ok(())
        }
        fn load_module_bytes(&self, _code_obj: &[u8]) -> Result<ModuleHandle, HalError> {
            Ok(ModuleHandle(1))
        }
        unsafe fn unload_module(&self, _module: ModuleHandle) -> Result<(), HalError> {
            Ok(())
        }
        fn get_function(
            &self,
            _module: ModuleHandle,
            name: &str,
        ) -> Result<tominer_hal::FunctionHandle, HalError> {
            match name {
                "prl_jobprep_zero_cv" => Ok(tominer_hal::FunctionHandle(FN_ZERO_CV)),
                "prl_jobprep_zero_leaf_cvs" => Ok(tominer_hal::FunctionHandle(FN_ZERO_LEAF_CVS)),
                "prl_jobprep_const_leaf_cvs" => Ok(tominer_hal::FunctionHandle(FN_CONST_LEAF_CVS)),
                "prl_jobprep_const_leaf_cvs_range" if self.expose_range_kernel => {
                    Ok(tominer_hal::FunctionHandle(FN_CONST_LEAF_CVS_RANGE))
                }
                "prl_jobprep_merkle_level" => Ok(tominer_hal::FunctionHandle(FN_MERKLE_LEVEL)),
                "prl_jobprep_gen_perm" => Ok(tominer_hal::FunctionHandle(FN_GEN_PERM)),
                "prl_jobprep_expand_noise" => Ok(tominer_hal::FunctionHandle(FN_EXPAND_NOISE)),
                other => Err(HalError::InvalidArg(format!("symbol not found: {other}"))),
            }
        }
        unsafe fn launch_kernel(
            &self,
            func: tominer_hal::FunctionHandle,
            _dims: LaunchDims,
            _shared_mem_bytes: u32,
            _stream: StreamHandle,
            args: &mut [*mut c_void],
        ) -> Result<(), HalError> {
            use rayon::prelude::*;
            let mut st = self.state.lock().unwrap();
            match func.0 {
                FN_ZERO_CV => {
                    let p_k = *(args[0] as *const u64);
                    let p_cvs = *(args[1] as *const u64);
                    let p_root = *(args[2] as *const u64);
                    let key: [u8; 32] = Self::read_slice(&st, p_k, 32).try_into().unwrap();
                    let cache = compute_const_cv_cache(&key, 0);
                    let mut flat = Vec::with_capacity(ZERO_SEED_CHUNKS * 32);
                    for cv in &cache.leaf_cvs {
                        flat.extend_from_slice(cv);
                    }
                    Self::write_slice(&mut st, p_cvs, &flat);
                    Self::write_slice(&mut st, p_root, &cache.subtree_root);
                }
                FN_ZERO_LEAF_CVS => {
                    let p_k = *(args[0] as *const u64);
                    let p_out = *(args[1] as *const u64);
                    let total_leaves = *(args[2] as *const u64) as usize;
                    let key: [u8; 32] = Self::read_slice(&st, p_k, 32).try_into().unwrap();
                    let mut out = vec![0u8; total_leaves * 32];
                    compute_const_leaf_range_parallel_bytes(
                        &key,
                        0,
                        total_leaves * MERKLE_CHUNK_BYTES,
                        0,
                        total_leaves,
                        &mut out,
                    );
                    Self::write_slice(&mut st, p_out, &out);
                }
                FN_CONST_LEAF_CVS => {
                    let p_k = *(args[0] as *const u64);
                    let p_out = *(args[1] as *const u64);
                    let total_leaves = *(args[2] as *const u64) as usize;
                    let total_bytes = *(args[3] as *const u64) as usize;
                    let fill_u32 = *(args[4] as *const u32);
                    let key: [u8; 32] = Self::read_slice(&st, p_k, 32).try_into().unwrap();
                    let mut out = vec![0u8; total_leaves * 32];
                    compute_const_leaf_range_parallel_bytes(
                        &key,
                        (fill_u32 & 0xFF) as u8 as i8,
                        total_bytes,
                        0,
                        total_leaves,
                        &mut out,
                    );
                    Self::write_slice(&mut st, p_out, &out);
                }
                FN_CONST_LEAF_CVS_RANGE => {
                    st.range_launches += 1;
                    let p_k = *(args[0] as *const u64);
                    let p_out = *(args[1] as *const u64);
                    let start_leaf = *(args[2] as *const u64) as usize;
                    let leaf_count = *(args[3] as *const u64) as usize;
                    let total_bytes = *(args[4] as *const u64) as usize;
                    let fill_u32 = *(args[5] as *const u32);
                    let key: [u8; 32] = Self::read_slice(&st, p_k, 32).try_into().unwrap();
                    let mut out = vec![0u8; leaf_count * 32];
                    compute_const_leaf_range_parallel_bytes(
                        &key,
                        (fill_u32 & 0xFF) as u8 as i8,
                        total_bytes,
                        start_leaf,
                        start_leaf + leaf_count,
                        &mut out,
                    );
                    Self::write_slice(&mut st, p_out, &out);
                }
                FN_MERKLE_LEVEL => {
                    st.merkle_launches += 1;
                    let p_k = *(args[0] as *const u64);
                    let p_in = *(args[1] as *const u64);
                    let p_out = *(args[2] as *const u64);
                    let in_count = *(args[3] as *const u64) as usize;
                    let is_root = *(args[4] as *const u32) != 0;
                    let key: [u8; 32] = Self::read_slice(&st, p_k, 32).try_into().unwrap();
                    let in_raw = Self::read_slice(&st, p_in, in_count * 32);
                    let out_count = in_count.div_ceil(2);
                    let mut out = vec![0u8; out_count * 32];
                    out.par_chunks_mut(32).enumerate().for_each(|(i, dst)| {
                        let left_off = (i * 2) * 32;
                        let left: [u8; 32] = in_raw[left_off..left_off + 32].try_into().unwrap();
                        if i * 2 + 1 < in_count {
                            let right_off = (i * 2 + 1) * 32;
                            let right: [u8; 32] =
                                in_raw[right_off..right_off + 32].try_into().unwrap();
                            let parent = blake3_keyed_parent_cv(&key, &left, &right, is_root);
                            dst.copy_from_slice(&parent);
                        } else {
                            dst.copy_from_slice(&left);
                        }
                    });
                    Self::write_slice(&mut st, p_out, &out);
                }
                FN_GEN_PERM | FN_EXPAND_NOISE => {}
                other => return Err(HalError::InvalidArg(format!("unknown sim fn {other}"))),
            }
            Ok(())
        }
        fn create_stream(&self, _priority: tominer_hal::StreamPriority) -> Result<StreamHandle, HalError> {
            Ok(StreamHandle(1))
        }
        unsafe fn destroy_stream(&self, _stream: StreamHandle) -> Result<(), HalError> {
            Ok(())
        }
        fn stream_synchronize(&self, _stream: StreamHandle) -> Result<(), HalError> {
            Ok(())
        }
        fn stream_wait_event(&self, _stream: StreamHandle, _event: tominer_hal::EventHandle) -> Result<(), HalError> {
            Ok(())
        }
        fn device_synchronize(&self) -> Result<(), HalError> {
            Ok(())
        }
        fn create_event(&self, _blocking: bool) -> Result<tominer_hal::EventHandle, HalError> {
            Ok(tominer_hal::EventHandle(1))
        }
        unsafe fn destroy_event(&self, _event: tominer_hal::EventHandle) -> Result<(), HalError> {
            Ok(())
        }
        fn event_record(&self, _event: tominer_hal::EventHandle, _stream: StreamHandle) -> Result<(), HalError> {
            Ok(())
        }
        fn event_query(&self, _event: tominer_hal::EventHandle) -> Result<bool, HalError> {
            Ok(true)
        }
        fn event_synchronize(&self, _event: tominer_hal::EventHandle) -> Result<(), HalError> {
            Ok(())
        }
        fn configure_l2_persistence(&self, _stream: StreamHandle, _base_ptr: u64, _bytes: usize, _hit_ratio: f32) -> Result<usize, HalError> {
            Ok(0)
        }
        fn reset_l2_persistence(&self, _stream: StreamHandle) -> Result<(), HalError> {
            Ok(())
        }
        fn probe_loaded_clocks(&self, _stream: StreamHandle) -> Result<tominer_hal::MemoryClockSnapshot, HalError> {
            Ok(tominer_hal::MemoryClockSnapshot::default())
        }
        fn load_lane(&self, _bundle: &tominer_hal::VerifiedBundle, _clock: tominer_hal::MemoryClockSnapshot, _override_profile: Option<tominer_hal::LaneProfile>) -> Result<Box<dyn tominer_hal::CompiledLane>, HalError> {
            Err(HalError::InvalidArg("sim".into()))
        }
        fn vram_quarantine(&self) -> &dyn tominer_hal::VramQuarantine {
            unreachable!("not used in jobprep tests")
        }
        fn create_event_sync(&self, _policy: tominer_hal::SyncPolicy) -> Result<Box<dyn tominer_hal::EventSync>, HalError> {
            Err(HalError::InvalidArg("sim".into()))
        }
    }

    #[test]
    fn streaming_merkle_slab_boundary_cases_match_full_cpu_pow_ref() {
        use crate::pow_ref::verify_merkle_proof;

        let dev = SimMerkleGpuDevice::new(false);
        let stream = dev.create_stream(tominer_hal::StreamPriority::Low).unwrap();
        let mod_h = dev.load_module_bytes(&[]).unwrap();
        let fn_merkle = dev.get_function(mod_h, "prl_jobprep_merkle_level").unwrap();
        let fn_zero = dev.get_function(mod_h, "prl_jobprep_zero_leaf_cvs").unwrap();
        let fn_const = dev.get_function(mod_h, "prl_jobprep_const_leaf_cvs").unwrap();

        let job_key = *blake3::hash(b"h2-streaming-slab-boundary-test").as_bytes();
        let k_job_buf = dev.alloc_device(32, 64).unwrap();
        dev.memcpy_htod(k_job_buf, &job_key).unwrap();

        let slab_log2 = 4usize; // 16 leaves per slab to exercise every boundary exhaustively
        let slab_cap = 1usize << slab_log2;
        let slab_buf = dev.alloc_device(slab_cap * 32, 256).unwrap();
        let scratch_a = dev.alloc_device(slab_cap.div_ceil(2) * 32, 256).unwrap();
        let scratch_b = dev.alloc_device(slab_cap.div_ceil(4) * 32, 256).unwrap();

        for (base_fill, partial_tail) in [(0i8, 0usize), (63i8, 0usize), (63i8, 137usize)] {
            for cut_limit in [4usize, 8usize] {
                for &leaf_count in &[17usize, 18, 19, 31, 32, 33, 65, 130] {
                    let total_bytes = leaf_count * MERKLE_CHUNK_BYTES - partial_tail;
                    let cpu_full = ZeroMatrixMerkleTree::build_const_tree(
                        job_key,
                        leaf_count,
                        base_fill,
                        total_bytes,
                    );
                    for &nonce_idx in &[0usize, leaf_count / 2, leaf_count - 1] {
                        let mut ctx = StreamingMerkleGpuCtx {
                            dev: &dev,
                            stream,
                            fn_merkle,
                            fn_zero_leaf: (base_fill == 0).then_some(fn_zero),
                            fn_const_leaf: (base_fill != 0).then_some(fn_const),
                            fn_const_leaf_range: None,
                            k_job_buf,
                            slab_leaves_buf: slab_buf,
                            scratch_a_buf: scratch_a,
                            scratch_b_buf: scratch_b,
                            job_key,
                            base_fill,
                            slab_log2,
                            cut_limit,
                            host_slab_staging: Vec::new(),
                        };
                        let gpu_tree = ctx
                            .build_tree(leaf_count, total_bytes, Some(nonce_idx), 0, true)
                            .expect("streaming GPU Merkle build_tree must match CPU parity");
                        assert_eq!(gpu_tree.root(), cpu_full.root());

                        let nonce_data = encode_nonce_leaf(0xDEAD_BEEF_CAFE_0000 | nonce_idx as u64);
                        let nonce_cv =
                            blake3_keyed_chunk_cv(&job_key, &nonce_data, nonce_idx as u64);
                        assert_eq!(
                            gpu_tree.root_with_patched_leaf(nonce_idx, nonce_cv),
                            cpu_full.root_with_patched_leaf(nonce_idx, nonce_cv),
                            "patched root mismatch leaves={leaf_count} nonce_idx={nonce_idx} fill={base_fill} tail={partial_tail}"
                        );

                        let open_indices = vec![0, (leaf_count / 3).min(leaf_count - 1), leaf_count - 1];
                        let p_gpu = gpu_tree.open_multileaf_proof(
                            &open_indices,
                            Some((nonce_idx, nonce_cv, nonce_data)),
                        );
                        let p_cpu = cpu_full.open_multileaf_proof(
                            &open_indices,
                            Some((nonce_idx, nonce_cv, nonce_data)),
                        );
                        assert_eq!(p_gpu, p_cpu);
                        verify_merkle_proof(&job_key, &p_gpu, "sim").unwrap();
                    }
                }
            }
        }

        unsafe {
            let _ = dev.free_device(scratch_b);
            let _ = dev.free_device(scratch_a);
            let _ = dev.free_device(slab_buf);
            let _ = dev.free_device(k_job_buf);
        }
    }

    #[test]
    fn h2_streaming_gpu_jobprep_bounds_vram_under_64_mib_and_matches_cpu_pow_ref() {
        use crate::params::{estimate_merkle_workspace_bytes, estimate_vram_bytes};
        use crate::pow_ref::verify_merkle_proof;
        use tominer_core::protocol::PearlMiningConfig;

        let mut header = [0x42u8; 76];
        header[..4].copy_from_slice(&0x2000_0003u32.to_le_bytes());

        // Multi-slab geometries (> MERKLE_STREAM_SLAB_LEAVES = 524,288 leaves -> 2 full slabs)
        // plus DefaultArch (131,072 leaves -> 1 slab), exercising real BLAKE3 cryptographic parity
        // across Gen16x12 strided 16x12, RDNA2 strided 8x16, and DefaultArch (both base_fill=0 and
        // base_fill=+63, initial bind and in-place rebind, with and without optional range kernel).
        let multi_slab_16x12 = PearlMiningConfig::with_strided_16x12(PearlMiningParams {
            m: 5_121,
            n: 16_896, // 16_896 * 32_768 / 1024 = 540,672 leaves (> 524,288 -> 2 slabs), % 384 == 0
            k: 32_768,
            rank: 128,
            rows_pattern: 16,
            cols_pattern: 12,
        });
        let multi_slab_8x16 = PearlMiningConfig::with_strided_rdna2_8x16(PearlMiningParams {
            m: 4_097,
            n: 16_640, // 16_640 * 32_768 / 1024 = 532,480 leaves (> 524,288 -> 2 slabs), % 256 == 0
            k: 32_768,
            rank: 128,
            rows_pattern: 8,
            cols_pattern: 16,
        });
        let default_arch = QualifiedProfile::DefaultArch.mining_config();

        for (expose_range, cases) in [
            (
                false,
                vec![
                    ("DefaultArch/fill0", default_arch.clone(), false, true, false),
                    ("DefaultArch/fill63", default_arch.clone(), false, true, true),
                    ("Gen8x16/fill0", multi_slab_8x16.clone(), false, true, false),
                    ("Gen8x16/fill63", multi_slab_8x16.clone(), false, true, true),
                    ("Gen16x12/fill63", multi_slab_16x12.clone(), true, false, false),
                ],
            ),
            (
                true,
                vec![("Gen16x12/fill63-range", multi_slab_16x12.clone(), true, false, false)],
            ),
        ] {
            let dev = SimMerkleGpuDevice::new(expose_range);
            let stream = dev.create_stream(tominer_hal::StreamPriority::Low).unwrap();
            let mod_h = dev.load_module_bytes(&[]).unwrap();

            for (label, cfg, compact128, basis_only, use_base_fill_63) in cases {
                let params = cfg.params;

                // Simulate persistent basis buffers resident across initial bind + in-place rebind.
                let persistent_bytes = (params.n as usize) * (params.rank as usize)
                    + 4 * (params.search_m() as usize) * (params.rank as usize);
                let persistent_buf = dev.alloc_device(persistent_bytes, 256).unwrap();

                for rebind_round in 0..2u8 {
                    header[75] = rebind_round;
                    dev.reset_peak_to_current();
                    let base_live = dev.current_bytes();

                    // Round 1 enables `verify_merkle_parity: true` to cross-check streaming GPU
                    // folding against CPU `pow_ref` directly inside `prepare_gpu_job_with_options`.
                    let gpu_job = prepare_gpu_job_with_options(
                        &dev,
                        mod_h,
                        stream,
                        &header,
                        params,
                        JobPrepOptions {
                            cert_version: 3,
                            verify_merkle_parity: rebind_round == 1,
                            rows_pattern_spec: cfg.rows_pattern_spec.clone(),
                            cols_pattern_spec: cfg.cols_pattern_spec.clone(),
                            compact128,
                            basis_only,
                            use_base_fill_63,
                        },
                    )
                    .expect("streaming GPU jobprep");

                    let merkle_peak = dev.peak_bytes() - base_live;
                    let expected_ws = estimate_merkle_workspace_bytes(&params) as usize;
                    assert!(
                        merkle_peak <= 64 * 1024 * 1024,
                        "{label} round={rebind_round} peak Merkle VRAM {merkle_peak} > 64 MiB"
                    );
                    assert_eq!(
                        merkle_peak,
                        expected_ws + 32,
                        "{label} round={rebind_round} peak Merkle VRAM must match estimate_merkle_workspace_bytes + 32 B"
                    );
                    assert!(
                        dev.peak_bytes() as u64 <= estimate_vram_bytes(&params, true),
                        "{label} total peak {} exceeded estimate_vram_bytes {}",
                        dev.peak_bytes(),
                        estimate_vram_bytes(&params, true)
                    );
                    assert_eq!(
                        dev.current_bytes(),
                        base_live,
                        "temporary Merkle workspace must be fully freed before returning"
                    );

                    let nonce = 12345u64 + u64::from(rebind_round);
                    let proof = gpu_job.open_plain_proof(nonce, 0, 0).expect("open_plain_proof");
                    verify_merkle_proof(&gpu_job.job_key, &proof.a.proof, "A").unwrap();
                    verify_merkle_proof(&gpu_job.job_key, &proof.bt.proof, "B").unwrap();

                    gpu_job.free_all(&dev);
                }

                unsafe {
                    let _ = dev.free_device(persistent_buf);
                }
                assert_eq!(dev.current_bytes(), 0);
            }

            assert!(dev.merkle_launches() > 0);
            if expose_range {
                assert!(
                    dev.range_launches() > 0,
                    "optional prl_jobprep_const_leaf_cvs_range must be used when exported"
                );
            }
        }
    }

    #[test]
    fn h2_full_gen16x12_16slab_allocation_never_exceeds_28_mib_merkle_workspace() {
        use crate::params::{estimate_merkle_workspace_bytes, estimate_vram_bytes};

        // Fast no-op compute device that strictly tracks real GPU allocations across all 16
        // slabs of full mainnet Gen16x12 (`8,355,840` leaves, previously 446.25 MiB!) during
        // both initial bind and in-place rebind while persistent U_B + U_A slots remain live.
        struct AllocOnlyRangeGpu {
            inner: SimMerkleGpuDevice,
        }

        impl GpuDevice for AllocOnlyRangeGpu {
            fn identity(&self) -> &tominer_hal::GpuIdentity { self.inner.identity() }
            fn make_current(&self) -> Result<(), HalError> { self.inner.make_current() }
            fn free_and_total_vram(&self) -> Result<(u64, u64), HalError> { self.inner.free_and_total_vram() }
            fn alloc_device(&self, bytes: usize, align: usize) -> Result<DeviceBuf, HalError> { self.inner.alloc_device(bytes, align) }
            unsafe fn free_device(&self, buf: DeviceBuf) -> Result<(), HalError> { unsafe { self.inner.free_device(buf) } }
            fn alloc_pinned_mapped(&self, bytes: usize) -> Result<tominer_hal::PinnedBuf, HalError> { self.inner.alloc_pinned_mapped(bytes) }
            unsafe fn free_pinned_mapped(&self, buf: tominer_hal::PinnedBuf) -> Result<(), HalError> { unsafe { self.inner.free_pinned_mapped(buf) } }
            fn memcpy_htod(&self, dst: DeviceBuf, src: &[u8]) -> Result<(), HalError> { self.inner.memcpy_htod(dst, src) }
            fn memcpy_dtoh(&self, dst: &mut [u8], src: DeviceBuf) -> Result<(), HalError> { self.inner.memcpy_dtoh(dst, src) }
            unsafe fn memcpy_htod_async(&self, dst: DeviceBuf, src: &[u8], s: StreamHandle) -> Result<(), HalError> { unsafe { self.inner.memcpy_htod_async(dst, src, s) } }
            unsafe fn memcpy_dtoh_async(&self, dst: &mut [u8], src: DeviceBuf, s: StreamHandle) -> Result<(), HalError> { unsafe { self.inner.memcpy_dtoh_async(dst, src, s) } }
            fn memset_d32_async(&self, dst: DeviceBuf, v: u32, c: usize, s: StreamHandle) -> Result<(), HalError> { self.inner.memset_d32_async(dst, v, c, s) }
            fn load_module_bytes(&self, b: &[u8]) -> Result<ModuleHandle, HalError> { self.inner.load_module_bytes(b) }
            unsafe fn unload_module(&self, m: ModuleHandle) -> Result<(), HalError> { unsafe { self.inner.unload_module(m) } }
            fn get_function(&self, m: ModuleHandle, name: &str) -> Result<tominer_hal::FunctionHandle, HalError> { self.inner.get_function(m, name) }
            unsafe fn launch_kernel(&self, func: tominer_hal::FunctionHandle, dims: LaunchDims, smem: u32, stream: StreamHandle, args: &mut [*mut c_void]) -> Result<(), HalError> {
                if func.0 == FN_ZERO_CV {
                    return unsafe { self.inner.launch_kernel(func, dims, smem, stream, args) };
                }
                let mut st = self.inner.state.lock().unwrap();
                if func.0 == FN_MERKLE_LEVEL {
                    st.merkle_launches += 1;
                } else if func.0 == FN_CONST_LEAF_CVS_RANGE {
                    st.range_launches += 1;
                }
                Ok(())
            }
            fn create_stream(&self, p: tominer_hal::StreamPriority) -> Result<StreamHandle, HalError> { self.inner.create_stream(p) }
            unsafe fn destroy_stream(&self, s: StreamHandle) -> Result<(), HalError> { unsafe { self.inner.destroy_stream(s) } }
            fn stream_synchronize(&self, s: StreamHandle) -> Result<(), HalError> { self.inner.stream_synchronize(s) }
            fn stream_wait_event(&self, s: StreamHandle, e: tominer_hal::EventHandle) -> Result<(), HalError> { self.inner.stream_wait_event(s, e) }
            fn device_synchronize(&self) -> Result<(), HalError> { self.inner.device_synchronize() }
            fn create_event(&self, b: bool) -> Result<tominer_hal::EventHandle, HalError> { self.inner.create_event(b) }
            unsafe fn destroy_event(&self, e: tominer_hal::EventHandle) -> Result<(), HalError> { unsafe { self.inner.destroy_event(e) } }
            fn event_record(&self, e: tominer_hal::EventHandle, s: StreamHandle) -> Result<(), HalError> { self.inner.event_record(e, s) }
            fn event_query(&self, e: tominer_hal::EventHandle) -> Result<bool, HalError> { self.inner.event_query(e) }
            fn event_synchronize(&self, e: tominer_hal::EventHandle) -> Result<(), HalError> { self.inner.event_synchronize(e) }
            fn configure_l2_persistence(&self, s: StreamHandle, p: u64, b: usize, h: f32) -> Result<usize, HalError> { self.inner.configure_l2_persistence(s, p, b, h) }
            fn reset_l2_persistence(&self, s: StreamHandle) -> Result<(), HalError> { self.inner.reset_l2_persistence(s) }
            fn probe_loaded_clocks(&self, s: StreamHandle) -> Result<tominer_hal::MemoryClockSnapshot, HalError> { self.inner.probe_loaded_clocks(s) }
            fn load_lane(&self, b: &tominer_hal::VerifiedBundle, c: tominer_hal::MemoryClockSnapshot, o: Option<tominer_hal::LaneProfile>) -> Result<Box<dyn tominer_hal::CompiledLane>, HalError> { self.inner.load_lane(b, c, o) }
            fn vram_quarantine(&self) -> &dyn tominer_hal::VramQuarantine { self.inner.vram_quarantine() }
            fn create_event_sync(&self, p: tominer_hal::SyncPolicy) -> Result<Box<dyn tominer_hal::EventSync>, HalError> { self.inner.create_event_sync(p) }
        }

        let dev = AllocOnlyRangeGpu {
            inner: SimMerkleGpuDevice::new(true),
        };
        let stream = dev.create_stream(tominer_hal::StreamPriority::Low).unwrap();
        let mod_h = dev.load_module_bytes(&[]).unwrap();
        let cfg = QualifiedProfile::Gen16x12.mining_config();
        let p = cfg.params;

        let layout = Compact128BufferLayout::compute(&p, 4).unwrap();
        let persistent = dev.alloc_device(layout.total_device_bytes(), 256).unwrap();
        let header = [0x55u8; 76];

        for round in 0..2 {
            dev.inner.reset_peak_to_current();
            let base = dev.inner.current_bytes();
            let job = prepare_gpu_job_with_options(
                &dev,
                mod_h,
                stream,
                &header,
                p,
                JobPrepOptions {
                    cert_version: 3,
                    verify_merkle_parity: false,
                    rows_pattern_spec: cfg.rows_pattern_spec.clone(),
                    cols_pattern_spec: cfg.cols_pattern_spec.clone(),
                    compact128: true,
                    basis_only: false,
                    use_base_fill_63: false,
                },
            )
            .expect("full Gen16x12 streaming prep");

            let merkle_peak = dev.inner.peak_bytes() - base;
            assert_eq!(merkle_peak, estimate_merkle_workspace_bytes(&p) as usize + 32);
            assert!(merkle_peak <= 28 * 1024 * 1024 + 32, "round {round} peak={merkle_peak}");
            assert!(
                dev.inner.peak_bytes() as u64 <= estimate_vram_bytes(&p, true),
                "full Gen16x12 peak {} > estimate_vram_bytes {}",
                dev.inner.peak_bytes(),
                estimate_vram_bytes(&p, true)
            );
            assert_eq!(dev.inner.current_bytes(), base);
            job.free_all(&dev);
        }
        // 15 range slabs per round * 2 rounds = 30 range launches (slab 0 uses shared const_leaf_cvs).
        assert_eq!(dev.inner.range_launches(), 30);

        unsafe {
            let _ = dev.free_device(persistent);
        }
    }
}
