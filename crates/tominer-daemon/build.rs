use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const PRLKB_HEADER_MAGIC: &[u8; 16] = b"PRLKB-BUNDLE-V1\0";
const PRLKB_FOOTER_MAGIC: &[u8; 8] = b"PRLKBIX1";
const PRLKB_HEADER_SIZE: usize = 64;
const PRLKB_FOOTER_SIZE: usize = 48;
const PRLKB_PAYLOAD_ALIGN: u64 = 64;
const PRLKB_FORMAT_VERSION: u32 = 1;
const PRLKB_KERNEL_ABI_V1: u32 = 1;
const PRLKB_MAX_ENTRIES: u32 = 256;
const PRLKB_MAX_MANIFEST_LEN: u32 = 65_536;
const HOST_OS_ABI_MAX: u32 = 2;

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("u32 slice"))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("u64 slice"))
}

enum BundleSelection {
    Disabled,
    Explicit(PathBuf),
    Auto(PathBuf),
}

fn resolve_bundle_selection(env_var: &str, default_dir: &Path, filename: &str) -> BundleSelection {
    if let Ok(raw) = env::var(env_var) {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed == "0"
        {
            return BundleSelection::Disabled;
        }
        return BundleSelection::Explicit(PathBuf::from(trimmed));
    }
    BundleSelection::Auto(default_dir.join(filename))
}

fn validate_prlkb_header(path: &Path, bytes: &[u8]) {
    let min_len = PRLKB_HEADER_SIZE + PRLKB_FOOTER_SIZE;
    if bytes.len() < min_len || &bytes[..PRLKB_HEADER_MAGIC.len()] != PRLKB_HEADER_MAGIC {
        panic!(
            "self-contained build error: '{}' is not a valid PRLKB-BUNDLE-V1 file (bad magic or truncated)",
            path.display()
        );
    }

    let format_version = read_u32_le(bytes, 0x10);
    let kernel_abi_version = read_u32_le(bytes, 0x14);
    let host_os_abi = read_u32_le(bytes, 0x18);
    let entry_count = read_u32_le(bytes, 0x1c);
    let payload_region_len = read_u64_le(bytes, 0x20);
    let manifest_offset = read_u64_le(bytes, 0x28);
    let manifest_len = read_u32_le(bytes, 0x30);
    let reserved = read_u64_le(bytes, 0x38);

    if format_version != PRLKB_FORMAT_VERSION {
        panic!(
            "self-contained build error: '{}' has unsupported format_version {} (expected {})",
            path.display(),
            format_version,
            PRLKB_FORMAT_VERSION
        );
    }
    if kernel_abi_version != PRLKB_KERNEL_ABI_V1 {
        panic!(
            "self-contained build error: '{}' has unsupported kernel_abi_version {} (expected {})",
            path.display(),
            kernel_abi_version,
            PRLKB_KERNEL_ABI_V1
        );
    }
    if host_os_abi > HOST_OS_ABI_MAX {
        panic!(
            "self-contained build error: '{}' has invalid host_os_abi {}",
            path.display(),
            host_os_abi
        );
    }
    if reserved != 0 {
        panic!(
            "self-contained build error: '{}' has non-zero reserved header field 0x{reserved:016x}",
            path.display()
        );
    }
    if entry_count == 0 || entry_count > PRLKB_MAX_ENTRIES {
        panic!(
            "self-contained build error: '{}' has entry_count {} out of range 1..={}",
            path.display(),
            entry_count,
            PRLKB_MAX_ENTRIES
        );
    }
    if payload_region_len % PRLKB_PAYLOAD_ALIGN != 0 {
        panic!(
            "self-contained build error: '{}' payload_region_len {} is not 64-byte aligned",
            path.display(),
            payload_region_len
        );
    }
    let expected_manifest_offset = (PRLKB_HEADER_SIZE as u64)
        .checked_add(payload_region_len)
        .unwrap_or_else(|| {
            panic!(
                "self-contained build error: '{}' manifest_offset overflow",
                path.display()
            )
        });
    if manifest_offset != expected_manifest_offset {
        panic!(
            "self-contained build error: '{}' manifest_offset {} != {}",
            path.display(),
            manifest_offset,
            expected_manifest_offset
        );
    }
    if manifest_len == 0 || manifest_len > PRLKB_MAX_MANIFEST_LEN {
        panic!(
            "self-contained build error: '{}' manifest_len {} out of range 1..={}",
            path.display(),
            manifest_len,
            PRLKB_MAX_MANIFEST_LEN
        );
    }
    let expected_total_len = manifest_offset
        .checked_add(manifest_len as u64)
        .and_then(|v| v.checked_add(PRLKB_FOOTER_SIZE as u64))
        .unwrap_or_else(|| {
            panic!(
                "self-contained build error: '{}' total length overflow",
                path.display()
            )
        });
    if bytes.len() as u64 != expected_total_len {
        panic!(
            "self-contained build error: '{}' exact file length mismatch (got {}, expected {})",
            path.display(),
            bytes.len(),
            expected_total_len
        );
    }

    let footer = &bytes[bytes.len() - PRLKB_FOOTER_SIZE..];
    let manifest_offset_echo = read_u64_le(footer, 32);
    if manifest_offset_echo != manifest_offset || &footer[40..48] != PRLKB_FOOTER_MAGIC {
        panic!(
            "self-contained build error: '{}' has invalid PRLKBIX1 footer or manifest_offset echo",
            path.display()
        );
    }
}

struct VendorBundleSpec<'a> {
    vendor_label: &'a str,
    env_var: &'a str,
    cfg_flag: &'a str,
    out_filename: &'a str,
    default_dir: &'a Path,
    default_filename: &'a str,
    out_dir: &'a Path,
    zstd_level: i32,
}

fn embed_vendor_bundle(spec: &VendorBundleSpec<'_>) -> (bool, bool) {
    let selection =
        resolve_bundle_selection(spec.env_var, spec.default_dir, spec.default_filename);
    let (path, is_explicit) = match selection {
        BundleSelection::Disabled => return (false, true),
        BundleSelection::Explicit(p) => (p, true),
        BundleSelection::Auto(p) => (p, false),
    };

    println!("cargo:rerun-if-changed={}", path.display());

    if !path.is_file() {
        if is_explicit {
            panic!(
                "self-contained build error: {}='{}' does not exist",
                spec.env_var,
                path.display()
            );
        }
        println!(
            "cargo:warning=self-contained: {} bundle '{}' not found; skipping {} embedding (set {}=none to silence)",
            spec.vendor_label,
            path.display(),
            spec.vendor_label,
            spec.env_var,
        );
        return (false, false);
    }

    let raw = fs::read(&path).unwrap_or_else(|e| {
        panic!(
            "self-contained build error: failed to read '{}': {e}",
            path.display()
        )
    });
    validate_prlkb_header(&path, &raw);

    let compressed = zstd::bulk::compress(&raw, spec.zstd_level).unwrap_or_else(|e| {
        panic!(
            "self-contained build error: failed to zstd-compress '{}': {e}",
            path.display()
        )
    });

    let dst = spec.out_dir.join(spec.out_filename);
    fs::write(&dst, &compressed).unwrap_or_else(|e| {
        panic!(
            "self-contained build error: failed to write '{}': {e}",
            dst.display()
        )
    });

    println!("cargo:rustc-cfg={}", spec.cfg_flag);
    (true, false)
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_embedded_cuda_prlkb)");
    println!("cargo:rustc-check-cfg=cfg(has_embedded_hip_prlkb)");
    println!("cargo:rerun-if-env-changed=TOMINER_EMBED_CUDA_PRLKB");
    println!("cargo:rerun-if-env-changed=TOMINER_EMBED_HIP_PRLKB");
    println!("cargo:rerun-if-env-changed=TOMINER_EMBED_PRLKB_DIR");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_DIR");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_SELF_CONTAINED");

    if env::var_os("CARGO_FEATURE_SELF_CONTAINED").is_none() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or(manifest_dir);

    let default_dir = if let Ok(custom) = env::var("TOMINER_EMBED_PRLKB_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_absolute() {
                p
            } else {
                workspace_root.join(p)
            }
        } else {
            workspace_root.join("target/prlkb")
        }
    } else if let Some(target_dir) = env::var_os("CARGO_TARGET_DIR") {
        let p = PathBuf::from(target_dir);
        let base = if p.is_absolute() {
            p
        } else {
            workspace_root.join(p)
        };
        base.join("prlkb")
    } else {
        workspace_root.join("target/prlkb")
    };

    if default_dir.is_dir() {
        println!("cargo:rerun-if-changed={}", default_dir.display());
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let is_release = env::var("PROFILE").as_deref() == Ok("release");
    let zstd_level = if is_release { 19 } else { 3 };

    let (cuda_embedded, cuda_disabled) = embed_vendor_bundle(&VendorBundleSpec {
        vendor_label: "NVIDIA CUDA",
        env_var: "TOMINER_EMBED_CUDA_PRLKB",
        cfg_flag: "has_embedded_cuda_prlkb",
        out_filename: "embedded_cuda.prlkb.zst",
        default_dir: &default_dir,
        default_filename: "tominer-cuda.prlkb",
        out_dir: &out_dir,
        zstd_level,
    });

    let (hip_embedded, hip_disabled) = embed_vendor_bundle(&VendorBundleSpec {
        vendor_label: "AMD HIP",
        env_var: "TOMINER_EMBED_HIP_PRLKB",
        cfg_flag: "has_embedded_hip_prlkb",
        out_filename: "embedded_hip.prlkb.zst",
        default_dir: &default_dir,
        default_filename: "tominer-hip.prlkb",
        out_dir: &out_dir,
        zstd_level,
    });

    if !cuda_embedded && !hip_embedded && !(cuda_disabled && hip_disabled) {
        if is_release {
            panic!(
                "self-contained release build found no .prlkb bundles in '{}'. \
                 Build kernels first (`cargo run -p xtask -- build-kernels --vendor all --all-amd`) \
                 or set TOMINER_EMBED_PRLKB_DIR / TOMINER_EMBED_{{CUDA,HIP}}_PRLKB.",
                default_dir.display()
            );
        } else {
            println!(
                "cargo:warning=self-contained debug/test build has no embedded .prlkb bundles in '{}'",
                default_dir.display()
            );
        }
    }
}
