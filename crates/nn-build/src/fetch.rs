//! Downloads NVIDIA's compiler into a cache.
//!
//! The files come straight from NVIDIA. Each must match a known SHA-256.

use std::{
    env, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{self, Command, ExitStatus, Stdio},
    thread,
};

use lzma_rust2::XzReader;
use sha2::{Digest, Sha256};

/// To update, copy the paths and hashes from
/// `https://developer.download.nvidia.com/compute/cuda/redist/redistrib_<version>.json`.
const VERSION: &str = "13.5.1";
const SOURCE: &str = "https://developer.download.nvidia.com/compute/cuda/redist";

struct Archive {
    path: &'static str,
    sha256: &'static str,
}

const LINUX_X86_64: [Archive; 5] = [
    Archive {
        path: "cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-13.5.79-archive.tar.xz",
        sha256: "76d11137cd996c32fbc81e6100625767101d6134a7f0a8d53ed6cbe8cb92b98d",
    },
    Archive {
        path: "cuda_crt/linux-x86_64/cuda_crt-linux-x86_64-13.5.79-archive.tar.xz",
        sha256: "4112b29757a19e88b2a3e580575f067b16e2699d331b4323967ee1951bc7be5c",
    },
    Archive {
        path: "libnvvm/linux-x86_64/libnvvm-linux-x86_64-13.5.79-archive.tar.xz",
        sha256: "00f710d7596767458b8fb40ed184d7649ec6861e88666cd96288b5daa46ec130",
    },
    Archive {
        path: "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-13.5.76-archive.tar.xz",
        sha256: "f1d6e5fa74d91c7c18ebeeb13d0067530ad288b6b173b643167a97b8870a3826",
    },
    Archive {
        path: "cccl/linux-x86_64/cccl-linux-x86_64-13.3.5.0.6-archive.tar.xz",
        sha256: "5139f641e72df6b0c64ee9e68cabaeafa9a5e36a4b1f7d370a1dc0dac62dd72f",
    },
];

const LINUX_AARCH64: [Archive; 5] = [
    Archive {
        path: "cuda_nvcc/linux-sbsa/cuda_nvcc-linux-sbsa-13.5.79-archive.tar.xz",
        sha256: "604d9e5eaaa0b6e299a7a34ea7ab12ef96a13d93ad0328c4c1c40d8457a04028",
    },
    Archive {
        path: "cuda_crt/linux-sbsa/cuda_crt-linux-sbsa-13.5.79-archive.tar.xz",
        sha256: "8fbdf0f620f8a899afb39f4b6f246f4c27e68cdf1c6658fade3e019fe29ffb82",
    },
    Archive {
        path: "libnvvm/linux-sbsa/libnvvm-linux-sbsa-13.5.79-archive.tar.xz",
        sha256: "57c0e48c681259a15d28dbb9c7693e5ffa119f3e19db1eb590f1a9c2e2bf0fac",
    },
    Archive {
        path: "cuda_cudart/linux-sbsa/cuda_cudart-linux-sbsa-13.5.76-archive.tar.xz",
        sha256: "42f1947f492108f78810b4e8c02cab1325724f5739218f2f5406f0a036992c88",
    },
    Archive {
        path: "cccl/linux-sbsa/cccl-linux-sbsa-13.3.5.0.6-archive.tar.xz",
        sha256: "c308969d8ad6de704c3f8be9ccf5ff2c9b40dd6e23b43b6e4057d255779d5ada",
    },
];

/// The folder of the toolkit, after downloading it if needed.
pub fn toolkit() -> Result<PathBuf, String> {
    let (platform, archives) = match (env::consts::OS, env::consts::ARCH) {
        ("linux", "x86_64") => ("linux-x86_64", &LINUX_X86_64),
        ("linux", "aarch64") => ("linux-aarch64", &LINUX_AARCH64),
        (os, arch) => return Err(format!("no download for {os} on {arch}: install CUDA")),
    };
    let cache = cache_dir()?;
    let home = cache.join(format!("cuda-{VERSION}-{platform}"));
    if home.is_dir() {
        return Ok(home);
    }
    if env::var_os("NN_OFFLINE").is_some_and(|v| v != "0") {
        return Err("`NN_OFFLINE` is set, so the compiler was not downloaded".into());
    }
    // Unpack beside the final folder, then rename. An interrupted or parallel
    // build never leaves a half-finished toolkit behind.
    let partial = cache.join(format!("partial-{}", process::id()));
    let result =
        download_all(archives, &partial).and_then(|()| match fs::rename(&partial, &home) {
            Err(_) if home.is_dir() => Ok(()),
            result => result.map_err(|e| crate::describe(&home, &e)),
        });
    if partial.is_dir() {
        // Best effort: a leftover folder does no harm.
        let _ = fs::remove_dir_all(&partial);
    }
    result.map(|()| home)
}

fn cache_dir() -> Result<PathBuf, String> {
    let set = |name| {
        env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    set("NN_CACHE_DIR")
        .or_else(|| set("XDG_CACHE_HOME").map(|dir| dir.join("tensorai-nn")))
        .or_else(|| set("HOME").map(|dir| dir.join(".cache").join("tensorai-nn")))
        .ok_or_else(|| "set `NN_CACHE_DIR` to a folder for downloads".into())
}

fn download_all(archives: &[Archive], dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| crate::describe(dir, &e))?;
    thread::scope(|scope| {
        let threads: Vec<_> = archives
            .iter()
            .map(|archive| scope.spawn(|| unpack(&download(archive)?, dir)))
            .collect();
        threads
            .into_iter()
            .try_for_each(|thread| thread.join().map_err(|_| "a download thread failed")?)
    })
}

fn download(archive: &Archive) -> Result<Vec<u8>, String> {
    let url = format!("{SOURCE}/{}", archive.path);
    let mut bytes = Vec::new();
    ureq::get(&url)
        .call()
        .map_err(|e| format!("{url}: {e}"))?
        .into_body()
        .into_reader()
        .read_to_end(&mut bytes)
        .map_err(|e| format!("{url}: {e}"))?;
    check(&bytes, archive.sha256).map_err(|e| format!("{url}: {e}"))?;
    Ok(bytes)
}

fn check(bytes: &[u8], expected: &str) -> Result<(), String> {
    let actual: String = Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    if actual == expected {
        return Ok(());
    }
    Err(format!("expected SHA-256 {expected}, got {actual}"))
}

/// Unpacks a `.tar.xz`, dropping the folder that wraps everything.
///
/// Cargo builds this code without optimization, which makes unpacking slow.
/// The system's `tar` is many times faster, so try that first.
fn unpack(bytes: &[u8], dir: &Path) -> Result<(), String> {
    if unpack_with_tar(bytes, dir).is_some_and(|status| status.success()) {
        return Ok(());
    }
    unpack_here(bytes, dir)
}

fn unpack_with_tar(bytes: &[u8], dir: &Path) -> Option<ExitStatus> {
    let mut tar = Command::new("tar")
        .args(["-xJf", "-", "--strip-components=1", "--no-same-owner", "-C"])
        .arg(dir)
        .stdin(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    // If `tar` stops early, its status says so.
    let _ = tar.stdin.take()?.write_all(bytes);
    tar.wait().ok()
}

fn unpack_here(bytes: &[u8], dir: &Path) -> Result<(), String> {
    let fail = |e: std::io::Error| crate::describe(dir, &e);
    let mut archive = tar::Archive::new(XzReader::new(bytes, true));
    for entry in archive.entries().map_err(fail)? {
        let mut entry = entry.map_err(fail)?;
        let path = entry.path().map_err(fail)?.into_owned();
        let inner: PathBuf = path.components().skip(1).collect();
        if inner.as_os_str().is_empty() {
            continue;
        }
        let safe = inner
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)));
        if !safe {
            return Err(format!("unsafe path in archive: {}", path.display()));
        }
        let to = dir.join(inner);
        if let Some(parent) = to.parent() {
            fs::create_dir_all(parent).map_err(fail)?;
        }
        entry.unpack(&to).map_err(fail)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::check;

    #[test]
    fn refuses_a_wrong_hash() {
        let empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        assert!(check(b"", empty).is_ok());
        assert!(check(b"x", empty).is_err());
    }
}
