//! Finds a CUDA compiler.

use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

/// The oldest version that is known to work.
const OLDEST: (u32, u32) = (13, 0);

const NVCC: &str = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };

/// The path of `nvcc`, after downloading it if that is allowed.
pub fn find() -> Result<PathBuf, String> {
    let mut problems = Vec::new();
    for nvcc in installed() {
        match version(&nvcc) {
            Some(found) if found >= OLDEST => return host_compiler().map(|()| nvcc),
            Some((major, minor)) => problems.push(format!(
                "{} is version {major}.{minor}, which is too old",
                nvcc.display()
            )),
            None => problems.push(format!("{} did not run", nvcc.display())),
        }
    }
    host_compiler()?;
    download().map_err(|reason| {
        problems.push(reason);
        format!(
            "no usable CUDA compiler found (version {}.{} or later)\n{}",
            OLDEST.0,
            OLDEST.1,
            problems.join("\n")
        )
    })
}

#[cfg(feature = "fetch")]
fn download() -> Result<PathBuf, String> {
    Ok(crate::fetch::toolkit()?.join("bin").join(NVCC))
}

#[cfg(not(feature = "fetch"))]
fn download() -> Result<PathBuf, String> {
    Err(
        "install the CUDA toolkit, or turn on the `fetch` feature to download the \
         compiler (88 MB, NVIDIA's license applies: \
         https://docs.nvidia.com/cuda/eula/index.html)"
            .into(),
    )
}

/// Every `nvcc` in the usual places.
fn installed() -> Vec<PathBuf> {
    let homes = ["CUDA_PATH", "CUDA_HOME"]
        .into_iter()
        .filter_map(env::var_os)
        .map(|home| PathBuf::from(home).join("bin"));
    let path = env::var_os("PATH").unwrap_or_default();
    let mut found: Vec<PathBuf> = homes
        .chain(env::split_paths(&path))
        .chain([PathBuf::from("/usr/local/cuda/bin")])
        .map(|dir| dir.join(NVCC))
        .filter(|nvcc| nvcc.is_file())
        .collect();
    found.dedup();
    found
}

fn version(nvcc: &Path) -> Option<(u32, u32)> {
    let output = Command::new(nvcc).arg("--version").output().ok()?;
    parse_version(&String::from_utf8_lossy(&output.stdout))
}

/// Reads `... release 13.5, V13.5.79`.
fn parse_version(text: &str) -> Option<(u32, u32)> {
    let (_, rest) = text.split_once("release ")?;
    let (major, rest) = rest.split_once('.')?;
    let minor = rest.split(|c: char| !c.is_ascii_digit()).next()?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// `nvcc` runs the system's C++ compiler, so check for it first.
fn host_compiler() -> Result<(), String> {
    let (name, help) = if cfg!(windows) {
        ("cl.exe", "install Visual Studio with C++ support")
    } else {
        ("g++", "install it, for example with `apt install g++`")
    };
    let path = env::var_os("PATH").unwrap_or_default();
    if env::split_paths(&path).any(|dir| dir.join(name).is_file()) {
        return Ok(());
    }
    Err(format!("nvcc needs the C++ compiler `{name}`: {help}"))
}

#[cfg(test)]
mod tests {
    use super::parse_version;

    #[test]
    fn reads_versions() {
        let text = "Cuda compilation tools, release 13.5, V13.5.79\nBuild cuda_13.5";
        assert_eq!(parse_version(text), Some((13, 5)));
        assert_eq!(parse_version("release 9"), None);
        assert_eq!(parse_version(""), None);
    }
}
