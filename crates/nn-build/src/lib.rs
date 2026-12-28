//! Finds, downloads and runs GPU compilers from a build script.
//!
//! ```no_run
//! // build.rs
//! nn_build::cuda().kernels("kernels").build();
//! ```
//!
//! Each `.cu` file in the folder becomes one file that holds GPU code for
//! every target. Include the results in your crate:
//!
//! ```ignore
//! include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
//! ```
//!
//! This gives you `KERNELS`, a list of names and contents, and `TARGETS`, the
//! list of targets.
//!
//! # Finding the compiler
//!
//! 1. An installed CUDA toolkit: `CUDA_PATH`, `CUDA_HOME`, `PATH`, or
//!    `/usr/local/cuda`.
//! 2. An earlier download in the cache.
//! 3. With the `fetch` feature, a download from NVIDIA. By using it, you
//!    accept the [CUDA license](https://docs.nvidia.com/cuda/eula/index.html).
//!
//! # Settings
//!
//! | Variable | Meaning |
//! |---|---|
//! | `NN_TARGETS` | `native` (default), `all`, or a list such as `sm_89,sm_90` |
//! | `NN_OFFLINE` | `1` blocks downloads |
//! | `NN_CACHE_DIR` | Where downloads are kept |
//!
//! `native` builds for the GPUs in this machine, or for all if there are none.
//!
//! # Kernels for newer cards only
//!
//! A kernel that needs a recent GPU can say so in a comment, such as
//! `// nn-build: min-target sm_80`. It is then left out for older ones.

#[cfg(feature = "fetch")]
mod fetch;
mod targets;
mod toolkit;

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
};

use targets::Target;

/// Compiles CUDA kernels. Create one with [`cuda`].
#[derive(Debug, Default)]
pub struct Build {
    includes: Vec<PathBuf>,
    kernels: Vec<PathBuf>,
}

/// Starts a CUDA build.
pub fn cuda() -> Build {
    Build::default()
}

impl Build {
    /// Adds a folder to search for included files.
    #[must_use]
    pub fn include(mut self, dir: impl Into<PathBuf>) -> Self {
        self.includes.push(dir.into());
        self
    }

    /// Adds a folder of `.cu` files.
    #[must_use]
    pub fn kernels(mut self, dir: impl Into<PathBuf>) -> Self {
        self.kernels.push(dir.into());
        self
    }

    /// Compiles everything. On failure, the build stops with a message.
    pub fn build(self) {
        for name in [
            "CUDA_PATH",
            "CUDA_HOME",
            "NN_TARGETS",
            "NN_OFFLINE",
            "NN_CACHE_DIR",
        ] {
            println!("cargo::rerun-if-env-changed={name}");
        }
        for dir in self.includes.iter().chain(&self.kernels) {
            println!("cargo::rerun-if-changed={}", dir.display());
        }
        if let Err(message) = self.run() {
            for line in message.lines() {
                println!("cargo::error={line}");
            }
        }
    }

    fn run(&self) -> Result<(), String> {
        let out = PathBuf::from(env::var_os("OUT_DIR").ok_or("run this from a build script")?);
        // docs.rs has no network and no compiler. The docs do not need one.
        if env::var_os("DOCS_RS").is_some() {
            return write_table(&out, &[], &[]);
        }
        let targets = targets::wanted()?;
        let nvcc = toolkit::find()?;
        let mut jobs = Vec::new();
        for source in self.sources()? {
            let text = fs::read_to_string(&source).map_err(|e| describe(&source, &e))?;
            let targets = targets::for_kernel(&text, &targets)?;
            if !targets.is_empty() {
                jobs.push((source, targets));
            }
        }
        let names = self.compile(&nvcc, &out, &jobs)?;
        write_table(&out, &names, &targets)
    }

    fn sources(&self) -> Result<Vec<PathBuf>, String> {
        let mut sources = Vec::new();
        for dir in &self.kernels {
            for entry in fs::read_dir(dir).map_err(|e| describe(dir, &e))? {
                let path = entry.map_err(|e| describe(dir, &e))?.path();
                if path.extension().is_some_and(|e| e == "cu") {
                    sources.push(path);
                }
            }
        }
        sources.sort();
        Ok(sources)
    }

    /// Compiles several files at once and returns their names.
    fn compile(
        &self,
        nvcc: &Path,
        out: &Path,
        jobs: &[(PathBuf, Vec<Target>)],
    ) -> Result<Vec<String>, String> {
        let next = AtomicUsize::new(0);
        let errors = Mutex::new(Vec::new());
        let threads = env::var("NUM_JOBS").ok().and_then(|n| n.parse().ok());
        thread::scope(|scope| {
            for _ in 0..threads.unwrap_or(4).clamp(1, jobs.len().max(1)) {
                scope.spawn(|| {
                    while let Some((source, targets)) =
                        jobs.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        if let Err(error) = self.compile_one(nvcc, out, source, targets) {
                            errors.lock().unwrap_or_else(|e| e.into_inner()).push(error);
                        }
                    }
                });
            }
        });
        let errors = errors.into_inner().unwrap_or_else(|e| e.into_inner());
        if !errors.is_empty() {
            return Err(errors.join("\n"));
        }
        jobs.iter().map(|(source, _)| stem(source)).collect()
    }

    fn compile_one(
        &self,
        nvcc: &Path,
        out: &Path,
        source: &Path,
        targets: &[Target],
    ) -> Result<(), String> {
        let mut command = Command::new(nvcc);
        command.args(["-fatbin", "-O3", "-std=c++17"]);
        for dir in &self.includes {
            command.arg("-I").arg(dir);
        }
        for target in targets {
            command.arg("-gencode").arg(target.gencode());
        }
        command
            .arg(source)
            .arg("-o")
            .arg(out.join(stem(source)? + ".fatbin"));
        let output = command.output().map_err(|e| describe(nvcc, &e))?;
        if output.status.success() {
            return Ok(());
        }
        let log = [output.stdout, output.stderr].concat();
        Err(format!(
            "nvcc could not compile {}\n{}",
            source.display(),
            String::from_utf8_lossy(&log)
        ))
    }
}

fn stem(path: &Path) -> Result<String, String> {
    let stem = path.file_stem().and_then(|s| s.to_str());
    Ok(stem
        .ok_or_else(|| format!("{} is not a valid name", path.display()))?
        .into())
}

fn write_table(out: &Path, names: &[String], targets: &[Target]) -> Result<(), String> {
    let mut code = String::from("static KERNELS: &[(&str, &[u8])] = &[\n");
    for name in names {
        code += &format!(
            "    ({name:?}, include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{name}.fatbin\"))),\n"
        );
    }
    let targets: Vec<String> = targets.iter().map(ToString::to_string).collect();
    code += &format!("];\nstatic TARGETS: &str = {:?};\n", targets.join(", "));
    let path = out.join("kernels.rs");
    fs::write(&path, code).map_err(|e| describe(&path, &e))
}

fn describe(path: &Path, error: &std::io::Error) -> String {
    format!("{}: {error}", path.display())
}
