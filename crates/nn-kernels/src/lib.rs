//! Portable GPU kernels for `nn`, as C++ source.
//!
//! CUDA and HIP C++ are nearly the same, so one file serves both.

/// The folder that holds the source files.
pub const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/kernels");
