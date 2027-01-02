use std::{
    fmt,
    str::FromStr,
    sync::{Arc, LazyLock},
};

use nn_core::{Backend, DeviceKind, Error, KernelInfo, KernelPolicy, Result};

static CPU: LazyLock<Arc<nn_cpu::Cpu>> = LazyLock::new(Default::default);

/// A place where tensors live and operations run.
///
/// Clones refer to the same device.
#[derive(Clone)]
pub struct Device {
    backend: Arc<dyn Backend>,
    policy: KernelPolicy,
}

impl Device {
    fn new(backend: Arc<dyn Backend>) -> Self {
        Self {
            backend,
            policy: KernelPolicy::default(),
        }
    }

    /// The processor. Always available.
    pub fn cpu() -> Self {
        Self::new(CPU.clone())
    }

    /// How many NVIDIA GPUs there are. This does not open them.
    ///
    /// Without a driver or the `cuda` feature, there are none.
    #[doc(alias = "device_count")]
    pub fn cuda_count() -> usize {
        #[cfg(feature = "cuda")]
        return nn_cuda::count();
        #[cfg(not(feature = "cuda"))]
        0
    }

    /// An NVIDIA GPU, numbered from 0.
    ///
    /// Without the `cuda` feature, this returns an error.
    pub fn cuda(index: usize) -> Result<Self> {
        #[cfg(feature = "cuda")]
        return Ok(Self::new(nn_cuda::Cuda::open(index)?));
        #[cfg(not(feature = "cuda"))]
        Err(Error::NoDevice(format!(
            "cuda:{index} needs the `cuda` feature of `tensorai-nn`"
        )))
    }

    /// The first GPU that works, or the CPU.
    pub fn best() -> Self {
        Self::cuda(0).unwrap_or_else(|_| Self::cpu())
    }

    /// The same device, limited to certain kernels.
    ///
    /// An operation uses the setting of its first tensor.
    #[must_use]
    pub fn with_kernels(&self, policy: KernelPolicy) -> Self {
        Self {
            backend: self.backend.clone(),
            policy,
        }
    }

    /// The kind of device.
    pub fn kind(&self) -> DeviceKind {
        self.backend.kind()
    }

    /// The device number, from 0.
    pub fn index(&self) -> usize {
        self.backend.index()
    }

    /// The name of the hardware, such as `NVIDIA L40S`.
    pub fn name(&self) -> &str {
        self.backend.name()
    }

    /// The build target of the hardware, such as `sm_89`.
    pub fn arch(&self) -> &str {
        self.backend.arch()
    }

    /// The memory of this device, or `None` if it uses main memory.
    ///
    /// `nn` keeps memory that it does not need anymore, to use it again. That
    /// memory is not free until [`release_memory`](Self::release_memory).
    pub fn memory(&self) -> Result<Option<Memory>> {
        let memory = self.backend.memory()?;
        Ok(memory.map(|(free, total)| Memory { free, total }))
    }

    /// Gives memory back that was only kept to use it again, for example after a large model
    /// was dropped. Without this, it is given back when an allocation would fail.
    pub fn release_memory(&self) -> Result<()> {
        self.backend.release_memory()
    }

    /// Waits until all queued work is done.
    pub fn synchronize(&self) -> Result<()> {
        self.backend.synchronize()
    }

    pub(crate) fn backend(&self) -> &dyn Backend {
        &*self.backend
    }

    pub(crate) fn policy(&self) -> KernelPolicy {
        self.policy
    }
}

/// The memory of a device, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Memory {
    /// What no program uses
    pub free: usize,
    /// All of it
    pub total: usize,
}

/// The kernels a device can choose from, for operations with more than one.
///
/// They are listed in the order they are tried.
pub fn kernels(device: &Device) -> Vec<KernelInfo> {
    device.backend.kernels()
}

/// Two devices are equal if they are the same hardware.
impl PartialEq for Device {
    fn eq(&self, other: &Self) -> bool {
        self.kind() == other.kind() && self.index() == other.index()
    }
}

impl Eq for Device {}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind() {
            DeviceKind::Cuda => write!(f, "cuda:{}", self.index()),
            _ if self.index() > 0 => write!(f, "cpu:{}", self.index()),
            _ => f.write_str("cpu"),
        }
    }
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Device({self}, {})", self.name())
    }
}

/// Reads `cpu`, `cuda` or `cuda:1`.
///
/// `cpu:1` is the same processor as `cpu`, but counts as another device. So a test finds every
/// value that a program forgot to move, without two GPUs.
impl FromStr for Device {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        let unknown = || {
            Error::NoDevice(format!(
                "unknown device `{text}`, expected `cpu` or `cuda:0`"
            ))
        };
        match text.split_once(':') {
            None if text == "cpu" => Ok(Self::cpu()),
            None if text == "cuda" => Self::cuda(0),
            Some(("cuda", index)) => Self::cuda(index.parse().map_err(|_| unknown())?),
            Some(("cpu", index)) => match index.parse() {
                Ok(0) | Err(_) => Err(unknown()),
                Ok(index) => Ok(Self::new(Arc::new(nn_cpu::Cpu::numbered(index)))),
            },
            _ => Err(unknown()),
        }
    }
}
