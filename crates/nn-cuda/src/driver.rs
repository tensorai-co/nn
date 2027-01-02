//! The parts of NVIDIA's driver library that we call.
//!
//! The library is opened while the program runs. A program with CUDA support
//! therefore also starts on a machine without an NVIDIA GPU.

use std::{
    ffi::{CStr, c_char, c_int, c_uchar, c_uint, c_void},
    ptr,
    sync::OnceLock,
};

use libloading::Library;
use nn_core::{Error, Result};

/// An address in GPU memory.
pub type Address = u64;
/// A context, module, function or stream.
pub type Handle = *mut c_void;

const OUT_OF_MEMORY: c_int = 2;
/// The driver found no code for this GPU.
pub const NO_BINARY: c_int = 209;
/// The work before an event is not done yet.
pub const NOT_READY: c_int = 600;

macro_rules! api {
    ($($name:ident = $symbol:literal ($($arg:ty),*);)*) => {
        /// Functions of the driver library.
        pub struct Api {
            $(pub $name: unsafe extern "C" fn($($arg),*) -> c_int,)*
            // Keeps the functions above valid.
            _library: Library,
        }

        impl Api {
            fn load(library: Library) -> Result<Self, libloading::Error> {
                Ok(Self {
                    // SAFETY: the types match NVIDIA's `cuda.h`.
                    $($name: *unsafe { library.get($symbol) }?,)*
                    _library: library,
                })
            }
        }
    };
}

api! {
    init = b"cuInit" (c_uint);
    error_name = b"cuGetErrorName" (c_int, *mut *const c_char);
    device_count = b"cuDeviceGetCount" (*mut c_int);
    device_get = b"cuDeviceGet" (*mut c_int, c_int);
    device_name = b"cuDeviceGetName" (*mut c_char, c_int, c_int);
    device_attribute = b"cuDeviceGetAttribute" (*mut c_int, c_int, c_int);
    context_retain = b"cuDevicePrimaryCtxRetain" (*mut Handle, c_int);
    context_set = b"cuCtxSetCurrent" (Handle);
    stream_create = b"cuStreamCreate" (*mut Handle, c_uint);
    stream_wait = b"cuStreamSynchronize" (Handle);
    event_create = b"cuEventCreate" (*mut Handle, c_uint);
    event_record = b"cuEventRecord" (Handle, Handle);
    stream_wait_event = b"cuStreamWaitEvent" (Handle, Handle, c_uint);
    event_query = b"cuEventQuery" (Handle);
    event_wait = b"cuEventSynchronize" (Handle);
    memory_info = b"cuMemGetInfo_v2" (*mut usize, *mut usize);
    host_allocate = b"cuMemAllocHost_v2" (*mut *mut c_void, usize);
    memory_allocate = b"cuMemAlloc_v2" (*mut Address, usize);
    memory_free = b"cuMemFree_v2" (Address);
    copy_in = b"cuMemcpyHtoDAsync_v2" (Address, *const c_void, usize, Handle);
    copy_out = b"cuMemcpyDtoHAsync_v2" (*mut c_void, Address, usize, Handle);
    memory_set = b"cuMemsetD8Async" (Address, c_uchar, usize, Handle);
    copy_inside = b"cuMemcpyDtoDAsync_v2" (Address, Address, usize, Handle);
    copy_peer = b"cuMemcpyPeerAsync" (Address, Handle, Address, Handle, usize, Handle);
    peer_check = b"cuDeviceCanAccessPeer" (*mut c_int, c_int, c_int);
    peer_enable = b"cuCtxEnablePeerAccess" (Handle, c_uint);
    module_load = b"cuModuleLoadData" (*mut Handle, *const c_void);
    module_function = b"cuModuleGetFunction" (*mut Handle, Handle, *const c_char);
    function_set = b"cuFuncSetAttribute" (Handle, c_int, c_int);
    launch = b"cuLaunchKernel" (
        Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle,
        *mut *mut c_void, *mut *mut c_void
    );
}

impl Api {
    /// The driver, opened on first use.
    pub fn get() -> Result<&'static Self> {
        static API: OnceLock<Result<Api>> = OnceLock::new();
        API.get_or_init(Self::open).as_ref().map_err(Clone::clone)
    }

    fn open() -> Result<Self> {
        let name = if cfg!(windows) {
            "nvcuda.dll"
        } else {
            "libcuda.so.1"
        };
        let missing = |e| Error::NoDevice(format!("no NVIDIA driver found: {e}"));
        // SAFETY: this is NVIDIA's driver library, which is safe to load.
        let library = unsafe { Library::new(name) }.map_err(missing)?;
        let api = Self::load(library).map_err(missing)?;
        // SAFETY: the flags must be 0.
        api.check("cuInit", unsafe { (api.init)(0) })?;
        Ok(api)
    }

    /// Turns a result code into an error.
    pub fn check(&self, call: &str, code: c_int) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        let mut name: *const c_char = ptr::null();
        // SAFETY: the driver sets `name` to a string that is never freed.
        let name = unsafe {
            (self.error_name)(code, &mut name);
            if name.is_null() {
                "unknown error".into()
            } else {
                CStr::from_ptr(name).to_string_lossy()
            }
        };
        Err(Error::Driver(format!("{call} failed: {name} ({code})")))
    }

    /// Like [`check`](Self::check), but reports missing memory separately.
    pub fn check_memory(&self, bytes: usize, code: c_int) -> Result<()> {
        if code == OUT_OF_MEMORY {
            return Err(Error::OutOfMemory { bytes });
        }
        self.check("cuMemAlloc", code)
    }
}
