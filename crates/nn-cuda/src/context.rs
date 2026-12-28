//! One GPU: its context, its queue of work, its memory and its kernels.

use std::{
    collections::{BTreeMap, HashMap},
    ffi::{CString, c_int, c_void},
    fmt,
    mem::MaybeUninit,
    ptr,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use nn_core::{Error, Result};

use crate::{
    KERNELS, TARGETS,
    driver::{Address, Api, Handle, NO_BINARY},
};

const CAPABILITY_MAJOR: c_int = 75;
const CAPABILITY_MINOR: c_int = 76;
const PROCESSORS: c_int = 16;
const MAX_SHARED_BYTES: c_int = 8;

/// A GPU that has been opened.
pub struct Context {
    pub api: &'static Api,
    pub index: usize,
    pub name: String,
    /// Such as `(8, 9)`
    pub capability: (c_int, c_int),
    /// How many streaming multiprocessors the GPU has
    pub processors: usize,
    handle: Handle,
    stream: Handle,
    /// Free blocks by size, ready to be used again
    pool: Mutex<BTreeMap<usize, Vec<Address>>>,
    modules: Mutex<HashMap<&'static str, Result<Handle>>>,
    functions: Mutex<HashMap<String, Handle>>,
}

// SAFETY: the driver allows its handles to be used from any thread, and the
// maps are behind locks.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Context {
    pub fn open(index: usize) -> Result<Self> {
        let api = Api::get()?;
        let (mut count, mut device) = (0, 0);
        let (mut handle, mut stream) = (ptr::null_mut(), ptr::null_mut());
        let (mut major, mut minor, mut processors) = (0, 0, 0);
        let mut name = [0u8; 256];
        // SAFETY: every pointer is valid for the call, and `name` has room for
        // the length that is passed.
        unsafe {
            api.check("cuDeviceGetCount", (api.device_count)(&mut count))?;
            let number = c_int::try_from(index).unwrap_or(c_int::MAX);
            if number >= count {
                return Err(Error::NoDevice(format!(
                    "there is no cuda:{index}; NVIDIA GPUs found: {count}"
                )));
            }
            api.check("cuDeviceGet", (api.device_get)(&mut device, number))?;
            let code = (api.device_name)(name.as_mut_ptr().cast(), 255, device);
            api.check("cuDeviceGetName", code)?;
            for (value, attribute) in [
                (&mut major, CAPABILITY_MAJOR),
                (&mut minor, CAPABILITY_MINOR),
                (&mut processors, PROCESSORS),
            ] {
                let code = (api.device_attribute)(value, attribute, device);
                api.check("cuDeviceGetAttribute", code)?;
            }
            let code = (api.context_retain)(&mut handle, device);
            api.check("cuDevicePrimaryCtxRetain", code)?;
            api.check("cuCtxSetCurrent", (api.context_set)(handle))?;
            api.check("cuStreamCreate", (api.stream_create)(&mut stream, 0))?;
        }
        let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
        Ok(Self {
            api,
            index,
            name: String::from_utf8_lossy(&name[..end]).into_owned(),
            capability: (major, minor),
            processors: usize::try_from(processors).unwrap_or(1),
            handle,
            stream,
            pool: Mutex::default(),
            modules: Mutex::default(),
            functions: Mutex::default(),
        })
    }

    pub fn stream(&self) -> Handle {
        self.stream
    }

    /// Makes this GPU current for the calling thread. The driver needs this
    /// before most calls.
    pub fn enter(&self) -> Result<()> {
        // SAFETY: the context lives until the program ends.
        let code = unsafe { (self.api.context_set)(self.handle) };
        self.api.check("cuCtxSetCurrent", code)
    }

    /// Waits for all queued work.
    pub fn wait(&self) -> Result<()> {
        self.enter()?;
        // SAFETY: the stream lives until the program ends.
        let code = unsafe { (self.api.stream_wait)(self.stream) };
        self.api.check("cuStreamSynchronize", code)
    }

    /// New memory, taken from the pool if a block fits.
    pub fn allocate(self: &Arc<Self>, bytes: usize) -> Result<Memory> {
        let size = block_size(bytes);
        let memory = |address| Memory {
            context: self.clone(),
            address,
            size,
        };
        if let Some(address) = lock(&self.pool).get_mut(&size).and_then(Vec::pop) {
            return Ok(memory(address));
        }
        self.enter()?;
        match self.allocate_new(size) {
            Err(Error::OutOfMemory { .. }) => {
                self.empty_pool()?;
                self.allocate_new(size).map(memory)
            }
            result => result.map(memory),
        }
    }

    fn allocate_new(&self, size: usize) -> Result<Address> {
        let mut address = 0;
        // SAFETY: `address` is valid for the call.
        let code = unsafe { (self.api.memory_allocate)(&mut address, size) };
        self.api.check_memory(size, code)?;
        Ok(address)
    }

    /// Gives unused memory back to the driver.
    fn empty_pool(&self) -> Result<()> {
        // Queued work may still use the blocks.
        self.wait()?;
        for address in std::mem::take(&mut *lock(&self.pool))
            .into_values()
            .flatten()
        {
            // SAFETY: the pool only holds blocks that nothing else refers to.
            let code = unsafe { (self.api.memory_free)(address) };
            self.api.check("cuMemFree", code)?;
        }
        Ok(())
    }

    /// Copies bytes to the GPU, after all work that is already queued.
    pub fn write(&self, to: Address, bytes: &[u8]) -> Result<()> {
        self.enter()?;
        // SAFETY: the caller has checked that `to` has room. `bytes` stays
        // borrowed until the copy is done.
        let code =
            unsafe { (self.api.copy_in)(to, bytes.as_ptr().cast(), bytes.len(), self.stream) };
        let waited = self.wait();
        self.api.check("cuMemcpyHtoDAsync", code)?;
        waited
    }

    /// Copies bytes from the GPU, after all work that is already queued.
    pub fn read(&self, from: Address, bytes: &mut [u8]) -> Result<()> {
        self.enter()?;
        // SAFETY: as in `write`.
        let code = unsafe {
            (self.api.copy_out)(bytes.as_mut_ptr().cast(), from, bytes.len(), self.stream)
        };
        let waited = self.wait();
        self.api.check("cuMemcpyDtoHAsync", code)?;
        waited
    }

    /// Queues a copy between two places on this GPU.
    pub fn copy(&self, from: Address, to: Address, bytes: usize) -> Result<()> {
        self.enter()?;
        // SAFETY: the caller has checked both ranges.
        let code = unsafe { (self.api.copy_inside)(to, from, bytes, self.stream) };
        self.api.check("cuMemcpyDtoDAsync", code)
    }

    /// Queues setting bytes to 0.
    pub fn zero(&self, to: Address, bytes: usize) -> Result<()> {
        self.enter()?;
        // SAFETY: the caller has checked the range.
        let code = unsafe { (self.api.memory_set)(to, 0, bytes, self.stream) };
        self.api.check("cuMemsetD8Async", code)
    }

    /// Whether a kernel file has code that runs on this GPU.
    pub fn has(&self, module: &'static str) -> bool {
        self.enter().is_ok() && self.module(module).is_ok()
    }

    /// Loads a compiled kernel file, once.
    fn module(&self, name: &'static str) -> Result<Handle> {
        lock(&self.modules)
            .entry(name)
            .or_insert_with(|| {
                let (major, minor) = self.capability;
                let no_code = || {
                    Error::NoKernel(format!(
                        "`{name}` was built for {TARGETS}, but this GPU is sm_{major}{minor}; \
                         set `NN_TARGETS=sm_{major}{minor}` and build again"
                    ))
                };
                let (_, code) = KERNELS
                    .iter()
                    .find(|(kernel, _)| *kernel == name)
                    .ok_or_else(no_code)?;
                let mut module = ptr::null_mut();
                // SAFETY: `code` is a complete file made by nvcc.
                let result = unsafe { (self.api.module_load)(&mut module, code.as_ptr().cast()) };
                if result == NO_BINARY {
                    return Err(no_code());
                }
                self.api.check("cuModuleLoadData", result)?;
                Ok(module)
            })
            .clone()
    }

    fn function(&self, module: &'static str, name: &str, shared: u32) -> Result<Handle> {
        if let Some(&function) = lock(&self.functions).get(name) {
            return Ok(function);
        }
        let module = self.module(module)?;
        let symbol = CString::new(name)
            .map_err(|_| Error::NoKernel(format!("`{name}` is not a kernel name")))?;
        let mut function = ptr::null_mut();
        // SAFETY: the module is loaded and `symbol` ends with a zero.
        let code = unsafe { (self.api.module_function)(&mut function, module, symbol.as_ptr()) };
        self.api.check(name, code)?;
        if shared > 0 {
            let bytes = c_int::try_from(shared).unwrap_or(c_int::MAX);
            // SAFETY: the function was just found.
            let code = unsafe { (self.api.function_set)(function, MAX_SHARED_BYTES, bytes) };
            self.api.check("cuFuncSetAttribute", code)?;
        }
        lock(&self.functions).insert(name.into(), function);
        Ok(function)
    }

    /// Queues a kernel.
    ///
    /// # Safety
    ///
    /// `args` must match the kernel's parameters, and the memory they point to
    /// must fit what the kernel does.
    pub unsafe fn launch(
        &self,
        module: &'static str,
        name: &str,
        grid: [usize; 2],
        block: Block,
        args: &[Arg],
    ) -> Result<()> {
        self.enter()?;
        let function = self.function(module, name, block.shared)?;
        let too_large = |_| Error::Shape(format!("too much work for `{name}`"));
        let [x, y] = [
            u32::try_from(grid[0]).map_err(too_large)?,
            u32::try_from(grid[1]).map_err(too_large)?,
        ];
        let mut args: Vec<*mut c_void> = args
            .iter()
            .map(|arg| arg.0.as_ptr().cast_mut().cast())
            .collect();
        // SAFETY: the driver copies the arguments during the call. The rest is
        // up to the caller.
        let code = unsafe {
            (self.api.launch)(
                function,
                x,
                y,
                1,
                block.threads,
                1,
                1,
                block.shared,
                self.stream,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        self.api.check(name, code)
    }
}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cuda:{} ({})", self.index, self.name)
    }
}

/// The size of each group of threads.
#[derive(Clone, Copy)]
pub struct Block {
    pub threads: u32,
    /// Bytes of shared memory to reserve; always the same for one kernel
    pub shared: u32,
}

impl Block {
    pub const fn new(threads: u32) -> Self {
        Self { threads, shared: 0 }
    }
}

/// One kernel argument, stored in place. The largest one is `Strided`.
pub struct Arg(MaybeUninit<[u64; 18]>);

impl<T: Copy> From<T> for Arg {
    fn from(value: T) -> Self {
        const { assert!(size_of::<T>() <= size_of::<Self>() && align_of::<T>() <= 8) };
        let mut arg = Self(MaybeUninit::uninit());
        // SAFETY: the value fits, as checked above.
        unsafe { arg.0.as_mut_ptr().cast::<T>().write(value) };
        arg
    }
}

/// A block of GPU memory, which goes back to the pool when dropped.
///
/// This is safe while a kernel still uses it: all work runs in one queue, so
/// the next user of the block has to wait its turn.
pub struct Memory {
    context: Arc<Context>,
    pub address: Address,
    size: usize,
}

impl Drop for Memory {
    fn drop(&mut self) {
        lock(&self.context.pool)
            .entry(self.size)
            .or_default()
            .push(self.address);
    }
}

/// Rounds up, so that similar sizes can share blocks. At most an eighth is
/// wasted, except for small blocks.
fn block_size(bytes: usize) -> usize {
    let step = (bytes.next_power_of_two() / 16).max(512);
    bytes.max(1).next_multiple_of(step)
}

#[cfg(test)]
mod tests {
    use super::block_size;

    #[test]
    fn blocks_are_large_enough_and_not_wasteful() {
        assert_eq!(block_size(0), 512);
        for bytes in [1, 511, 512, 513, 100_000, 1 << 20, (1 << 30) + 1] {
            let size = block_size(bytes);
            assert!(size >= bytes && size <= bytes + (bytes / 8).max(512));
        }
    }
}
