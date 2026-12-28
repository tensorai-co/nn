//! The CUDA backend for `nn`.

mod blas;
mod context;
mod driver;

use std::{
    collections::{HashMap, HashSet},
    ptr,
    sync::{Arc, LazyLock, Mutex, OnceLock, PoisonError},
};

use blas::{Blas, Product};
use context::{Arg, Block, Context, Memory};
use driver::Address;
use nn_core::{
    Attention, Backend, Binary, Buffer, DType, DeviceKind, Error, KernelInfo, KernelPolicy, Layout,
    Result, View,
};

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

const FLOATS: &[DType] = &[DType::F32, DType::F16, DType::BF16];
const HALVES: &[DType] = &[DType::F16, DType::BF16];

/// The head sizes that `attention_flash.cu` is built for.
///
/// Each one comes with the size of its tiles: how many query rows, and how
/// many keys at a time.
const FLASH: &[(usize, usize, usize)] = &[
    (32, 128, 64),
    (64, 128, 64),
    (80, 128, 64),
    (96, 128, 64),
    (128, 64, 64),
    (160, 64, 32),
    (192, 64, 32),
    (256, 64, 64),
];
/// The largest head size that `attention.h` can hold.
const LARGEST_HEAD: usize = 512;

/// For kernels that work with any number of threads.
const BLOCK: Block = Block::new(256);
/// Dimensions in `Strided`, as in `gpu.h`.
const MAX_DIMS: usize = 6;

/// An NVIDIA GPU.
#[derive(Debug)]
pub struct Cuda {
    context: Arc<Context>,
    arch: String,
    blas: OnceLock<Option<BlasHandle>>,
    logged: Mutex<HashSet<(&'static str, &'static str, DType)>>,
}

struct BlasHandle(Blas);

impl std::fmt::Debug for BlasHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cuBLASLt")
    }
}

/// `Strided` in `gpu.h`
#[repr(C)]
#[derive(Clone, Copy)]
struct Strided {
    shape: [i64; MAX_DIMS],
    a: [i64; MAX_DIMS],
    b: [i64; MAX_DIMS],
}

/// `AttentionShape` in `attention.h`
#[repr(C)]
#[derive(Clone, Copy)]
struct AttentionShape {
    mask_batch: i64,
    mask_head: i64,
    key_batch: i64,
    key_head: i64,
    heads: i32,
    key_heads: i32,
    length: i32,
    key_length: i32,
    dim: i32,
    causal: i32,
    scale: f32,
}

macro_rules! args {
    ($($value:expr),* $(,)?) => { &[$(Arg::from($value)),*] };
}

impl Cuda {
    /// Into how many parts to split the keys of attention, so that a few
    /// blocks of query rows still keep the whole GPU busy.
    fn parts(&self, blocks: usize, key_length: usize) -> usize {
        // Shorter parts are not worth the extra step.
        const SHORTEST: usize = 256;
        let wanted = 2 * self.context.processors / blocks.max(1);
        wanted.min(key_length / SHORTEST).max(1)
    }

    /// Opens a GPU. Opening the same one again returns the first.
    pub fn open(index: usize) -> Result<Arc<Self>> {
        static OPEN: LazyLock<Mutex<HashMap<usize, Arc<Cuda>>>> = LazyLock::new(Default::default);
        let mut open = OPEN.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(cuda) = open.get(&index) {
            return Ok(cuda.clone());
        }
        let context = Arc::new(Context::open(index)?);
        // Without portable kernels nothing works, so fail now with a reason.
        if !context.has("linear") {
            let (major, minor) = context.capability;
            return Err(Error::NoDevice(format!(
                "cuda:{index} is sm_{major}{minor}, but the kernels were built for {TARGETS}; \
                 set `NN_TARGETS=sm_{major}{minor}` and build again"
            )));
        }
        let (major, minor) = context.capability;
        let cuda = Arc::new(Self {
            context,
            arch: format!("sm_{major}{minor}"),
            blas: OnceLock::new(),
            logged: Mutex::default(),
        });
        open.insert(index, cuda.clone());
        Ok(cuda)
    }

    fn blas(&self) -> Option<&Blas> {
        let open = || Blas::open(&self.context).map(BlasHandle);
        self.blas.get_or_init(open).as_ref().map(|blas| &blas.0)
    }

    /// Picks a kernel from a list that is sorted from best to portable. Each
    /// entry says whether that kernel can do the work.
    fn choose(
        &self,
        operation: &'static str,
        dtype: DType,
        policy: KernelPolicy,
        kernels: &[(&'static str, bool)],
    ) -> Result<&'static str> {
        let fits = |&&(_, fits): &&(&str, bool)| fits;
        let named = |name| kernels.iter().find(|&&(kernel, _)| kernel == name);
        let choice = match policy {
            KernelPolicy::Portable => named("portable").filter(fits),
            KernelPolicy::Named(name) if named(name).is_some() => named(name).filter(fits),
            _ => kernels.iter().find(fits),
        };
        let &(name, _) = choice.ok_or_else(|| {
            Error::NoKernel(format!(
                "no `{operation}` kernel fits this input on cuda:{} with {policy:?}",
                self.context.index
            ))
        })?;
        let mut logged = self.logged.lock().unwrap_or_else(PoisonError::into_inner);
        if logged.insert((operation, name, dtype)) {
            log::debug!(
                "cuda:{}: {operation} on {dtype} uses `{name}`",
                self.context.index
            );
        }
        Ok(name)
    }

    /// Queues a kernel whose threads share the work evenly.
    ///
    /// # Safety
    ///
    /// See [`Context::launch`].
    unsafe fn spread(
        &self,
        module: &'static str,
        name: &str,
        count: usize,
        args: &[Arg],
    ) -> Result<()> {
        let blocks = count.div_ceil(BLOCK.threads as usize).min(8192);
        // SAFETY: up to the caller.
        unsafe { self.context.launch(module, name, [blocks, 1], BLOCK, args) }
    }

    fn add_bias(&self, bias: View<'_>, out: View<'_>) -> Result<()> {
        let mut layout = Layout {
            strides: vec![0; out.shape().len()],
            ..bias.layout.clone()
        };
        layout.shape = out.shape().into();
        if let Some(last) = layout.strides.last_mut() {
            *last = 1;
        }
        let bias = View {
            layout: &layout,
            ..bias
        };
        // Each value only depends on itself, so writing in place is fine.
        self.binary(Binary::Add, out, bias, out)
    }
}

/// The address of the first value.
fn address(view: View<'_>) -> Result<Address> {
    let memory = view.buffer.downcast::<Memory>()?;
    Ok(memory.address + (view.layout.offset * view.dtype.size()) as u64)
}

/// The end of a kernel's name.
fn suffix(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::F16 => "f16",
        _ => "bf16",
    }
}

/// The same numbers as in `copy.h`.
fn dtype_code(dtype: DType) -> i32 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        DType::I32 => 3,
        _ => 4,
    }
}

fn int(size: usize) -> Result<i32> {
    i32::try_from(size).map_err(|_| Error::Shape(format!("size {size} is too large")))
}

/// Describes two layouts of the same shape. Neighboring dimensions that are
/// packed in both are joined, so that most shapes need only a few.
fn strided(a: &Layout, b: &Layout) -> Result<Strided> {
    let mut dims: Vec<[usize; 3]> = Vec::new();
    for (i, &size) in a.shape.iter().enumerate() {
        let next = [size, a.strides[i], b.strides[i]];
        match dims.last_mut() {
            _ if size == 1 => {}
            Some(last) if last[1] == size * next[1] && last[2] == size * next[2] => {
                *last = [last[0] * size, next[1], next[2]];
            }
            _ => dims.push(next),
        }
    }
    if dims.len() > MAX_DIMS {
        return Err(Error::Shape(format!("{:?} is too complex", a.shape)));
    }
    let start = MAX_DIMS - dims.len();
    let column = |i: usize, empty: i64| {
        std::array::from_fn(|at| at.checked_sub(start).map_or(empty, |at| dims[at][i] as i64))
    };
    Ok(Strided {
        shape: column(0, 1),
        a: column(1, 0),
        b: column(2, 0),
    })
}

/// Rows and row size when working along the last dimension.
fn rows(view: View<'_>) -> (usize, usize) {
    (view.layout.len() / view.last().max(1), view.last())
}

// SAFETY, for every `launch` and `spread` below: the arguments are listed in
// the order of the kernel's parameters and have the same types. `nn` has
// checked the shapes, so every address has room for what the kernel touches.
#[allow(clippy::undocumented_unsafe_blocks)]
impl Backend for Cuda {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cuda
    }

    fn index(&self) -> usize {
        self.context.index
    }

    fn name(&self) -> &str {
        &self.context.name
    }

    fn arch(&self) -> &str {
        &self.arch
    }

    fn kernels(&self) -> Vec<KernelInfo> {
        let has = |module| self.context.has(module);
        vec![
            KernelInfo::new("linear", "cublaslt", FLOATS, self.blas().is_some()),
            KernelInfo::new("linear", "tensor_core", HALVES, has("linear_tensor_core")),
            KernelInfo::new("linear", "portable", FLOATS, has("linear")),
            KernelInfo::new("attention", "flash", HALVES, has("attention_flash")),
            KernelInfo::new("attention", "portable", FLOATS, has("attention")),
        ]
    }

    fn allocate(&self, bytes: usize) -> Result<Buffer> {
        self.context.allocate(bytes).map(Buffer::new)
    }

    fn write(&self, buffer: &Buffer, bytes: &[u8]) -> Result<()> {
        self.context
            .write(buffer.downcast::<Memory>()?.address, bytes)
    }

    fn read(&self, buffer: &Buffer, offset: usize, bytes: &mut [u8]) -> Result<()> {
        let from = buffer.downcast::<Memory>()?.address + offset as u64;
        self.context.read(from, bytes)
    }

    fn synchronize(&self) -> Result<()> {
        self.context.wait()
    }

    fn copy(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        let count = x.layout.len();
        let (from, to) = (address(x)?, address(out)?);
        if x.dtype == out.dtype && x.layout.is_contiguous() && out.layout.is_contiguous() {
            return self.context.copy(from, to, count * x.dtype.size());
        }
        let shape = strided(x.layout, out.layout)?;
        let items = count as i64;
        if x.dtype == out.dtype {
            let name = format!("nn_copy_{}", x.dtype.size());
            return unsafe { self.spread("copy", &name, count, args![from, to, items, shape]) };
        }
        let (a, b) = (dtype_code(x.dtype), dtype_code(out.dtype));
        let args = args![from, to, items, shape, a, b];
        unsafe { self.spread("copy", "nn_convert", count, args) }
    }

    fn binary(&self, operation: Binary, a: View<'_>, b: View<'_>, out: View<'_>) -> Result<()> {
        let name = match operation {
            Binary::Add => "add",
            Binary::Mul => "mul",
            Binary::Swiglu => "swiglu",
            _ => return Err(Error::NoKernel(format!("no CUDA kernel for {operation:?}"))),
        };
        let name = format!("nn_{name}_{}", suffix(out.dtype));
        let shape = strided(a.layout, b.layout)?;
        let count = out.layout.len();
        let args = args![address(a)?, address(b)?, address(out)?, count as i64, shape];
        unsafe { self.spread("elementwise", &name, count, args) }
    }

    fn silu(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        let count = x.layout.len();
        let name = format!("nn_silu_{}", suffix(x.dtype));
        let args = args![address(x)?, address(out)?, count as i64];
        unsafe { self.spread("elementwise", &name, count, args) }
    }

    fn softmax(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        let (rows, dim) = rows(x);
        let name = format!("nn_softmax_{}", suffix(x.dtype));
        let args = args![address(x)?, address(out)?, int(dim)?];
        unsafe {
            self.context
                .launch("normalize", &name, [rows, 1], BLOCK, args)
        }
    }

    fn rms_norm(&self, x: View<'_>, weight: View<'_>, eps: f32, out: View<'_>) -> Result<()> {
        let (rows, dim) = rows(x);
        let name = format!("nn_rms_norm_{}_{}", suffix(x.dtype), suffix(weight.dtype));
        let args = args![address(x)?, address(weight)?, address(out)?, int(dim)?, eps];
        unsafe {
            self.context
                .launch("normalize", &name, [rows, 1], BLOCK, args)
        }
    }

    fn embedding(&self, ids: View<'_>, weight: View<'_>, out: View<'_>) -> Result<()> {
        let (rows, dim) = (int(weight.shape()[0])?, int(weight.shape()[1])?);
        let name = format!("nn_embedding_{}", suffix(weight.dtype));
        let args = args![address(ids)?, address(weight)?, address(out)?, rows, dim];
        let blocks = [ids.layout.len(), 1];
        unsafe { self.context.launch("index", &name, blocks, BLOCK, args) }
    }

    fn gather(&self, x: View<'_>, indices: View<'_>, out: View<'_>) -> Result<()> {
        let count = indices.layout.len();
        let name = format!("nn_gather_{}", suffix(x.dtype));
        let args = args![
            address(x)?,
            address(indices)?,
            address(out)?,
            count as i64,
            int(x.last())?,
            int(indices.last())?,
        ];
        unsafe { self.spread("index", &name, count, args) }
    }

    fn linear(
        &self,
        policy: KernelPolicy,
        x: View<'_>,
        weight: View<'_>,
        bias: Option<View<'_>>,
        out: View<'_>,
    ) -> Result<()> {
        let (count, dim) = rows(x);
        let rows = weight.shape()[0];
        let (from, by, to) = (address(x)?, address(weight)?, address(out)?);
        let aligned = dim.is_multiple_of(8) && from.is_multiple_of(16) && by.is_multiple_of(16);
        let tensor_core =
            aligned && HALVES.contains(&x.dtype) && self.context.has("linear_tensor_core");
        let kernels = [
            ("cublaslt", self.blas().is_some()),
            ("tensor_core", tensor_core),
            ("portable", true),
        ];
        let kernel = self.choose("linear", x.dtype, policy, &kernels)?;
        let sizes = (int(count)?, int(rows)?, int(dim)?);
        let blocks = |m: usize, n: usize| [count.div_ceil(m), rows.div_ceil(n)];
        match (kernel, self.blas()) {
            ("cublaslt", Some(blas)) => {
                let product = Product {
                    count,
                    rows,
                    dim,
                    dtype: x.dtype,
                };
                unsafe { blas.multiply(&self.context, product, from, by, to) }?;
            }
            ("tensor_core", _) => {
                let name = format!("nn_linear_tensor_core_{}", suffix(x.dtype));
                let args = args![from, by, to, sizes.0, sizes.1, sizes.2];
                let module = "linear_tensor_core";
                // Four stages of two 128 x 32 tiles.
                let block = Block {
                    threads: 256,
                    shared: 4 * 2 * 128 * 32 * 2,
                };
                unsafe {
                    self.context
                        .launch(module, &name, blocks(128, 128), block, args)
                }?;
            }
            _ => {
                let name = format!("nn_linear_{}", suffix(x.dtype));
                let bias = bias.map_or(Ok(0), address)?;
                let args = args![from, by, bias, to, sizes.0, sizes.1, sizes.2];
                return unsafe {
                    self.context
                        .launch("linear", &name, blocks(16, 16), BLOCK, args)
                };
            }
        }
        bias.map_or(Ok(()), |bias| self.add_bias(bias, out))
    }

    fn rope(
        &self,
        x: View<'_>,
        positions: View<'_>,
        frequencies: View<'_>,
        out: View<'_>,
    ) -> Result<()> {
        let pairs = x.layout.len() / 2;
        let name = format!("nn_rope_{}", suffix(x.dtype));
        let args = args![
            address(x)?,
            address(positions)?,
            address(frequencies)?,
            address(out)?,
            pairs as i64,
            int(positions.shape()[0])?,
            int(x.shape()[1])?,
            int(x.shape()[2])?,
            int(x.last() / 2)?,
        ];
        unsafe { self.spread("rope", &name, pairs, args) }
    }

    fn attention(&self, policy: KernelPolicy, inputs: Attention<'_>, out: View<'_>) -> Result<()> {
        let [query, key, value] = [inputs.query, inputs.key, inputs.value];
        let (shape, dim) = (query.shape(), query.last());
        let (batch, heads, length) = (shape[0], shape[1], shape[2]);
        let from = [address(query)?, address(key)?, address(value)?];
        let tile = FLASH.iter().find(|tile| tile.0 == dim);
        let flash = tile.is_some()
            && HALVES.contains(&query.dtype)
            // The kernel looks for the largest score before it scales them.
            && inputs.scale >= 1e-6
            && from.iter().all(|a| a.is_multiple_of(16))
            && key.layout.strides[..2].iter().all(|s| s.is_multiple_of(8))
            && self.context.has("attention_flash");
        let kernels = [("flash", flash), ("portable", dim <= LARGEST_HEAD)];
        let kernel = self.choose("attention", query.dtype, policy, &kernels)?;
        let stride = |i: usize| inputs.mask.map_or(0, |mask| mask.layout.strides[i] as i64);
        let sizes = AttentionShape {
            mask_batch: stride(0),
            mask_head: stride(1),
            key_batch: key.layout.strides[0] as i64,
            key_head: key.layout.strides[1] as i64,
            heads: int(heads)?,
            key_heads: int(key.shape()[1])?,
            length: int(length)?,
            key_length: int(key.shape()[2])?,
            dim: int(dim)?,
            causal: inputs.causal.into(),
            scale: inputs.scale,
        };
        let mask = inputs.mask.map_or(Ok(0), address)?;
        let type_name = suffix(query.dtype);
        if let (Some(&(_, tile_rows, tile_keys)), "flash") = (tile, kernel) {
            let module = "attention_flash";
            let blocks = batch * heads * length.div_ceil(tile_rows);
            let key_length = key.shape()[2];
            let parts = self.parts(blocks, key_length);
            let part_keys = key_length.div_ceil(parts).next_multiple_of(tile_keys);
            let block = Block {
                threads: 128,
                shared: ((tile_rows + 2 * tile_keys) * dim * 2) as u32,
            };
            let name = format!("nn_attention_flash_{type_name}_{dim}");
            let rows = batch * heads * length;
            let (sums, stats) = match parts {
                1 => (None, None),
                _ => (
                    Some(self.context.allocate(parts * rows * dim * 4)?),
                    Some(self.context.allocate(parts * rows * 8)?),
                ),
            };
            let place = |memory: &Option<Memory>| memory.as_ref().map_or(0, |m| m.address);
            let (sums, stats) = (place(&sums), place(&stats));
            let args = args![
                from[0],
                from[1],
                from[2],
                address(out)?,
                mask,
                sizes,
                sums,
                stats,
                int(part_keys)?
            ];
            unsafe {
                self.context
                    .launch(module, &name, [blocks, parts], block, args)
            }?;
            if parts > 1 {
                let name = format!("nn_attention_flash_join_{type_name}");
                let args = args![
                    sums,
                    stats,
                    address(out)?,
                    rows as i64,
                    int(parts)?,
                    int(dim)?
                ];
                unsafe {
                    self.context
                        .launch(module, &name, [rows, 1], Block::new(64), args)
                }?;
            }
            return Ok(());
        }
        let args = args![from[0], from[1], from[2], address(out)?, mask, sizes];
        let blocks = [batch * heads * length, 1];
        let name = format!("nn_attention_{type_name}");
        unsafe {
            self.context
                .launch("attention", &name, blocks, Block::new(128), args)
        }
    }

    fn argmax(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        let (rows, dim) = rows(x);
        let name = format!("nn_top_k_{}", suffix(x.dtype));
        let values: *const () = ptr::null();
        let args = args![address(x)?, values, address(out)?, int(dim)?, 1i32];
        unsafe { self.context.launch("select", &name, [rows, 1], BLOCK, args) }
    }

    fn top_k(&self, x: View<'_>, values: View<'_>, indices: View<'_>) -> Result<()> {
        let (rows, dim) = rows(x);
        let name = format!("nn_top_k_{}", suffix(x.dtype));
        let args = args![
            address(x)?,
            address(values)?,
            address(indices)?,
            int(dim)?,
            int(values.last())?,
        ];
        unsafe { self.context.launch("select", &name, [rows, 1], BLOCK, args) }
    }
}

#[cfg(test)]
mod tests {
    use super::strided;
    use nn_core::Layout;

    #[test]
    fn joins_packed_dimensions() {
        let packed = Layout::contiguous([2, 3, 1, 4]);
        let s = strided(&packed, &packed).unwrap();
        assert_eq!((s.shape, s.a), ([1, 1, 1, 1, 1, 24], [0, 0, 0, 0, 0, 1]));
        let mut swapped = packed.clone();
        swapped.shape = vec![3, 2, 1, 4];
        swapped.strides = vec![4, 12, 4, 1];
        let s = strided(&swapped, &Layout::contiguous([3, 2, 1, 4])).unwrap();
        assert_eq!(s.shape, [1, 1, 1, 3, 2, 4]);
        assert_eq!((s.a, s.b), ([0, 0, 0, 4, 12, 1], [0, 0, 0, 8, 4, 1]));
    }
}
