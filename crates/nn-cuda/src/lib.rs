//! The CUDA backend for `nn`.

mod blas;
mod context;
mod driver;
mod peer;

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, LazyLock, Mutex, OnceLock, PoisonError},
};

use blas::{Blas, Product};
use context::{Arg, Block, Context, Memory};
use driver::Address;
use nn_core::{
    Attention, Backend, Binary, Buffer, DType, DeviceKind, Error, Format, Heads, Joined,
    KernelInfo, KernelPolicy, Layout, LinearAttention, Norm, Pages, Quantization, Reading, Reduce,
    Result, Rule, Unary, View, Weight,
};

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

const FLOATS: &[DType] = &[DType::F32, DType::F16, DType::BF16];
const HALVES: &[DType] = &[DType::F16, DType::BF16];

/// The head sizes that `attention_flash.cu` is built for.
///
/// Each one has the size of the queries and keys, that of the values, and the
/// size of its tiles: how many query rows, and how many keys at a time.
const FLASH: &[(usize, usize, usize, usize)] = &[
    (32, 32, 128, 64),
    (64, 64, 128, 64),
    (72, 72, 128, 64),
    (80, 80, 128, 64),
    (96, 96, 128, 64),
    (128, 128, 64, 64),
    (160, 160, 64, 32),
    (192, 128, 64, 32),
    (192, 192, 64, 32),
    (256, 256, 64, 64),
    (512, 512, 64, 16),
];
/// As in `grouped_tensor_core.h`
const COLUMNS: usize = 128;
/// Up to this many rows, `linear` reads quantized weights directly. With more, turning them
/// into plain values first pays off. Measured on an A40.
const FEW_ROWS: usize = 256;
/// Up to this many bytes for all rows together, `linear` starts with the portable kernel
const LITTLE: usize = 8 << 20;
/// As in `quantized_linear_tensor_core.cu`
const PIECE: usize = 64;
/// The most matrices that `group_parts.h` can tell apart
const MOST_GROUPS: usize = 1024;
/// The largest head size that `attention.h` can hold.
const LARGEST_HEAD: usize = 1024;

/// The largest key that `linear_attention.h` can hold
const LARGEST_KEY: usize = 1024;
/// The same where each row of a table fades on its own
const LARGEST_EACH: usize = 128;

/// For kernels that work with any number of threads.
const BLOCK: Block = Block::new(256);
/// Dimensions in `Strided`, as in `gpu.h`.
const MAX_DIMS: usize = 6;

/// How many GPUs there are. None, if there is no driver.
pub fn count() -> usize {
    context::count().unwrap_or(0)
}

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

impl Strided {
    /// The same for groups of `size` neighbors, if everything is a multiple of it.
    fn grouped(mut self, size: usize) -> Option<Self> {
        const LAST: usize = MAX_DIMS - 1;
        let size = size as i64;
        let strides = [&self.a, &self.b].map(|strides| strides.split_at(LAST));
        let is_multiple = |value: &i64| value % size == 0;
        let fits = |(outer, last): (&[i64], &[i64])| last == [1] && outer.iter().all(is_multiple);
        if size == 1 || !is_multiple(&self.shape[LAST]) || !strides.into_iter().all(fits) {
            return None;
        }
        self.shape[LAST] /= size;
        for strides in [&mut self.a, &mut self.b] {
            strides[..LAST]
                .iter_mut()
                .for_each(|stride| *stride /= size);
        }
        Some(self)
    }
}

/// `AttentionMemory` in `attention_shape.h`
#[repr(C)]
#[derive(Clone, Copy)]
struct AttentionMemory {
    query: Address,
    key: Address,
    value: Address,
    out: Address,
    mask: Address,
    sink: Address,
    bias: Address,
    chosen: Address,
    pages: Address,
    sequences: Address,
}

/// `AttentionShape` in `attention_shape.h`
#[repr(C)]
#[derive(Clone, Copy)]
struct AttentionShape {
    mask: [i64; 2],
    key: [i64; 3],
    value: [i64; 3],
    sink: [i64; 3],
    rows: i64,
    heads: i32,
    key_heads: i32,
    length: i32,
    key_length: i32,
    dim: i32,
    value_dim: i32,
    causal: i32,
    window: i32,
    scale: f32,
    limit: f32,
    distances: i32,
    blocks: i32,
    block_size: i32,
    page_length: i32,
    page_columns: i32,
    sequence_count: i32,
    shared: i32,
    tile: i32,
    tile_column: i32,
}

/// `TableMemory` in `linear_attention.h`
#[repr(C)]
#[derive(Clone, Copy)]
struct TableMemory {
    query: Address,
    key: Address,
    value: Address,
    decay: Address,
    rate: Address,
    state: Address,
    out: Address,
    sequences: Address,
}

/// `TableShape` in `linear_attention.h`
#[repr(C)]
#[derive(Clone, Copy)]
struct TableShape {
    query: [i64; 2],
    key: [i64; 2],
    value: [i64; 2],
    heads: i32,
    key_heads: i32,
    key_dim: i32,
    value_dim: i32,
}

/// `RopeShape` in `rope.h`
#[repr(C)]
#[derive(Clone, Copy)]
struct RopeShape {
    strides: [i64; 3],
    positions: i32,
    heads: i32,
    length: i32,
    half: i32,
    pairs: i32,
    interleaved: i32,
    directions: i32,
    unused: i32,
}

/// `HeadsShape` in `joined.h`
#[repr(C)]
#[derive(Clone, Copy)]
struct HeadsShape {
    heads_apart: [i64; 3],
    rows_apart: [i64; 3],
    cache: i64,
    heads: i32,
    key_heads: i32,
    length: i32,
    dim: i32,
    pairs: i32,
    eps: [f32; 2],
}

/// `GroupedShape` in `grouped_tensor_core.h`
#[repr(C)]
#[derive(Clone, Copy)]
struct GroupedShape {
    count: i32,
    rows: i32,
    dim: i32,
    block_rows: i32,
    each: i32,
    padding: i32,
    bias: Address,
}

impl GroupedShape {
    fn new(x: View<'_>, out: View<'_>, bias: Option<View<'_>>, block_rows: usize) -> Result<Self> {
        let ((from, dim), (count, size)) = (rows(x), rows(out));
        Ok(Self {
            count: int(count)?,
            rows: int(size)?,
            dim: int(dim)?,
            block_rows: int(block_rows)?,
            each: int(count / from)?,
            padding: 0,
            bias: bias.map_or(Ok(0), address)?,
        })
    }
}

/// The matrices for the rows of a result.
#[derive(Clone, Copy)]
struct Groups<'a> {
    /// The number of the matrix for each row
    picks: View<'a>,
    /// How many there are
    matrices: usize,
    /// One row for each matrix
    bias: Option<View<'a>>,
}

/// What `group_parts.h` writes.
struct Parts {
    order: Memory,
    parts: Memory,
    count: usize,
    /// The most rows in each
    size: usize,
}

/// Up to how many values `top_k` compares all with each other, as in `select.h`
const FEW_VALUES: usize = 512;

/// The orders of a prepared weight, as in `quantized.h`
const ORDER_CODES: u32 = 1;
const ORDER_SCALES: u32 = 2;
const ORDER_POWERS: u32 = 3;

/// `Codes` in `quantized.h`
#[repr(C)]
#[derive(Clone, Copy)]
struct Codes {
    codes: Address,
    scales: Address,
    zeros: Address,
    rows: i32,
    dim: i32,
    block_rows: i32,
    block_columns: i32,
    scale_type: i32,
    zero_type: i32,
    multiplier: f32,
    order: i32,
}

macro_rules! args {
    ($($value:expr),* $(,)?) => { &[$(Arg::from($value)),*] };
}

impl Cuda {
    /// The positions of the `count` largest values of each row, and the values themselves
    /// if there is a place for them.
    fn largest(&self, x: View<'_>, values: Address, indices: View<'_>, count: usize) -> Result<()> {
        const MODULE: &str = "select";
        /// How many values are worth a block of their own
        const PIECE: usize = 4096;
        /// `Pick` in `select.h`
        const PICK: usize = 8;
        let (rows, dim) = rows(x);
        let (from, to, dtype) = (address(x)?, address(indices)?, suffix(x.dtype));
        let (mut block, mut kind) = row_block(dim, &[from]);
        if count > 1 && dim <= FEW_VALUES {
            (block, kind) = (few_block(dim), "few_");
        }
        let (size, wanted) = (int(dim)?, int(count)?);
        // Few rows don't fill the GPU, so several blocks share each one.
        let parts = (2 * self.context.processors / rows).min(dim / PIECE);
        if parts <= 1 {
            let name = format!("nn_top_k_{kind}{dtype}");
            let args = args![from, values, to, size, wanted];
            // SAFETY: the arguments match the kernel, and `nn` has checked the shapes.
            return unsafe { self.context.launch(MODULE, &name, [rows, 1], block, args) };
        }
        let piece = dim.div_ceil(parts).next_multiple_of(8);
        let parts = dim.div_ceil(piece);
        let found = self.context.allocate(rows * parts * count * PICK)?;
        // SAFETY: as above, and `found` has room for what all blocks find.
        unsafe {
            let name = format!("nn_top_k_part_{kind}{dtype}");
            let args = args![from, found.address, size, wanted, int(piece)?];
            self.context
                .launch(MODULE, &name, [rows, parts], block, args)?;
            let name = format!("nn_top_k_join_{dtype}");
            let args = args![from, found.address, values, to, size, wanted, int(parts)?];
            self.each(MODULE, &name, rows, args)
        }
    }

    /// See [`Heads`]. Returns whether the sizes fit.
    fn store_heads(&self, new: Heads<'_>) -> Result<bool> {
        let parts = [new.query, new.key, new.value];
        let [from, to] = [parts, [new.out, new.keys, new.values]].map(|all| all.map(address));
        let ([query, key, value], [out, keys, values]) = (from, to);
        let weights = new.weights.map(|all| all.map(address));
        let [by_query, by_key] = weights.unwrap_or([Ok(0), Ok(0)]);
        let (query, key, value, out) = (query?, key?, value?, out?);
        let (keys, values, by_query, by_key) = (keys?, values?, by_query?, by_key?);
        let strides = |i: usize| parts.map(|part| part.layout.strides[i] as i64);
        let (heads_apart, rows_apart) = (strides(1), strides(2));
        let [_, heads, length, dim] = [0, 1, 2, 3].map(|i| new.query.shape()[i]);
        let key_heads = new.key.shape()[1];
        let pairs = new.frequencies.last();
        // The threads for each head of a row, with 16 values each
        let team = (dim / 16).next_power_of_two();
        let mut apart = heads_apart.iter().chain(&rows_apart);
        if !dim.is_multiple_of(16)
            || team > BLOCK.threads as usize
            || !pairs.is_multiple_of(8)
            || apart.any(|stride| stride % 8 != 0)
            || !is_aligned(&[query, key, value, out, keys, values, by_query, by_key])
        {
            return Ok(false);
        }
        let shape = HeadsShape {
            heads_apart,
            rows_apart,
            cache: new.keys.shape()[2] as i64,
            heads: int(heads)?,
            key_heads: int(key_heads)?,
            length: int(length)?,
            dim: int(dim)?,
            pairs: int(pairs)?,
            eps: new.eps,
        };
        let weight_type = new
            .weights
            .map_or(new.query.dtype, |[weight, _]| weight.dtype);
        let name = format!(
            "nn_store_heads_{}_{}",
            suffix(new.query.dtype),
            suffix(weight_type)
        );
        let args = args![
            query,
            key,
            value,
            out,
            keys,
            values,
            by_query,
            by_key,
            address(new.positions)?,
            address(new.frequencies)?,
            address(new.slots)?,
            shape,
            int(team)?,
        ];
        let items = length * (heads + 2 * key_heads);
        // Every head needs a team, so this must not be limited as in `spread`.
        let blocks = (items * team).div_ceil(BLOCK.threads as usize);
        // SAFETY: the arguments match the kernel, and `nn` has checked the shapes.
        unsafe {
            self.context
                .launch("joined", &name, [blocks, 1], BLOCK, args)
        }?;
        Ok(true)
    }

    /// Into how many parts to split the keys of attention, so that a few
    /// blocks of query rows still keep the whole GPU busy.
    fn parts(&self, blocks: usize, key_length: usize) -> usize {
        // Every kernel takes at least this many at a time. Measured on an A40.
        const SHORTEST: usize = 64;
        let wanted = 2 * self.context.processors / blocks.max(1);
        wanted.min(key_length / SHORTEST).max(1)
    }

    /// How many rows of x each block of `grouped_tensor_core.h` takes, out of
    /// `count`. With 64, few rows would leave most of the GPU without work.
    fn block_rows(&self, count: usize, rows: usize) -> usize {
        let columns = rows.div_ceil(128);
        let busy = |size: &usize| count.div_ceil(*size) * columns >= 4 * self.context.processors;
        [64, 32, 16, 8].into_iter().find(busy).unwrap_or(4)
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
        if !context.has("copy") {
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

    /// Queues a kernel with one block for each row.
    ///
    /// # Safety
    ///
    /// See [`Context::launch`].
    unsafe fn each(
        &self,
        module: &'static str,
        name: &str,
        rows: usize,
        args: &[Arg],
    ) -> Result<()> {
        // SAFETY: up to the caller.
        unsafe { self.context.launch(module, name, [rows, 1], BLOCK, args) }
    }

    /// Splits rows into parts of up to `size` with the same group, for
    /// `grouped_tensor_core.h`.
    fn group_parts(
        &self,
        groups: View<'_>,
        count: usize,
        matrices: usize,
        size: usize,
    ) -> Result<Parts> {
        // Each group can end with a part that is not full.
        let most = (matrices + 1).min(count) + count / size;
        let parts = Parts {
            order: self.context.allocate(count * 4)?,
            parts: self.context.allocate(most * 12)?,
            count: most,
            size,
        };
        let args = args![
            address(groups)?,
            parts.order.address,
            parts.parts.address,
            int(count)?,
            int(matrices)?,
            int(size)?,
            int(most)?,
        ];
        // SAFETY: the arguments match the kernel, and both blocks have room for what
        // it writes.
        unsafe { self.each("group_parts", "nn_group_parts", 1, args)? };
        Ok(parts)
    }

    /// Writes the positions that sort each row to `out`.
    fn sort(&self, x: View<'_>, descending: bool, out: Address) -> Result<()> {
        // `PART` in `sort.h`
        const PART: usize = 2048;
        let (rows, dim) = rows(x);
        let count = rows * dim;
        let parts = rows * dim.div_ceil(PART);
        let mut from = self.context.allocate(count * 8)?;
        let mut to = self.context.allocate(count * 8)?;
        let name = match x.dtype {
            DType::I32 => "nn_sort_start_i32".into(),
            dtype => format!("nn_sort_start_{}", suffix(dtype)),
        };
        let size = int(dim)?;
        let args = args![address(x)?, from.address, size, i32::from(descending)];
        // SAFETY: both blocks have room for 8 bytes for each value, and `out`
        // has room for 4.
        unsafe {
            self.each("sort", &name, parts, args)?;
            let mut width = PART;
            while width < dim {
                let args = args![from.address, to.address, size, int(width)?];
                self.each("sort", "nn_sort_merge", parts, args)?;
                std::mem::swap(&mut from, &mut to);
                width *= 2;
            }
            let args = args![from.address, out, count as i64];
            self.spread("sort", "nn_sort_finish", count, args)
        }
    }

    /// Writes the values of `rows` rows of codes.
    fn dequantize_to(
        &self,
        to: Address,
        dtype: DType,
        weight: Codes,
        format: Format,
        rows: usize,
    ) -> Result<()> {
        let parts = rows * (weight.dim as usize).div_ceil(8);
        let name = format!("nn_dequantize_{}_{}", format_name(format)?, suffix(dtype));
        let args = args![weight, to, parts as i64];
        // SAFETY: the arguments match the kernel, and the caller has made room.
        unsafe { self.spread("quantized_linear", &name, parts, args) }
    }

    /// `linear`, or with `groups` and the number of matrices `grouped_linear`.
    fn quantized_linear(
        &self,
        policy: KernelPolicy,
        x: View<'_>,
        weight: Codes,
        format: Format,
        groups: Option<Groups<'_>>,
        out: View<'_>,
    ) -> Result<()> {
        let ((_, dim), (count, rows)) = (rows(x), rows(out));
        let (from, to) = (address(x)?, address(out)?);
        let row_bytes = dim * format.bits() / 8;
        let tensor_core = dim.is_multiple_of(8)
            && row_bytes.is_multiple_of(16)
            && from.is_multiple_of(16)
            && weight.codes.is_multiple_of(16)
            && HALVES.contains(&x.dtype)
            && self.context.has("quantized_linear_tensor_core");
        let matrices = groups.map_or(1, |groups| groups.matrices);
        let tensor_core = tensor_core && matrices <= MOST_GROUPS;
        let direct = tensor_core
            .then(|| direct(&weight, format, x.dtype))
            .flatten();
        // With few rows for each matrix, reading the codes takes the most time.
        let few = groups.is_some() || count <= FEW_ROWS;
        // "direct" takes some time to start, and even more to sort rows by their matrix. The
        // portable kernel is faster if there is little to read, or if most rows have a matrix
        // of their own. Measured on an A40, with the kinds of weights that it reads fast.
        let small = match (groups, format.bits()) {
            (Some(_), bits) => count * 2 <= matrices && (bits == 8 || weight.block_columns == 32),
            (None, 8) => count <= 2 || count * rows * row_bytes <= LITTLE,
            _ => false,
        };
        let mut kernels = match (few, count < 2 * matrices) {
            _ if small => ["portable", "direct", "cublaslt", "tensor_core"],
            (true, true) => ["direct", "portable", "cublaslt", "tensor_core"],
            (true, false) => ["direct", "cublaslt", "tensor_core", "portable"],
            _ => ["cublaslt", "direct", "tensor_core", "portable"],
        }
        .map(|name| (name, true));
        for (name, fits) in &mut kernels {
            *fits = match *name {
                "cublaslt" => groups.is_none() && self.blas().is_some(),
                "tensor_core" => tensor_core && weight.order == 0,
                "direct" => direct.is_some(),
                _ => true,
            };
        }
        let operation = groups.map_or("linear", |_| "grouped_linear");
        let kernel = self.choose(operation, x.dtype, policy, &kernels)?;
        let picks = groups.map_or(Ok(0), |groups| address(groups.picks))?;
        let bias = groups.and_then(|groups| groups.bias);
        let (format_name, dtype) = (format_name(format)?, suffix(x.dtype));
        if kernel == "portable" {
            let name = format!("nn_quantized_linear_{format_name}_{dtype}");
            let shape = GroupedShape::new(x, out, bias, 0)?;
            let matrices = int(matrices)?;
            let args = args![from, weight, picks, to, matrices, shape.bias, shape.each];
            let blocks = [count, rows.div_ceil(8)];
            // SAFETY: the arguments match the kernel, and `nn` has checked the
            // shapes.
            return unsafe {
                self.context
                    .launch("quantized_linear", &name, blocks, BLOCK, args)
            };
        }
        if let ("direct", Some(many)) = (kernel, direct) {
            return self.direct_linear(x, weight, many, format, groups, out);
        }
        if let ("cublaslt", Some(blas)) = (kernel, self.blas()) {
            let product = Product {
                count,
                rows,
                dim,
                dtype: x.dtype,
            };
            let values = self.context.allocate(rows * dim * x.dtype.size())?;
            self.dequantize_to(values.address, x.dtype, weight, format, rows)?;
            // SAFETY: all three have the sizes of `product`.
            return unsafe { blas.multiply(&self.context, product, from, values.address, to) };
        }
        let size = if count > 32 * matrices { 64 } else { 32 };
        let parts = groups.map(|groups| self.group_parts(groups.picks, count, matrices, size));
        let parts = parts.transpose()?;
        let block_rows = self.block_rows(count, rows);
        let [part, order] = match &parts {
            Some(parts) => [parts.parts.address, parts.order.address],
            None => [0, 0],
        };
        let shape = GroupedShape::new(x, out, bias, block_rows)?;
        let args = args![from, weight, part, order, to, shape];
        let size = parts.as_ref().map_or(64, |parts| parts.size);
        let name = format!("nn_quantized_linear_tensor_core_{format_name}_{size}_{dtype}");
        // Two pieces of each row, and a tile of values
        let block = grouped_block(size, 2 * COLUMNS * PIECE + COLUMNS * 32 * 2);
        let blocks = parts
            .as_ref()
            .map_or(count.div_ceil(block_rows), |parts| parts.count);
        let blocks = [blocks, rows.div_ceil(COLUMNS)];
        // SAFETY: as above.
        unsafe {
            self.context
                .launch("quantized_linear_tensor_core", &name, blocks, block, args)
        }
    }

    /// The kernel "direct" of `quantized_linear`. `many` is part of its name.
    fn direct_linear(
        &self,
        x: View<'_>,
        weight: Codes,
        many: &str,
        format: Format,
        groups: Option<Groups<'_>>,
        out: View<'_>,
    ) -> Result<()> {
        const MODULE: &str = "quantized_linear_direct";
        let ((_, dim), (count, rows)) = (rows(x), rows(out));
        let matrices = groups.map_or(1, |groups| groups.matrices);
        // Larger blocks read the weight less often, but smaller ones save work if most would
        // be nearly empty. Measured on an A40, with gpt-oss for the experts.
        let size = match count.div_ceil(matrices) {
            ..=2 => 16,
            3..=20 => 32,
            21..=64 => 64,
            _ => 128,
        };
        let parts = groups.map(|groups| self.group_parts(groups.picks, count, matrices, size));
        let parts = parts.transpose()?;
        let down = parts
            .as_ref()
            .map_or(count.div_ceil(size), |parts| parts.count);
        let across = rows.div_ceil(COLUMNS);
        // Too few blocks would leave most of the GPU without work. Small ones of a few
        // experts work best in larger numbers. For few rows, adding up the slices is quick,
        // so one more is better than processors that wait. Measured on an A40.
        let each = if groups.is_some() && size == 16 { 8 } else { 2 };
        let (wanted, blocks) = (each * self.context.processors, down * across);
        let slices = if size == 16 {
            wanted.div_ceil(blocks)
        } else {
            wanted / blocks
        };
        let slices = slices.clamp(1, dim.div_ceil(256));
        let sums = (slices > 1).then(|| self.context.allocate(slices * count * rows * 4));
        let sums = sums.transpose()?;
        let place = |memory: Option<&Memory>| memory.map_or(0, |memory| memory.address);
        let args = args![
            address(x)?,
            weight,
            place(parts.as_ref().map(|parts| &parts.parts)),
            place(parts.as_ref().map(|parts| &parts.order)),
            address(out)?,
            place(sums.as_ref()),
            GroupedShape::new(x, out, groups.and_then(|groups| groups.bias), size)?,
        ];
        let (format_name, dtype) = (format_name(format)?, suffix(x.dtype));
        let name = format!("nn_quantized_linear_direct_{format_name}{many}_{size}_{dtype}");
        // Two or three pieces of each row, and the same of scales
        let pieces = if format.bits() == 8 { 3 } else { 2 };
        let scales = if many.is_empty() { 0 } else { 2 * 8 * 2 };
        let mut block = grouped_block(size, COLUMNS * (pieces * PIECE + scales));
        if size > 64 {
            // One tile of x less, as in the kernel
            block.shared -= int(size * 32 * 2)? as u32;
        }
        // SAFETY: the arguments match the kernels, `nn` has checked the shapes, and
        // there is room for what the kernels write.
        unsafe {
            self.context
                .launch(MODULE, &name, [slices * across, down], block, args)?;
            if slices == 1 {
                return Ok(());
            }
            let total = count * rows;
            let args = args![
                place(sums.as_ref()),
                address(out)?,
                total as i64,
                int(slices)?
            ];
            self.spread(MODULE, &format!("nn_sum_slices_{dtype}"), total, args)
        }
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

/// The block of `grouped_tensor_core.h`: two lists of rows, four stages with a tile of
/// x that is 32 deep, and `weight` bytes for the matrices.
fn grouped_block(rows: usize, weight: usize) -> Block {
    let bytes = 2 * rows * 4 + 4 * rows * 32 * 2 + weight;
    Block {
        threads: 2 * COLUMNS as u32,
        shared: bytes as u32,
    }
}

/// The address of the first value.
fn address(view: View<'_>) -> Result<Address> {
    let memory = view.buffer.downcast::<Memory>()?;
    Ok(memory.address + (view.layout.offset * view.dtype.size()) as u64)
}

/// Whether these addresses allow reading 16 bytes at once.
fn is_aligned(addresses: &[Address]) -> bool {
    addresses.iter().all(|address| address % 16 == 0)
}

/// The block for rows of this size, and the middle of the kernel's name. Where
/// possible, each thread takes 8 neighbors at a time.
fn row_block(dim: usize, addresses: &[Address]) -> (Block, &'static str) {
    if dim % 8 != 0 || !is_aligned(addresses) {
        return (BLOCK, "");
    }
    let threads = (dim / 8).next_power_of_two().clamp(16, 256);
    (Block::new(threads as u32), "eight_")
}

/// The block for comparing up to [`FEW_VALUES`] with each other, in groups of 32.
fn few_block(dim: usize) -> Block {
    Block::new(dim.next_power_of_two().clamp(32, 256) as u32)
}

/// The end of a kernel's name.
fn suffix(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::F16 => "f16",
        _ => "bf16",
    }
}

/// The same numbers as in `types.h`.
fn dtype_code(dtype: DType) -> Result<i32> {
    Ok(match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        DType::I32 => 3,
        DType::Bool => 4,
        DType::U8 => 5,
        DType::I8 => 6,
        DType::I64 => 7,
        DType::F8E4M3 => 8,
        _ => return Err(Error::NoKernel(format!("no CUDA kernel for {dtype}"))),
    })
}

/// The part of a kernel's name that stands for a format.
fn format_name(format: Format) -> Result<&'static str> {
    Ok(match format {
        Format::F8E4M3 => "f8e4m3",
        Format::I8 => "i8",
        Format::U8 => "u8",
        Format::I4 => "i4",
        Format::U4 => "u4",
        Format::F4E2M1 => "f4e2m1",
        _ => return Err(Error::NoKernel(format!("no CUDA kernel for {format:?}"))),
    })
}

/// Whether `quantized_linear_direct.cu` can read a weight, and the part of the kernel's
/// name that says how it reads the scales.
fn direct(weight: &Codes, format: Format, dtype: DType) -> Option<&'static str> {
    if weight.block_columns != 32 {
        let fits = weight.block_columns % 32 == 0 || weight.block_columns >= weight.dim;
        return fits.then_some("");
    }
    // It copies pairs of scales of 2 bytes.
    let pairs = weight.dim % 64 == 0 && weight.block_rows == 1 && weight.scales % 4 == 0;
    let two_bytes = [DType::F16, DType::BF16].map(|dtype| dtype_code(dtype).ok());
    if !pairs || !two_bytes.contains(&Some(weight.scale_type)) || weight.zeros != 0 {
        return None;
    }
    let powers = weight.order == ORDER_POWERS as i32 && weight.multiplier == 1.0;
    match format {
        Format::F4E2M1 if powers && dtype == DType::BF16 => Some("_powers"),
        Format::I4 | Format::U4 | Format::F4E2M1 => Some("_many"),
        _ => None,
    }
}

/// Describes a quantized weight of matrices with `dim` columns.
fn codes(values: View<'_>, quantization: Quantization<'_>, dim: usize) -> Result<Codes> {
    let rows = values.shape()[values.shape().len() - 2];
    let zeros = quantization.zeros;
    Ok(Codes {
        codes: address(values)?,
        scales: address(quantization.scales)?,
        zeros: zeros.map_or(Ok(0), address)?,
        rows: int(rows)?,
        dim: int(dim)?,
        block_rows: int(quantization.block[0])?,
        block_columns: int(quantization.block[1])?,
        scale_type: dtype_code(quantization.scales.dtype)?,
        zero_type: zeros.map_or(Ok(0), |zeros| dtype_code(zeros.dtype))?,
        multiplier: quantization.multiplier,
        order: quantization.order as i32,
    })
}

/// The same numbers as in `elementwise.h`, and the two settings.
fn unary_code(operation: Unary) -> Result<(i32, f32, f32)> {
    Ok(match operation {
        Unary::Silu => (0, 0.0, 0.0),
        Unary::Sigmoid => (1, 0.0, 0.0),
        Unary::Relu => (2, 0.0, 0.0),
        Unary::Tanh => (3, 0.0, 0.0),
        Unary::Exp => (4, 0.0, 0.0),
        Unary::Softplus => (5, 0.0, 0.0),
        Unary::Gelu => (6, 0.0, 0.0),
        Unary::GeluTanh => (7, 0.0, 0.0),
        Unary::Clamp { min, max } => (8, min, max),
        Unary::Affine { scale, offset } => (9, scale, offset),
        Unary::Xielu { positive, negative } => (10, positive, negative),
        Unary::Sqrt => (11, 0.0, 0.0),
        _ => return Err(Error::NoKernel(format!("no CUDA kernel for {operation:?}"))),
    })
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

/// The layout of the rows, without the last dimension.
fn outer(view: View<'_>) -> Layout {
    let mut layout = view.layout.clone();
    layout.shape.pop();
    layout.strides.pop();
    layout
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
            KernelInfo::new("linear", "direct", HALVES, has("quantized_linear_direct")),
            KernelInfo::new("linear", "cublaslt", FLOATS, self.blas().is_some()),
            KernelInfo::new("linear", "tensor_core", HALVES, has("linear_tensor_core")),
            KernelInfo::new("linear", "portable", FLOATS, has("grouped_linear")),
            KernelInfo::new(
                "grouped_linear",
                "direct",
                HALVES,
                has("quantized_linear_direct"),
            ),
            KernelInfo::new(
                "grouped_linear",
                "tensor_core",
                HALVES,
                has("grouped_linear_tensor_core"),
            ),
            KernelInfo::new("grouped_linear", "portable", FLOATS, has("grouped_linear")),
            KernelInfo::new("attention", "flash", HALVES, has("attention_flash")),
            KernelInfo::new("attention", "portable", FLOATS, has("attention")),
            KernelInfo::new("gated_delta", "split", FLOATS, has("linear_attention")),
            KernelInfo::new("gated_delta", "portable", FLOATS, has("linear_attention")),
            KernelInfo::new("selective_scan", "split", FLOATS, has("linear_attention")),
            KernelInfo::new(
                "selective_scan",
                "portable",
                FLOATS,
                has("linear_attention"),
            ),
            KernelInfo::new(
                "selective_scan_each",
                "portable",
                FLOATS,
                has("linear_attention"),
            ),
        ]
    }

    fn allocate(&self, bytes: usize) -> Result<Buffer> {
        self.context.allocate(bytes).map(Buffer::new)
    }

    fn write(&self, buffer: &Buffer, bytes: &[u8]) -> Result<()> {
        self.context
            .write(buffer.downcast::<Memory>()?.address, bytes)
    }

    fn zero(&self, buffer: &Buffer, bytes: usize) -> Result<()> {
        self.context
            .zero(buffer.downcast::<Memory>()?.address, bytes)
    }

    fn read(&self, buffer: &Buffer, offset: usize, bytes: &mut [u8]) -> Result<()> {
        let from = buffer.downcast::<Memory>()?.address + offset as u64;
        self.context.read(from, bytes)
    }

    fn start_read(&self, buffer: &Buffer, offset: usize, bytes: usize) -> Result<Box<dyn Reading>> {
        let from = buffer.downcast::<Memory>()?.address + offset as u64;
        Ok(Box::new(self.context.start_read(from, bytes)?))
    }

    fn memory(&self) -> Result<Option<(usize, usize)>> {
        self.context.memory().map(Some)
    }

    fn release_memory(&self) -> Result<()> {
        self.context.empty_pool()
    }

    fn synchronize(&self) -> Result<()> {
        self.context.wait()
    }

    fn copy_to_device(
        &self,
        from: &Buffer,
        offset: usize,
        bytes: usize,
        to: &Buffer,
    ) -> Result<bool> {
        let (from, to) = (from.downcast::<Memory>()?, to.downcast::<Memory>()?);
        let start = from.address + offset as u64;
        self.context
            .copy_to(start, &to.context, to.address, bytes)?;
        Ok(true)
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
            // 16 bytes at once are much faster.
            let group = 16 / x.dtype.size();
            if let Some(shape) = shape.grouped(group).filter(|_| is_aligned(&[from, to])) {
                let (count, items) = (count / group, items / group as i64);
                let args = args![from, to, items, shape];
                return unsafe { self.spread("copy", "nn_copy_16", count, args) };
            }
            let name = format!("nn_copy_{}", x.dtype.size());
            return unsafe { self.spread("copy", &name, count, args![from, to, items, shape]) };
        }
        let (a, b) = (dtype_code(x.dtype)?, dtype_code(out.dtype)?);
        let args = args![from, to, items, shape, a, b];
        unsafe { self.spread("copy", "nn_convert", count, args) }
    }

    fn index_copy(&self, x: View<'_>, dim: usize, indices: View<'_>, out: View<'_>) -> Result<()> {
        let (mut from, mut to) = (x.layout.clone(), out.layout.clone());
        let picks = from.shape.remove(dim);
        let size = to.shape.remove(dim);
        let steps = [&mut from, &mut to].map(|layout| layout.strides.remove(dim) as i64);
        let (from, shape) = (address(x)?, strided(&from, &to)?);
        let to = address(out)?;
        // As in `copy`
        let mut group = 16 / x.dtype.size();
        let is_multiple = steps.iter().all(|step| step % group as i64 == 0);
        let grouped = shape.grouped(group);
        let grouped = grouped.filter(|_| is_multiple && is_aligned(&[from, to]));
        if grouped.is_none() {
            group = 1;
        }
        let count = x.layout.len() / group;
        let args = args![
            from,
            address(indices)?,
            to,
            count as i64,
            grouped.unwrap_or(shape),
            int(picks)?,
            steps[0] / group as i64,
            steps[1] / group as i64,
            int(size)?,
        ];
        let name = format!("nn_index_copy_{}", group * x.dtype.size());
        unsafe { self.spread("copy", &name, count, args) }
    }

    fn binary(&self, operation: Binary, a: View<'_>, b: View<'_>, out: View<'_>) -> Result<()> {
        let mut settings: Option<[f32; 3]> = None;
        let name = match operation {
            Binary::Add => "add",
            Binary::Sub => "sub",
            Binary::Mul => "mul",
            Binary::Div => "div",
            Binary::Glu => "glu",
            Binary::Swiglu { alpha, beta, limit } => {
                settings = Some([alpha, beta, limit]);
                "swiglu"
            }
            _ => return Err(Error::NoKernel(format!("no CUDA kernel for {operation:?}"))),
        };
        let shape = strided(a.layout, b.layout)?;
        let mut count = out.layout.len();
        let addresses = [address(a)?, address(b)?, address(out)?];
        // Where possible, each thread takes 8 neighbors at a time.
        let grouped = shape.grouped(8).filter(|_| is_aligned(&addresses));
        let mut eight = "";
        if grouped.is_some() {
            (count, eight) = (count / 8, "eight_");
        }
        let [a, b, to] = addresses;
        let shape = grouped.unwrap_or(shape);
        // Only `swiglu` reads the settings.
        let args = args![a, b, to, count as i64, shape, settings.unwrap_or_default()];
        let args = &args[..args.len() - usize::from(settings.is_none())];
        let name = format!("nn_{name}_{eight}{}", suffix(out.dtype));
        unsafe { self.spread("elementwise", &name, count, args) }
    }

    fn unary(&self, operation: Unary, x: View<'_>, out: View<'_>) -> Result<()> {
        let mut count = x.layout.len();
        let (from, to) = (address(x)?, address(out)?);
        let mut name = format!("nn_unary_{}", suffix(x.dtype));
        if count % 8 == 0 && is_aligned(&[from, to]) {
            count /= 8;
            name = format!("nn_unary_eight_{}", suffix(x.dtype));
        }
        let (code, p, q) = unary_code(operation)?;
        let args = args![from, to, count as i64, code, p, q];
        unsafe { self.spread("elementwise", &name, count, args) }
    }

    fn reduce(&self, operation: Reduce, x: View<'_>, dim: usize, out: View<'_>) -> Result<()> {
        // With more values than this for each result, threads work together.
        const SMALL: usize = 256;
        let mut layout = x.layout.clone();
        let (size, step) = (layout.shape.remove(dim), layout.strides.remove(dim) as i64);
        let shape = strided(&layout, out.layout)?;
        let count = out.layout.len();
        // The same numbers as in `reduce.h`.
        let code = match operation {
            Reduce::Sum => 0,
            Reduce::Mean => 1,
            Reduce::Max => 2,
            _ => return Err(Error::NoKernel(format!("no CUDA kernel for {operation:?}"))),
        };
        let (from, to, dtype) = (address(x)?, address(out)?, suffix(x.dtype));
        let length = int(size)?;
        if size <= SMALL || step != 1 {
            let args = args![from, to, count as i64, shape, length, step, code];
            return unsafe {
                if size <= SMALL {
                    self.spread("reduce", &format!("nn_reduce_{dtype}"), count, args)
                } else {
                    let name = format!("nn_reduce_columns_{dtype}");
                    self.each("reduce", &name, count.div_ceil(32), args)
                }
            };
        }
        let args = args![from, to, shape, length, step, code];
        unsafe { self.each("reduce", &format!("nn_reduce_large_{dtype}"), count, args) }
    }

    fn weighted_sum(&self, x: View<'_>, weights: View<'_>, out: View<'_>) -> Result<()> {
        let dim = out.last();
        let (mut count, each) = (out.layout.len(), int(weights.last())?);
        let (from, by, to) = (address(x)?, address(weights)?, address(out)?);
        let mut eight = "";
        if dim.is_multiple_of(8) && is_aligned(&[from, to]) {
            (count, eight) = (count / 8, "eight_");
        }
        let name = format!("nn_weighted_sum_{eight}{}", suffix(x.dtype));
        let args = args![from, by, to, count as i64, each, int(dim)?];
        unsafe { self.spread("reduce", &name, count, args) }
    }

    fn masked_fill(&self, x: View<'_>, mask: View<'_>, value: f32, out: View<'_>) -> Result<()> {
        let count = out.layout.len();
        let name = format!("nn_masked_fill_{}", suffix(x.dtype));
        let shape = strided(x.layout, mask.layout)?;
        let args = args![
            address(x)?,
            address(mask)?,
            address(out)?,
            count as i64,
            shape,
            value
        ];
        unsafe { self.spread("elementwise", &name, count, args) }
    }

    fn round_rows(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        let (rows, dim) = rows(x);
        let name = format!("nn_round_rows_{}", suffix(x.dtype));
        let args = args![address(x)?, address(out)?, int(dim)?];
        unsafe {
            self.context
                .launch("normalize", &name, [rows, 1], BLOCK, args)
        }
    }

    fn round_nvfp4(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        let count = x.layout.len() / 16;
        let name = format!("nn_round_nvfp4_{}", suffix(x.dtype));
        let args = args![address(x)?, address(out)?, count as i64];
        unsafe { self.spread("normalize", &name, count, args) }
    }

    fn softmax(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        let (rows, dim) = rows(x);
        let (from, to) = (address(x)?, address(out)?);
        let (block, eight) = row_block(dim, &[from, to]);
        let name = format!("nn_softmax_{eight}{}", suffix(x.dtype));
        let args = args![from, to, int(dim)?];
        unsafe {
            self.context
                .launch("normalize", &name, [rows, 1], block, args)
        }
    }

    fn normalize(
        &self,
        norm: Norm,
        x: View<'_>,
        weight: Option<View<'_>>,
        bias: Option<View<'_>>,
        eps: f32,
        out: View<'_>,
    ) -> Result<()> {
        let (rows, dim) = rows(x);
        let by = suffix(weight.map_or(x.dtype, |weight| weight.dtype));
        let (from, to) = (address(x)?, address(out)?);
        let weight = weight.map_or(Ok(0), address)?;
        let bias = bias.map_or(Ok(0), address)?;
        let starts = strided(&outer(x), &outer(out))?;
        let (mut block, mut eight) = row_block(dim, &[from, weight, bias, to]);
        if starts.a.iter().any(|stride| stride % 8 != 0) {
            (block, eight) = (BLOCK, "");
        }
        let name = format!("nn_normalize_{eight}{}_{by}", suffix(x.dtype));
        let center = i32::from(norm == Norm::Layer);
        let args = args![from, weight, bias, to, int(dim)?, eps, center, starts];
        unsafe {
            self.context
                .launch("normalize", &name, [rows, 1], block, args)
        }
    }

    fn embedding(&self, ids: View<'_>, weight: View<'_>, out: View<'_>) -> Result<()> {
        let (rows, dim) = (int(weight.shape()[0])?, int(weight.shape()[1])?);
        let kind = match weight.dtype.size() {
            1 => "bytes",
            _ => suffix(weight.dtype),
        };
        let name = format!("nn_embedding_{kind}");
        let args = args![address(ids)?, address(weight)?, address(out)?, rows, dim];
        unsafe { self.each("index", &name, ids.layout.len(), args) }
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
        weight: Weight<'_>,
        bias: Option<View<'_>>,
        out: View<'_>,
    ) -> Result<()> {
        if let Some(quantization) = weight.quantization {
            let weight = codes(weight.values, quantization, x.last())?;
            self.quantized_linear(policy, x, weight, quantization.format, None, out)?;
            return bias.map_or(Ok(()), |bias| self.add_bias(bias, out));
        }
        let weight = weight.values;
        let (count, dim) = rows(x);
        let rows = weight.shape()[0];
        let (from, by, to) = (address(x)?, address(weight)?, address(out)?);
        let aligned = dim.is_multiple_of(8) && from.is_multiple_of(16) && by.is_multiple_of(16);
        let tensor_core =
            aligned && HALVES.contains(&x.dtype) && self.context.has("linear_tensor_core");
        let mut kernels = [
            ("cublaslt", self.blas().is_some()),
            ("tensor_core", tensor_core),
            ("portable", true),
        ];
        // Then only reading the weight counts, and it does that faster than cuBLASLt.
        // Measured on an A40.
        if aligned && HALVES.contains(&x.dtype) && count <= 4 {
            kernels.rotate_right(1);
        }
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
                let name = format!("nn_grouped_linear_{}", suffix(x.dtype));
                let none: Address = 0;
                let bias = bias.map_or(Ok(0), address)?;
                let args = args![from, by, none, to, 1i32, sizes.1, sizes.2, bias, 1i32];
                let blocks = [count, rows.div_ceil(8)];
                unsafe {
                    self.context
                        .launch("grouped_linear", &name, blocks, BLOCK, args)
                }?;
                return Ok(());
            }
        }
        bias.map_or(Ok(()), |bias| self.add_bias(bias, out))
    }

    fn prepare(&self, weight: Weight<'_>, to: View<'_>, to_scales: View<'_>) -> Result<u32> {
        let Some(quantization) = weight.quantization else {
            return Ok(0);
        };
        let format = quantization.format;
        let row_bytes = weight.values.last();
        let mut from = codes(weight.values, quantization, row_bytes * 8 / format.bits())?;
        let fits = self.context.has("quantized_linear_direct")
            && is_aligned(&[from.codes, address(to)?])
            && row_bytes.is_multiple_of(16);
        let Some(scale_kind) = direct(&from, format, DType::BF16).filter(|_| fits) else {
            return Ok(0);
        };
        let has_many = !scale_kind.is_empty();
        let order = if has_many { ORDER_SCALES } else { ORDER_CODES };
        from.order = order as i32;
        let parts = weight.values.layout.len() / 16;
        let name = format!("nn_prepare_codes_{}", format.bits());
        let args = args![from, address(to)?, parts as i64];
        // SAFETY: the arguments match the kernel, and `nn` has made room.
        unsafe { self.spread("quantized_linear", &name, parts, args)? };
        let scales = quantization.scales;
        if !has_many {
            self.copy(scales, to_scales)?;
            return Ok(order);
        }
        let (count, others) = (scales.layout.len(), self.context.allocate(4)?);
        self.context.zero(others.address, 4)?;
        let args = args![from, address(to_scales)?, others.address, count as i64];
        // SAFETY: as above.
        unsafe { self.spread("quantized_linear", "nn_prepare_scales", count, args)? };
        let mut found = [0; 4];
        self.context.read(others.address, &mut found)?;
        let powers = found == [0; 4] && scales.dtype == DType::BF16;
        Ok(if powers { ORDER_POWERS } else { order })
    }

    fn dequantize(&self, weight: Weight<'_>, out: View<'_>) -> Result<()> {
        let Some(quantization) = weight.quantization else {
            return self.copy(weight.values, out);
        };
        let (rows, dim) = rows(out);
        let codes = codes(weight.values, quantization, dim)?;
        self.dequantize_to(address(out)?, out.dtype, codes, quantization.format, rows)
    }

    fn grouped_linear(
        &self,
        policy: KernelPolicy,
        x: View<'_>,
        weight: Weight<'_>,
        bias: Option<View<'_>>,
        groups: View<'_>,
        out: View<'_>,
    ) -> Result<()> {
        if let Some(quantization) = weight.quantization {
            let matrices = weight.values.shape()[0];
            let weight = codes(weight.values, quantization, x.last())?;
            let picks = groups;
            let groups = Some(Groups {
                picks,
                matrices,
                bias,
            });
            return self.quantized_linear(policy, x, weight, quantization.format, groups, out);
        }
        let weight = weight.values;
        let ((_, dim), (count, rows)) = (rows(x), rows(out));
        let matrices = weight.shape()[0];
        let (from, by, to) = (address(x)?, address(weight)?, address(out)?);
        let tensor_core = dim.is_multiple_of(8)
            && matrices <= MOST_GROUPS
            && from.is_multiple_of(16)
            && by.is_multiple_of(16)
            && HALVES.contains(&x.dtype)
            && self.context.has("grouped_linear_tensor_core");
        let mut kernels = [("tensor_core", tensor_core), ("portable", true)];
        // With few rows for each matrix, reading the matrices takes the most
        // time, and the portable kernel does that well.
        if count <= 8 * matrices {
            kernels.reverse();
        }
        let kernel = self.choose("grouped_linear", x.dtype, policy, &kernels)?;
        if kernel == "tensor_core" {
            // More rows in each block save reading, if there are that many.
            let size = if count > 32 * matrices { 64 } else { 32 };
            let parts = self.group_parts(groups, count, matrices, size)?;
            let shape = GroupedShape::new(x, out, bias, 0)?;
            let (size, dtype) = (parts.size, suffix(x.dtype));
            let name = format!("nn_grouped_linear_tensor_core_{size}_{dtype}");
            let args = args![
                from,
                by,
                parts.parts.address,
                parts.order.address,
                to,
                shape
            ];
            // Four stages with a tile of values
            let block = grouped_block(size, 4 * COLUMNS * 32 * 2);
            let blocks = [parts.count, rows.div_ceil(COLUMNS)];
            let module = "grouped_linear_tensor_core";
            return unsafe { self.context.launch(module, &name, blocks, block, args) };
        }
        let name = format!("nn_grouped_linear_{}", suffix(x.dtype));
        let blocks = [count, rows.div_ceil(8)];
        let shape = GroupedShape::new(x, out, bias, 0)?;
        let args = args![
            from,
            by,
            address(groups)?,
            to,
            int(matrices)?,
            shape.rows,
            shape.dim,
            shape.bias,
            shape.each,
        ];
        unsafe {
            self.context
                .launch("grouped_linear", &name, blocks, BLOCK, args)
        }
    }

    fn rope(
        &self,
        x: View<'_>,
        positions: View<'_>,
        frequencies: View<'_>,
        interleaved: bool,
        out: View<'_>,
    ) -> Result<()> {
        let mut count = x.layout.len() / 2;
        let mut name = format!("nn_rope_{}", suffix(x.dtype));
        let (from, to) = (address(x)?, address(out)?);
        let stride = |i: usize| x.layout.strides[i] as i64;
        let directions = frequencies.shape()[0];
        let is_flat = directions == 1;
        let mut shape = RopeShape {
            strides: [stride(0), stride(1), stride(2)],
            positions: if is_flat {
                int(positions.shape()[0])?
            } else {
                1
            },
            heads: int(x.shape()[1])?,
            length: int(x.shape()[2])?,
            half: int(x.last() / 2)?,
            pairs: int(frequencies.last())?,
            interleaved: interleaved.into(),
            directions: int(directions)?,
            unused: 0,
        };
        let is_simple = is_flat && !interleaved && shape.pairs == shape.half && shape.half % 8 == 0;
        let is_multiple = shape.strides.iter().all(|stride| stride % 8 == 0);
        if is_simple && is_multiple && is_aligned(&[from, to]) {
            count /= 8;
            shape.half /= 8;
            name = format!("nn_rope_eight_{}", suffix(x.dtype));
        }
        let args = args![
            from,
            address(positions)?,
            address(frequencies)?,
            to,
            count as i64,
            shape,
        ];
        unsafe { self.spread("rope", &name, count, args) }
    }

    fn attention(&self, policy: KernelPolicy, inputs: Attention<'_>, out: View<'_>) -> Result<()> {
        let [query, key, value] = [inputs.query, inputs.key, inputs.value];
        let (dim, value_dim) = (query.last(), value.last());
        let [batch, heads, length] = [0, 1, 2].map(|i| query.shape()[i]);
        let (rows, dtype) = (batch * heads * length, suffix(query.dtype));
        let or_null = |view: Option<View<'_>>| view.map_or(Ok(0), address);
        let memory = AttentionMemory {
            query: address(query)?,
            key: address(key)?,
            value: address(value)?,
            out: address(out)?,
            mask: or_null(inputs.mask)?,
            sink: or_null(inputs.sink)?,
            bias: or_null(inputs.bias)?,
            chosen: or_null(inputs.chosen.map(|(chosen, _)| chosen))?,
            pages: or_null(inputs.pages.map(|pages| pages.table))?,
            sequences: or_null(inputs.pages.map(|pages| pages.sequences))?,
        };
        let stride =
            |view: Option<View<'_>>, i: usize| view.map_or(0, |view| view.layout.strides[i] as i64);
        let three = |view| [0, 1, 2].map(|i| stride(view, i));
        let paged = |size: fn(Pages<'_>) -> usize| int(inputs.pages.map_or(0, size));
        let mut shape = AttentionShape {
            mask: [0, 1].map(|i| stride(inputs.mask, i)),
            key: three(Some(key)),
            value: three(Some(value)),
            sink: three(inputs.sink),
            rows: rows as i64,
            heads: int(heads)?,
            key_heads: int(key.shape()[1])?,
            length: int(length)?,
            key_length: int(key.shape()[2])?,
            dim: int(dim)?,
            value_dim: int(value_dim)?,
            causal: i32::from(inputs.causal) + i32::from(inputs.causal && inputs.only_past),
            window: int(inputs.window.unwrap_or(0))?,
            scale: inputs.scale,
            limit: inputs.limit.unwrap_or(0.0),
            distances: int(inputs.bias.map_or(0, |bias| bias.last()))?,
            blocks: int(inputs.chosen.map_or(0, |(chosen, _)| chosen.last()))?,
            block_size: int(inputs.chosen.map_or(1, |(_, size)| size))?,
            page_length: paged(|pages| pages.page_length)?,
            page_columns: paged(|pages| pages.table.last())?,
            sequence_count: paged(|pages| pages.sequences.shape()[0])?,
            shared: 1,
            tile: 1,
            tile_column: 0,
        };
        let sizes = |tile: &&(usize, usize, _, _)| (tile.0, tile.1) == (dim, value_dim);
        let tile = FLASH.iter().find(sizes);
        let steps = |view: View<'_>| view.layout.strides[..3].iter().all(|s| s % 8 == 0);
        let flash = tile.is_some()
            && HALVES.contains(&query.dtype)
            // The kernel looks for the largest score before it scales them.
            && inputs.scale >= 1e-6
            && [memory.query, memory.key, memory.value].iter().all(|a| a % 16 == 0)
            && steps(key)
            && steps(value)
            && self.context.has("attention_flash");
        let portable = dim.max(value_dim) <= LARGEST_HEAD;
        let kernels = [("flash", flash), ("portable", portable)];
        let kernel = self.choose("attention", query.dtype, policy, &kernels)?;
        let paging = inputs.pages.map_or("", |_| "paged_");
        let Some(&(_, _, tile_rows, tile_keys)) = tile.filter(|_| kernel == "flash") else {
            let name = format!("nn_attention_{paging}{dtype}");
            let (blocks, args) = ([rows, 1], args![memory, shape]);
            let block = Block::new(128);
            return unsafe { self.context.launch("attention", &name, blocks, block, args) };
        };
        // Heads that share their keys can also share a block, which then reads the keys
        // once for all of them. Each head gets fewer positions of the block. That is a
        // loss only if they don't fill its rows, so take what needs the fewest blocks.
        let same = heads / key.shape()[1];
        let split = |shared: usize| {
            let size = (tile_rows / shared).ilog2();
            let tiles = match inputs.pages {
                Some(pages) => pages.tiles[size as usize],
                None => length.div_ceil(1 << size),
            };
            (batch * heads / shared * tiles, shared, size)
        };
        let choices = (1..=same.min(tile_rows)).filter(|&shared| same.is_multiple_of(shared));
        let (blocks, shared, size) = choices
            .map(split)
            .min_by_key(|&(blocks, shared, _)| (blocks, std::cmp::Reverse(shared)))
            .unwrap_or_else(|| split(1));
        shape.shared = int(shared)?;
        shape.tile = 1 << size;
        // The first column has tiles of 1, and those from 2 on start at the fifth.
        shape.tile_column = if size == 0 { 0 } else { 3 + size as i32 };
        // The most keys that a block has to look at
        let keys = inputs.pages.map_or(key.shape()[2], |pages| pages.longest);
        let keys = inputs.window.map_or(keys, |window| {
            keys.min(window.saturating_add(tile_rows + tile_keys))
        });
        let parts = self.parts(blocks, keys);
        let part_keys = keys.div_ceil(parts).next_multiple_of(tile_keys);
        let (sums, stats) = match parts {
            1 => (None, None),
            _ => (
                Some(self.context.allocate(parts * rows * value_dim * 4)?),
                Some(self.context.allocate(parts * rows * 8)?),
            ),
        };
        let place = |memory: &Option<Memory>| memory.as_ref().map_or(0, |m| m.address);
        let (sums, stats) = (place(&sums), place(&stats));
        let name = format!("nn_attention_flash_{paging}{dtype}_{dim}_{value_dim}");
        let args = args![memory, shape, sums, stats, int(part_keys)?];
        // The kernel fills up both sizes.
        let [depth, width] = [dim, value_dim].map(|size| size.next_multiple_of(16));
        let block = Block {
            threads: 128,
            shared: ((tile_rows * depth + tile_keys * (depth + width)) * 2) as u32,
        };
        let module = "attention_flash";
        unsafe {
            self.context
                .launch(module, &name, [blocks, parts], block, args)?;
            if parts > 1 {
                let name = format!("nn_attention_flash_join_{dtype}");
                let args = args![memory, shape, sums, stats, int(parts)?];
                let block = Block::new(64);
                self.context.launch(module, &name, [rows, 1], block, args)?;
            }
        }
        Ok(())
    }

    fn causal_conv1d(
        &self,
        x: View<'_>,
        weight: View<'_>,
        state: View<'_>,
        pages: Pages<'_>,
        silu: bool,
        out: View<'_>,
    ) -> Result<()> {
        let (size, channels, dtype) = (weight.shape()[0], weight.last(), suffix(x.dtype));
        let sequences = pages.sequences.shape()[0];
        let table = address(pages.sequences)?;
        let (from, by) = (address(x)?, address(weight)?);
        let (kept, to) = (address(state)?, address(out)?);
        let step = x.layout.strides[0];
        let (mut block, mut eight) = row_block(channels, &[from, by, kept, to]);
        if step % 8 != 0 {
            (block, eight) = (BLOCK, "");
        }
        const MODULE: &str = "causal_conv1d";
        let (step, rows) = (step as i64, x.shape()[0]);
        // The kernels for 8 channels at a time have enough blocks for all channels.
        let across = match eight {
            "" => 1,
            _ => (channels / 8).div_ceil(block.threads as usize),
        };
        let (size, channels) = (int(size)?, int(channels)?);
        // SAFETY: the arguments match the kernels, and `nn` has checked the shapes.
        unsafe {
            if !eight.is_empty() && rows <= 2 * sequences {
                let name = format!("nn_causal_conv1d_all_{dtype}");
                let args = args![
                    from,
                    step,
                    by,
                    kept,
                    table,
                    to,
                    size,
                    channels,
                    i32::from(silu)
                ];
                let grid = [sequences, across];
                return self.context.launch(MODULE, &name, grid, block, args);
            }
            let name = format!("nn_causal_conv1d_{eight}{dtype}");
            let count = int(sequences)?;
            let args = args![
                from,
                step,
                by,
                kept,
                table,
                to,
                count,
                size,
                channels,
                i32::from(silu)
            ];
            let grid = [rows, across];
            self.context.launch(MODULE, &name, grid, block, args)?;
            if size == 1 {
                return Ok(());
            }
            let name = format!("nn_causal_conv1d_keep_{eight}{dtype}");
            let args = args![from, step, kept, table, size, channels];
            let grid = [sequences, across];
            self.context.launch(MODULE, &name, grid, block, args)
        }
    }

    fn linear_attention(
        &self,
        policy: KernelPolicy,
        inputs: LinearAttention<'_>,
        out: View<'_>,
    ) -> Result<()> {
        let operation = match inputs.rule {
            Rule::GatedDelta => "gated_delta",
            Rule::SelectiveScan => "selective_scan",
            Rule::SelectiveScanEach => "selective_scan_each",
        };
        let is_each = inputs.rule == Rule::SelectiveScanEach;
        let [query, key, value] = [inputs.query, inputs.key, inputs.value];
        let (dim, value_dim) = (key.last(), value.last());
        let memory = TableMemory {
            query: address(query)?,
            key: address(key)?,
            value: address(value)?,
            decay: address(inputs.decay)?,
            rate: address(inputs.rate)?,
            state: address(inputs.state)?,
            out: address(out)?,
            sequences: address(inputs.pages.sequences)?,
        };
        let sequences = inputs.pages.sequences.shape()[0];
        let steps = |view: View<'_>| [0, 1].map(|i| view.layout.strides[i] as i64);
        let shape = TableShape {
            query: steps(query),
            key: steps(key),
            value: steps(value),
            heads: int(value.shape()[1])?,
            key_heads: int(key.shape()[1])?,
            key_dim: int(dim)?,
            value_dim: int(value_dim)?,
        };
        // Whether everything can be read 8 values at a time
        let mut steps = shape.query.iter().chain(&shape.key);
        let is_even = is_aligned(&[memory.query, memory.key]) && steps.all(|step| step % 8 == 0);
        let can_split = dim <= 256 && dim % 32 == 0 && is_even && !is_each;
        let largest = if is_each { LARGEST_EACH } else { LARGEST_KEY };
        let kernels = [("split", can_split), ("portable", dim <= largest)];
        let kernel = self.choose(operation, query.dtype, policy, &kernels)?;
        let (block, split) = match kernel {
            "split" => (Block::new(dim as u32), "split_"),
            _ => (Block::new(32), ""),
        };
        let (dtype, state) = (suffix(query.dtype), suffix(inputs.state.dtype));
        // Whether there is a decay for each value of a key
        let fades_each = inputs.decay.shape().len() == 3;
        let each = if fades_each { "each_" } else { "" };
        let name = format!("nn_{operation}_{each}{split}{dtype}_{state}");
        let heads = value.shape()[1];
        let blocks = match inputs.rule {
            Rule::SelectiveScanEach => heads.div_ceil(32), // one thread for each head
            _ => heads * value_dim.div_ceil(32),
        };
        let grid = [sequences * blocks, 1];
        let args = args![memory, shape];
        unsafe {
            self.context
                .launch("linear_attention", &name, grid, block, args)
        }
    }

    fn argmax(&self, x: View<'_>, out: View<'_>) -> Result<()> {
        self.largest(x, 0, out, 1)
    }

    fn top_k(&self, x: View<'_>, values: View<'_>, indices: View<'_>) -> Result<()> {
        self.largest(x, address(values)?, indices, values.last())
    }

    fn prefers_sort(&self, rows: usize, size: usize, count: usize) -> bool {
        // `top_k` reads each row once for every result. A few rows don't fill the GPU,
        // so it wastes the most time there. Measured on an RTX A6000.
        let most = if size < 16_384 { 48 } else { 4 + rows / 2 };
        count > most.min(48)
    }

    fn argsort(&self, x: View<'_>, descending: bool, out: View<'_>) -> Result<()> {
        self.sort(x, descending, address(out)?)
    }

    fn joined(&self, operation: Joined<'_>) -> Result<bool> {
        const MODULE: &str = "joined";
        // SAFETY, for all: the arguments match the kernels, and `nn` has checked the shapes.
        match operation {
            Joined::AddNormalize {
                a,
                b,
                weight,
                eps,
                sum,
                out,
            } => {
                let (rows, dim) = rows(a);
                let (from, other, by) = (address(a)?, address(b)?, address(weight)?);
                let (total, to) = (address(sum)?, address(out)?);
                let (block, eight) = row_block(dim, &[from, other, by, total, to]);
                if eight.is_empty() {
                    return Ok(false);
                }
                let types = [suffix(a.dtype), suffix(weight.dtype)].join("_");
                let name = format!("nn_add_normalize_{types}");
                let args = args![from, other, by, total, to, int(dim)?, eps];
                unsafe { self.context.launch(MODULE, &name, [rows, 1], block, args) }?;
            }
            Joined::GatedNormalize {
                x,
                gate,
                weight,
                eps,
                out,
            } => {
                let (rows, dim) = rows(x);
                let (from, other, by) = (address(x)?, address(gate)?, address(weight)?);
                let to = address(out)?;
                let (block, eight) = row_block(dim, &[from, other, by, to]);
                let starts = strided(&outer(x), &outer(gate))?;
                let mut strides = starts.a.iter().chain(&starts.b);
                if eight.is_empty() || strides.any(|stride| stride % 8 != 0) {
                    return Ok(false);
                }
                let types = [suffix(x.dtype), suffix(weight.dtype)].join("_");
                let name = format!("nn_gated_normalize_{types}");
                let args = args![from, other, by, to, int(dim)?, eps, starts];
                unsafe { self.context.launch(MODULE, &name, [rows, 1], block, args) }?;
            }
            Joined::AddGated { x, y, gate, out } => {
                let (from, other, by) = (address(x)?, address(y)?, address(gate)?);
                let (dim, to) = (x.last(), address(out)?);
                if !dim.is_multiple_of(8) || !is_aligned(&[from, other, to]) {
                    return Ok(false);
                }
                let count = x.layout.len() / 8;
                let name = format!("nn_add_gated_{}", suffix(x.dtype));
                let args = args![from, other, by, to, count as i64, int(dim)?];
                unsafe { self.spread(MODULE, &name, count, args) }?;
            }
            Joined::Rates {
                learn,
                forget,
                bias,
                scale,
                decay,
                rate,
            } => {
                let count = learn.layout.len();
                let name = format!("nn_rates_{}", suffix(learn.dtype));
                let args = args![
                    address(learn)?,
                    address(forget)?,
                    address(bias)?,
                    address(scale)?,
                    address(decay)?,
                    address(rate)?,
                    count as i64,
                    int(learn.last())?,
                    learn.layout.strides[0] as i64,
                    forget.layout.strides[0] as i64,
                ];
                unsafe { self.spread(MODULE, &name, count, args) }?;
            }
            Joined::TopShares {
                x,
                shares,
                positions,
            } => {
                let (rows, dim) = rows(x);
                if dim > FEW_VALUES {
                    return Ok(false);
                }
                let name = format!("nn_top_k_softmax_{}", suffix(x.dtype));
                let args = args![
                    address(x)?,
                    address(shares)?,
                    address(positions)?,
                    int(dim)?,
                    int(shares.last())?,
                ];
                let grid = [rows, 1];
                unsafe {
                    self.context
                        .launch("select", &name, grid, few_block(dim), args)
                }?;
            }
            Joined::StoreHeads(heads) => return self.store_heads(heads),
            _ => return Ok(false),
        }
        Ok(true)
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

        let grouped = s.grouped(4).unwrap();
        assert_eq!(grouped.shape, [1, 1, 1, 3, 2, 1]);
        let strides = ([0, 0, 0, 1, 3, 1], [0, 0, 0, 2, 1, 1]);
        assert_eq!((grouped.a, grouped.b), strides);
        assert!(s.grouped(8).is_none() && s.grouped(1).is_none());
    }
}
