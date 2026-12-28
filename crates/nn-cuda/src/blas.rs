//! NVIDIA's cuBLASLt library for matrix products, if it is installed.

use std::{
    collections::HashMap,
    env,
    ffi::{c_float, c_int, c_void},
    path::PathBuf,
    ptr,
    sync::{Arc, Mutex, PoisonError},
};

use libloading::Library;
use nn_core::{DType, Error, Result};

use crate::{
    context::Context,
    driver::{Address, Handle},
};

// Values from NVIDIA's `cublasLt.h`, `cublas_api.h` and `library_types.h`.
const COMPUTE_F32: c_int = 68;
const TYPE_F32: c_int = 0;
const TYPE_F16: c_int = 2;
const TYPE_BF16: c_int = 14;
const TRANSPOSE_A: c_int = 3;
const TRANSPOSE: c_int = 1;
const MAX_WORKSPACE: c_int = 1;

const WORKSPACE_LIMIT: usize = 32 << 20;

/// `cublasLtMatmulHeuristicResult_t`
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Heuristic {
    algorithm: [u64; 8],
    workspace: usize,
    state: c_int,
    waves: c_float,
    reserved: [c_int; 4],
}

type Create = unsafe extern "C" fn(*mut Handle) -> c_int;
type SetAttribute = unsafe extern "C" fn(Handle, c_int, *const c_void, usize) -> c_int;

struct Functions {
    create: Create,
    matmul_create: unsafe extern "C" fn(*mut Handle, c_int, c_int) -> c_int,
    matmul_set: SetAttribute,
    layout_create: unsafe extern "C" fn(*mut Handle, c_int, u64, u64, i64) -> c_int,
    preference_create: Create,
    preference_set: SetAttribute,
    heuristic: unsafe extern "C" fn(
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        c_int,
        *mut Heuristic,
        *mut c_int,
    ) -> c_int,
    matmul: unsafe extern "C" fn(
        Handle,
        Handle,
        *const c_void,
        *const c_void,
        Handle,
        *const c_void,
        Handle,
        *const c_void,
        *const c_void,
        Handle,
        *mut c_void,
        Handle,
        *const [u64; 8],
        *mut c_void,
        usize,
        Handle,
    ) -> c_int,
    _library: Library,
}

/// The size and type of a product.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Product {
    pub count: usize,
    pub rows: usize,
    pub dim: usize,
    pub dtype: DType,
}

/// Everything the library needs to repeat a product.
#[derive(Clone, Copy)]
struct Plan {
    matmul: Handle,
    x: Handle,
    weight: Handle,
    out: Handle,
    choice: Heuristic,
}

pub struct Blas {
    functions: Functions,
    handle: Handle,
    plans: Mutex<HashMap<Product, Plan>>,
}

// SAFETY: NVIDIA documents the library handle as safe to share. Plans do not
// change once made, and the map is behind a lock.
unsafe impl Send for Blas {}
// SAFETY: as above.
unsafe impl Sync for Blas {}

fn check(call: &str, code: c_int) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    Err(Error::Driver(format!("{call} failed with code {code}")))
}

impl Blas {
    /// Opens the library, or returns `None` if there is none.
    pub fn open(context: &Context) -> Option<Self> {
        let functions = places().into_iter().find_map(|path| {
            // SAFETY: this is NVIDIA's library, which is safe to load.
            let library = unsafe { Library::new(path) }.ok()?;
            Functions::load(library).ok()
        })?;
        context.enter().ok()?;
        let mut handle = ptr::null_mut();
        // SAFETY: a context is current and the pointer is valid.
        check("cublasLtCreate", unsafe { (functions.create)(&mut handle) }).ok()?;
        Some(Self {
            functions,
            handle,
            plans: Mutex::default(),
        })
    }

    /// Queues `out = x * transpose(weight)`.
    ///
    /// # Safety
    ///
    /// The addresses must hold packed values of the given sizes.
    pub unsafe fn multiply(
        &self,
        context: &Arc<Context>,
        product: Product,
        x: Address,
        weight: Address,
        out: Address,
    ) -> Result<()> {
        context.enter()?;
        let plan = self.plan(product)?;
        let workspace = context.allocate(plan.choice.workspace)?;
        let (one, zero) = (1.0f32, 0.0f32);
        // SAFETY: the plan matches the sizes, and the caller vouches for the
        // addresses. The workspace stays valid while queued work uses it.
        let code = unsafe {
            (self.functions.matmul)(
                self.handle,
                plan.matmul,
                ptr::from_ref(&one).cast(),
                weight as *const c_void,
                plan.weight,
                x as *const c_void,
                plan.x,
                ptr::from_ref(&zero).cast(),
                out as *const c_void,
                plan.out,
                out as *mut c_void,
                plan.out,
                &plan.choice.algorithm,
                workspace.address as *mut c_void,
                plan.choice.workspace,
                context.stream(),
            )
        };
        check("cublasLtMatmul", code)
    }

    /// The library stores columns together and we store rows together. So it
    /// sees each matrix transposed, and computes `transpose(weight) * x`.
    fn plan(&self, product: Product) -> Result<Plan> {
        let mut plans = self.plans.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(&plan) = plans.get(&product) {
            return Ok(plan);
        }
        let dtype = match product.dtype {
            DType::F32 => TYPE_F32,
            DType::F16 => TYPE_F16,
            _ => TYPE_BF16,
        };
        let f = &self.functions;
        let layout = |rows: usize, columns: usize| {
            let mut layout = ptr::null_mut();
            // SAFETY: the pointer is valid for the call.
            let code = unsafe {
                (f.layout_create)(&mut layout, dtype, rows as u64, columns as u64, rows as i64)
            };
            check("cublasLtMatrixLayoutCreate", code).map(|()| layout)
        };
        let mut plan = Plan {
            matmul: ptr::null_mut(),
            x: layout(product.dim, product.count)?,
            weight: layout(product.dim, product.rows)?,
            out: layout(product.rows, product.count)?,
            choice: Heuristic::default(),
        };
        let (mut preference, mut found) = (ptr::null_mut(), 0);
        // SAFETY: every pointer is valid for its call, and each attribute is
        // passed with its own size.
        unsafe {
            let code = (f.matmul_create)(&mut plan.matmul, COMPUTE_F32, TYPE_F32);
            check("cublasLtMatmulDescCreate", code)?;
            let value = ptr::from_ref(&TRANSPOSE).cast();
            let code = (f.matmul_set)(plan.matmul, TRANSPOSE_A, value, size_of::<c_int>());
            check("cublasLtMatmulDescSetAttribute", code)?;
            let code = (f.preference_create)(&mut preference);
            check("cublasLtMatmulPreferenceCreate", code)?;
            let value = ptr::from_ref(&WORKSPACE_LIMIT).cast();
            let code = (f.preference_set)(preference, MAX_WORKSPACE, value, size_of::<usize>());
            check("cublasLtMatmulPreferenceSetAttribute", code)?;
            let code = (f.heuristic)(
                self.handle,
                plan.matmul,
                plan.weight,
                plan.x,
                plan.out,
                plan.out,
                preference,
                1,
                &mut plan.choice,
                &mut found,
            );
            check("cublasLtMatmulAlgoGetHeuristic", code)?;
        }
        if found == 0 {
            return Err(Error::NoKernel("cuBLASLt has no fitting kernel".into()));
        }
        plans.insert(product, plan);
        Ok(plan)
    }
}

impl Functions {
    fn load(library: Library) -> Result<Self, libloading::Error> {
        // SAFETY: the types match NVIDIA's `cublasLt.h`.
        unsafe {
            Ok(Self {
                create: *library.get(b"cublasLtCreate")?,
                matmul_create: *library.get(b"cublasLtMatmulDescCreate")?,
                matmul_set: *library.get(b"cublasLtMatmulDescSetAttribute")?,
                layout_create: *library.get(b"cublasLtMatrixLayoutCreate")?,
                preference_create: *library.get(b"cublasLtMatmulPreferenceCreate")?,
                preference_set: *library.get(b"cublasLtMatmulPreferenceSetAttribute")?,
                heuristic: *library.get(b"cublasLtMatmulAlgoGetHeuristic")?,
                matmul: *library.get(b"cublasLtMatmul")?,
                _library: library,
            })
        }
    }
}

/// Where the library may be: next to the program, where the system looks, or
/// in an installed toolkit.
fn places() -> Vec<PathBuf> {
    let (name, folder) = if cfg!(windows) {
        ("cublasLt64_13.dll", "bin/x64")
    } else {
        ("libcublasLt.so.13", "lib64")
    };
    let beside = env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.join(name)))
        .filter(|path| path.is_file());
    let homes = ["CUDA_PATH", "CUDA_HOME"]
        .into_iter()
        .filter_map(env::var_os)
        .map(PathBuf::from)
        .chain([PathBuf::from("/usr/local/cuda")])
        .map(|home| home.join(folder).join(name));
    beside
        .into_iter()
        .chain([PathBuf::from(name)])
        .chain(homes)
        .collect()
}
