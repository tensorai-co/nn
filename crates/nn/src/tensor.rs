use std::{fmt, ops::Range};

use nn_core::{Buffer, DType, Element, Error, Layout, Result, View};

use crate::Device;

/// Values of one type in a grid of any number of dimensions.
///
/// Cloning is cheap, and clones share memory. So do the results of
/// [`reshape`](Self::reshape), [`transpose`](Self::transpose) and
/// [`slice`](Self::slice) where possible. Only
/// [`copy_from`](Self::copy_from) changes memory that already exists.
#[derive(Clone)]
pub struct Tensor {
    buffer: Buffer,
    dtype: DType,
    layout: Layout,
    device: Device,
}

impl Tensor {
    /// Copies values to a device.
    ///
    /// ```
    /// # fn main() -> nn::Result<()> {
    /// let x = nn::Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], [2, 2], &nn::Device::cpu())?;
    /// assert_eq!(x.transpose(0, 1)?.to_vec::<f32>()?, [1.0, 3.0, 2.0, 4.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_slice<T: Element>(
        values: &[T],
        shape: impl Into<Vec<usize>>,
        device: &Device,
    ) -> Result<Self> {
        Self::from_bytes(&T::to_bytes(values), T::DTYPE, shape, device)
    }

    /// Copies raw little-endian bytes to a device.
    pub fn from_bytes(
        bytes: &[u8],
        dtype: DType,
        shape: impl Into<Vec<usize>>,
        device: &Device,
    ) -> Result<Self> {
        let shape = shape.into();
        let expected = byte_len(&shape, dtype)?;
        if expected != bytes.len() {
            return Err(Error::Shape(format!(
                "{shape:?} of {dtype} needs {expected} bytes, got {}",
                bytes.len()
            )));
        }
        let tensor = Self::uninitialized(shape, dtype, device)?;
        if !bytes.is_empty() {
            device.backend().write(&tensor.buffer, bytes)?;
        }
        Ok(tensor)
    }

    /// A tensor filled with zeros.
    pub fn zeros(shape: impl Into<Vec<usize>>, dtype: DType, device: &Device) -> Result<Self> {
        let shape = shape.into();
        let bytes = vec![0; byte_len(&shape, dtype)?];
        Self::from_bytes(&bytes, dtype, shape, device)
    }

    pub(crate) fn uninitialized(shape: Vec<usize>, dtype: DType, device: &Device) -> Result<Self> {
        let bytes = byte_len(&shape, dtype)?;
        Ok(Self {
            buffer: device.backend().allocate(bytes)?,
            dtype,
            layout: Layout::contiguous(shape),
            device: device.clone(),
        })
    }

    /// Size of each dimension.
    pub fn shape(&self) -> &[usize] {
        &self.layout.shape
    }

    /// The type of the values.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Where the values are.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// How many values there are.
    pub fn len(&self) -> usize {
        self.layout.len()
    }

    /// Whether there are no values.
    pub fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    /// Copies the values out. This waits for the device.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        if T::DTYPE != self.dtype {
            return Err(Error::Shape(format!(
                "tensor holds {}, not {}; use `cast` first",
                self.dtype,
                T::DTYPE
            )));
        }
        Ok(T::from_bytes(&self.to_bytes()?))
    }

    /// Copies the raw bytes out. This waits for the device.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let packed = self.contiguous()?;
        let mut bytes = vec![0; packed.len() * packed.dtype.size()];
        if !bytes.is_empty() {
            let offset = packed.layout.offset * packed.dtype.size();
            self.device
                .backend()
                .read(&packed.buffer, offset, &mut bytes)?;
        }
        Ok(bytes)
    }

    /// The same values on another device.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        if self.device == *device {
            return Ok(self.on(device));
        }
        Self::from_bytes(&self.to_bytes()?, self.dtype, self.shape(), device)
    }

    /// The same values as another type. Floats become integers by dropping
    /// the fraction. A value becomes `true` unless it is 0.
    pub fn cast(&self, dtype: DType) -> Result<Self> {
        if dtype == self.dtype {
            return Ok(self.clone());
        }
        self.copy_to_new(dtype)
    }

    /// The same values in another shape.
    pub fn reshape(&self, shape: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = shape.into();
        if count(&shape) != Some(self.len()) {
            return Err(Error::Shape(format!(
                "cannot reshape {:?} to {shape:?}",
                self.shape()
            )));
        }
        let mut tensor = self.contiguous()?;
        let offset = tensor.layout.offset;
        tensor.layout = Layout {
            offset,
            ..Layout::contiguous(shape)
        };
        Ok(tensor)
    }

    /// Swaps two dimensions.
    pub fn transpose(&self, a: usize, b: usize) -> Result<Self> {
        self.check_dim(a)?;
        self.check_dim(b)?;
        let mut tensor = self.clone();
        tensor.layout.shape.swap(a, b);
        tensor.layout.strides.swap(a, b);
        Ok(tensor)
    }

    /// Part of one dimension.
    pub fn slice(&self, dim: usize, range: Range<usize>) -> Result<Self> {
        self.check_dim(dim)?;
        if range.start > range.end || range.end > self.shape()[dim] {
            return Err(Error::Index(format!(
                "{range:?} is outside dimension {dim} of {:?}",
                self.shape()
            )));
        }
        let mut tensor = self.clone();
        tensor.layout.offset += range.start * self.layout.strides[dim];
        tensor.layout.shape[dim] = range.len();
        Ok(tensor)
    }

    /// Overwrites this tensor's values, converting the type if needed.
    ///
    /// Every tensor that shares this memory sees the change. This is how a
    /// cache can grow without being copied:
    ///
    /// ```
    /// # use nn::{DType, Device, Tensor};
    /// # fn main() -> nn::Result<()> {
    /// let device = Device::cpu();
    /// let cache = Tensor::zeros([4, 2], DType::F32, &device)?;
    /// let new = Tensor::from_slice(&[1.0, 2.0], [1, 2], &device)?;
    /// cache.slice(0, 1..2)?.copy_from(&new)?;
    /// assert_eq!(cache.to_vec::<f32>()?, [0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn copy_from(&self, source: &Self) -> Result<()> {
        self.check_device(source)?;
        if self.shape() != source.shape() {
            return Err(Error::Shape(format!(
                "cannot copy {:?} into {:?}",
                source.shape(),
                self.shape()
            )));
        }
        if self.is_empty() {
            return Ok(());
        }
        // The two may share memory, so go through a copy.
        let source = source.copy_to_new(source.dtype)?;
        self.device.backend().copy(source.view(), self.view())
    }

    fn copy_to_new(&self, dtype: DType) -> Result<Self> {
        let tensor = Self::uninitialized(self.shape().into(), dtype, &self.device)?;
        if !self.is_empty() {
            self.device.backend().copy(self.view(), tensor.view())?;
        }
        Ok(tensor)
    }

    pub(crate) fn strides(&self) -> &[usize] {
        &self.layout.strides
    }

    /// The same values, packed in order. Copies only if needed.
    pub(crate) fn contiguous(&self) -> Result<Self> {
        if self.layout.is_contiguous() {
            // Dimensions of size 1 may have any stride.
            let mut tensor = self.clone();
            tensor.layout.strides = Layout::contiguous(self.shape()).strides;
            return Ok(tensor);
        }
        self.copy_to_new(self.dtype)
    }

    /// Repeats dimensions of size 1 to fill `shape`, without copying.
    pub(crate) fn expand(&self, shape: &[usize]) -> Result<Self> {
        let mismatch = || {
            Error::Shape(format!(
                "cannot expand {:?} to {shape:?}",
                self.layout.shape
            ))
        };
        let missing = shape
            .len()
            .checked_sub(self.shape().len())
            .ok_or_else(mismatch)?;
        let mut strides = vec![0; shape.len()];
        for (i, (&size, &stride)) in self.shape().iter().zip(&self.layout.strides).enumerate() {
            if size == shape[missing + i] {
                strides[missing + i] = stride;
            } else if size != 1 {
                return Err(mismatch());
            }
        }
        let mut tensor = self.clone();
        tensor.layout.shape = shape.into();
        tensor.layout.strides = strides;
        Ok(tensor)
    }

    /// This tensor with the kernel policy of `device`.
    fn on(&self, device: &Device) -> Self {
        Self {
            device: device.clone(),
            ..self.clone()
        }
    }

    pub(crate) fn view(&self) -> View<'_> {
        View {
            buffer: &self.buffer,
            dtype: self.dtype,
            layout: &self.layout,
        }
    }

    pub(crate) fn check_device(&self, other: &Self) -> Result<()> {
        if self.device == other.device {
            return Ok(());
        }
        Err(Error::DeviceMismatch(format!(
            "tensors are on {} and {}; use `to_device` first",
            self.device, other.device
        )))
    }

    fn check_dim(&self, dim: usize) -> Result<()> {
        if dim < self.shape().len() {
            return Ok(());
        }
        Err(Error::Index(format!(
            "{:?} has no dimension {dim}",
            self.shape()
        )))
    }
}

/// The product, unless it is too large.
fn count(shape: &[usize]) -> Option<usize> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape
        .iter()
        .try_fold(1usize, |n, &size| n.checked_mul(size))
}

fn byte_len(shape: &[usize], dtype: DType) -> Result<usize> {
    count(shape)
        .and_then(|n| n.checked_mul(dtype.size()))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| Error::Shape(format!("{shape:?} is too large")))
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Tensor({:?}, {}, {})",
            self.shape(),
            self.dtype,
            self.device
        )
    }
}
