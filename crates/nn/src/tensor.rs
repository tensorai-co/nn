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

fn check_type<T: Element>(dtype: DType) -> Result<()> {
    if T::DTYPE == dtype {
        return Ok(());
    }
    Err(Error::Shape(format!(
        "tensor holds {dtype}, not {}; use `cast` first",
        T::DTYPE
    )))
}

/// Values on their way from a device. See [`Tensor::start_read`].
pub struct Reading {
    bytes: Box<dyn nn_core::Reading>,
    dtype: DType,
}

impl Reading {
    /// Whether the values are here. This does not wait.
    pub fn is_done(&self) -> Result<bool> {
        self.bytes.is_done()
    }

    /// Waits for the values, and for the work that was queued before them.
    pub fn wait<T: Element>(&self) -> Result<Vec<T>> {
        check_type::<T>(self.dtype)?;
        Ok(T::from_bytes(&self.bytes.wait()?))
    }
}

impl fmt::Debug for Reading {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Reading({})", self.dtype)
    }
}

impl Tensor {
    /// Copies values to a device.
    ///
    /// Small tensors do not wait for the device. They are copied when it gets
    /// there.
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
        let tensor = Self::uninitialized(shape.into(), dtype, device)?;
        if !tensor.is_empty() {
            let bytes = tensor.len() * dtype.size();
            device.backend().zero(&tensor.buffer, bytes)?;
        }
        Ok(tensor)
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

    /// Copies the values out. This waits for all queued work on the device.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        check_type::<T>(self.dtype)?;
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

    /// Starts copying the values out, without waiting for them.
    ///
    /// Work that is queued after this does not make [`Reading::wait`] take longer.
    /// So a program can prepare its next step while the device still works on this
    /// one.
    ///
    /// ```
    /// # fn main() -> nn::Result<()> {
    /// let x = nn::Tensor::from_slice(&[1.0, 2.0], [2], &nn::Device::cpu())?;
    /// let reading = nn::exp(&x)?.start_read()?;
    /// // ... queue more work ...
    /// let values: Vec<f32> = reading.wait()?;
    /// # assert_eq!(values.len(), 2);
    /// # Ok(())
    /// # }
    /// ```
    pub fn start_read(&self) -> Result<Reading> {
        let packed = self.contiguous()?;
        let size = packed.dtype.size();
        let (offset, bytes) = (packed.layout.offset * size, packed.len() * size);
        let backend = self.device.backend();
        Ok(Reading {
            bytes: backend.start_read(&packed.buffer, offset, bytes)?,
            dtype: self.dtype,
        })
    }

    /// The same values on another device.
    ///
    /// From one GPU to another, they are copied directly, and this does not wait. Otherwise
    /// they go through main memory, after all work that is queued on the first device.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        if self.device == *device {
            return Ok(self.on(device));
        }
        let packed = self.contiguous()?;
        let size = self.dtype.size();
        let tensor = Self::uninitialized(self.shape().into(), self.dtype, device)?;
        if self.is_empty() {
            return Ok(tensor);
        }
        let (offset, bytes) = (packed.layout.offset * size, packed.len() * size);
        let backend = self.device.backend();
        if self.device.kind() != device.kind()
            || !backend.copy_to_device(&packed.buffer, offset, bytes, &tensor.buffer)?
        {
            let bytes = packed.to_bytes()?;
            device.backend().write(&tensor.buffer, &bytes)?;
        }
        Ok(tensor)
    }

    /// The same values as another type. Floats become integers by dropping
    /// the fraction. A value becomes `true` unless it is 0.
    pub fn cast(&self, dtype: DType) -> Result<Self> {
        if dtype == self.dtype {
            return Ok(self.clone());
        }
        self.copy_to_new(dtype)
    }

    /// The same values in another shape. They are only copied if there is no other
    /// way.
    pub fn reshape(&self, shape: impl Into<Vec<usize>>) -> Result<Self> {
        let shape = shape.into();
        if count(&shape) != Some(self.len()) {
            return Err(Error::Shape(format!(
                "cannot reshape {:?} to {shape:?}",
                self.shape()
            )));
        }
        let mut tensor = self.clone();
        if let Some(layout) = self.layout.reshape(shape.clone()) {
            tensor.layout = layout;
            return Ok(tensor);
        }
        tensor = self.contiguous()?;
        tensor.layout = Layout {
            offset: tensor.layout.offset,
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
        tensor.layout = self.layout.slice(dim, range);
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
        self.fill_from(&source.apart_from(self)?)
    }

    /// Overwrites the positions `indices` of dimension `dim` with those of
    /// `source`, in order.
    ///
    /// `indices` is `I32` and has one value for each position of `source`.
    /// Every tensor that shares this memory sees the change. An index outside
    /// the tensor is an error on the CPU, and is skipped on GPUs.
    #[doc(alias = "scatter")]
    pub fn index_copy(&self, dim: usize, indices: &Self, source: &Self) -> Result<()> {
        self.check_dim(dim)?;
        self.check_device(source)?;
        self.check_device(indices)?;
        for (operation, x, dtype) in [
            ("index_copy", indices, DType::I32),
            ("index_copy", source, self.dtype),
        ] {
            if x.dtype != dtype {
                let dtype = x.dtype;
                return Err(Error::DType { operation, dtype });
            }
        }
        let mut expected = self.shape().to_vec();
        expected[dim] = indices.len();
        if source.shape() != expected || indices.shape().len() != 1 {
            return Err(Error::Shape(format!(
                "cannot copy {:?} to {:?} of dimension {dim} of {:?}",
                source.shape(),
                indices.shape(),
                self.shape()
            )));
        }
        if source.is_empty() {
            return Ok(());
        }
        let source = source.apart_from(self)?;
        let indices = indices.apart_from(self)?.contiguous()?;
        self.device
            .backend()
            .index_copy(source.view(), dim, indices.view(), self.view())
    }

    /// Copies from another tensor of this shape that does not share memory.
    pub(crate) fn fill_from(&self, source: &Self) -> Result<()> {
        self.check_device(source)?;
        if self.is_empty() {
            return Ok(());
        }
        self.device.backend().copy(source.view(), self.view())
    }

    /// Whether a change of one may change the other.
    pub(crate) fn shares_memory(&self, other: &Self) -> bool {
        self.buffer.is_same(&other.buffer)
    }

    /// The same values in other memory than that of `target`.
    fn apart_from(&self, target: &Self) -> Result<Self> {
        if self.shares_memory(target) {
            return self.copy_to_new(self.dtype);
        }
        Ok(self.clone())
    }

    fn copy_to_new(&self, dtype: DType) -> Result<Self> {
        let tensor = Self::uninitialized(self.shape().into(), dtype, &self.device)?;
        tensor.fill_from(self)?;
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

    pub(crate) fn check_dim(&self, dim: usize) -> Result<()> {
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
