use nn_core::{DType, Error, Format, Quantization, Result};

use crate::{Tensor, ops::check_dtype};

/// The weight of [`linear`](crate::linear) or
/// [`grouped_linear`](crate::grouped_linear).
///
/// Both functions also take a plain [`Tensor`] or [`Quantized`].
#[derive(Debug, Clone)]
pub enum Weight {
    /// Plain values
    Dense(Tensor),
    /// Small codes with scales
    Quantized(Box<Quantized>),
}

macro_rules! weight_from {
    ($($type:ty, $x:ident => $weight:expr;)*) => {
        $(impl From<$type> for Weight {
            fn from($x: $type) -> Self {
                $weight
            }
        })*
    };
}
// Cloning only copies a reference to the memory.
weight_from! {
    Tensor, x => Self::Dense(x);
    &Tensor, x => Self::Dense(x.clone());
    Quantized, x => Self::Quantized(x.into());
    &Quantized, x => Self::Quantized(x.clone().into());
    &Weight, x => x.clone();
}

impl Weight {
    /// The shape of the values.
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Dense(x) => x.shape(),
            Self::Quantized(x) => x.shape(),
        }
    }

    /// Checks that it works with `x`, and packs it if needed.
    pub(crate) fn prepare(self, operation: &'static str, x: &Tensor) -> Result<Self> {
        match self {
            Self::Dense(weight) => {
                x.check_device(&weight)?;
                if weight.dtype() != x.dtype() {
                    let dtype = weight.dtype();
                    return Err(Error::DType { operation, dtype });
                }
                weight.contiguous().map(Self::Dense)
            }
            Self::Quantized(weight) => {
                x.check_device(&weight.codes)?;
                Ok(Self::Quantized(weight))
            }
        }
    }

    pub(crate) fn view(&self) -> nn_core::Weight<'_> {
        match self {
            Self::Dense(x) => nn_core::Weight {
                values: x.view(),
                quantization: None,
            },
            Self::Quantized(x) => x.view(),
        }
    }
}

/// A weight stored as small codes. A value is
/// `(code - zero) * scale * multiplier`.
///
/// The codes stay small in memory and are turned into values while a kernel
/// runs. This is what published FP8, NVFP4, MXFP4, INT8, AWQ, GPTQ and GGUF weights
/// need, once their codes are in the order that [`Format`] describes.
///
/// ```
/// use nn::{DType, Device, Format, Quantized, Tensor};
///
/// # fn main() -> nn::Result<()> {
/// let device = Device::cpu();
/// // Two rows of four 4-bit codes, two in each byte, with a scale for each row
/// let codes = Tensor::from_slice(&[0x21u8, 0xf3, 0x07, 0x81], [2, 2], &device)?;
/// let scales = Tensor::from_slice(&[0.5, 2.0], [2, 1], &device)?;
/// let weight = Quantized::new(Format::I4, codes, scales, [1, 4])?;
/// assert_eq!(
///     weight.dequantize(DType::F32)?.to_vec::<f32>()?,
///     [0.5, 1.0, 1.5, -0.5, 14.0, 0.0, 2.0, -16.0]
/// );
/// let x = Tensor::from_slice(&[1.0, 1.0, 0.0, 0.0], [1, 4], &device)?;
/// assert_eq!(nn::linear(&x, &weight, None)?.to_vec::<f32>()?, [1.5, 14.0]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Quantized {
    format: Format,
    codes: Tensor,
    scales: Tensor,
    zeros: Option<Tensor>,
    block: [usize; 2],
    multiplier: f32,
    shape: Vec<usize>,
    order: u32,
}

impl Quantized {
    /// `codes` is `[out, in]`, or `[matrices, out, in]` for
    /// [`grouped_linear`](crate::grouped_linear). Its type matches the format.
    /// For 4-bit formats it is `U8` with two codes in each value, so its last
    /// dimension is `in / 2`.
    ///
    /// `block` tells how many rows and columns share one scale. The columns must
    /// be a multiple of 8, or all of them. Some usual blocks:
    ///
    /// - `[1, in]`: one scale for each row
    /// - `[1, 128]`: groups of 128 values in each row
    /// - `[128, 128]`: squares, as in DeepSeek's FP8 weights
    ///
    /// `scales` is `F32`, `F16`, `BF16` or `F8E4M3`. Its shape is that of the
    /// weight, with the last two dimensions divided by `block` and rounded up.
    pub fn new(format: Format, codes: Tensor, scales: Tensor, block: [usize; 2]) -> Result<Self> {
        let expected = match format {
            Format::F8E4M3 => DType::F8E4M3,
            Format::I8 => DType::I8,
            _ => DType::U8,
        };
        check("codes", &codes, codes.dtype() == expected)?;
        let known = scales.dtype().is_float() || scales.dtype() == DType::F8E4M3;
        check("scales", &scales, known)?;
        codes.check_device(&scales)?;
        let mut shape = codes.shape().to_vec();
        let (Some(dim), 2..=3) = (shape.last_mut(), codes.shape().len()) else {
            return Err(Error::Shape(format!("codes are {:?}", codes.shape())));
        };
        *dim *= 8 / format.bits();
        let dim = *dim;
        if block.contains(&0) || !(block[1].is_multiple_of(8) || block[1] >= dim) {
            return Err(Error::Shape(format!("{block:?} cannot share a scale")));
        }
        let quantized = Self {
            format,
            codes: codes.contiguous()?,
            scales: scales.contiguous()?,
            zeros: None,
            block,
            multiplier: 1.0,
            shape,
            order: 0,
        };
        quantized.check_scales("scales", &scales)?;
        Ok(quantized)
    }

    /// Adds the codes that stand for 0, with one value for each scale. `zeros` is `I8`
    /// or `U8`, or a float type if 0 can be between two codes, as in GGUF files.
    pub fn with_zeros(mut self, zeros: Tensor) -> Result<Self> {
        if self.order != 0 {
            let message = "add zeros to a weight before `prepare`, not after it";
            return Err(Error::Shape(message.into()));
        }
        let known = zeros.dtype().is_float() || matches!(zeros.dtype(), DType::I8 | DType::U8);
        check("zeros", &zeros, known)?;
        self.codes.check_device(&zeros)?;
        self.check_scales("zeros", &zeros)?;
        self.zeros = Some(zeros.contiguous()?);
        Ok(self)
    }

    /// Multiplies all values by a number, as NVFP4 weights need.
    #[must_use]
    pub fn with_multiplier(mut self, multiplier: f32) -> Self {
        self.multiplier = multiplier;
        self
    }

    /// Stores the weight in the order that its device reads fastest, if that is
    /// not the usual one. The values stay the same. This takes a copy, so do it
    /// once, after loading a weight.
    pub fn prepare(mut self) -> Result<Self> {
        if self.order != 0 || self.codes.is_empty() || self.zeros.is_some() {
            return Ok(self);
        }
        let device = self.codes.device();
        let like = |x: &Tensor| Tensor::uninitialized(x.shape().to_vec(), x.dtype(), device);
        let (codes, scales) = (like(&self.codes)?, like(&self.scales)?);
        let backend = device.backend();
        match backend.prepare(self.view(), codes.view(), scales.view())? {
            0 => {}
            order => (self.codes, self.scales, self.order) = (codes, scales, order),
        }
        Ok(self)
    }

    /// The shape of the values.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// How the codes are stored.
    pub fn format(&self) -> Format {
        self.format
    }

    /// The values of some rows as a plain tensor of a float type, as in
    /// [`embedding`](crate::embedding). The weight has to be `[count, dim]` with scales
    /// for each row, and in its usual order.
    pub fn rows(&self, ids: &Tensor, dtype: DType) -> Result<Tensor> {
        check_dtype("rows", ids, DType::I32)?;
        ids.check_device(&self.codes)?;
        let &[_, dim] = &self.shape[..] else {
            return Err(Error::Shape(format!("the weight is {:?}", self.shape)));
        };
        if self.block[0] != 1 || self.order != 0 {
            let message = "`rows` needs scales for each row, and no `prepare`";
            return Err(Error::Shape(message.into()));
        }
        let ids = ids.contiguous()?;
        let pick = |x: &Tensor| -> Result<Tensor> {
            let shape = vec![ids.len(), x.shape()[1]];
            let out = Tensor::uninitialized(shape, x.dtype(), x.device())?;
            if !out.is_empty() {
                let backend = x.device().backend();
                backend.embedding(ids.view(), x.view(), out.view())?;
            }
            Ok(out)
        };
        let picked = Self {
            codes: pick(&self.codes)?,
            scales: pick(&self.scales)?,
            zeros: self.zeros.as_ref().map(pick).transpose()?,
            shape: vec![ids.len(), dim],
            ..*self
        };
        picked
            .dequantize(dtype)?
            .reshape([ids.shape(), &[dim]].concat())
    }

    /// All values as a plain tensor of a float type.
    pub fn dequantize(&self, dtype: DType) -> Result<Tensor> {
        if !dtype.is_float() {
            let operation = "dequantize";
            return Err(Error::DType { operation, dtype });
        }
        let device = self.codes.device();
        let out = Tensor::uninitialized(self.shape.clone(), dtype, device)?;
        if !out.is_empty() {
            device.backend().dequantize(self.view(), out.view())?;
        }
        Ok(out)
    }

    fn check_scales(&self, name: &str, scales: &Tensor) -> Result<()> {
        let mut expected = self.shape.clone();
        let start = expected.len() - 2;
        for (size, block) in expected[start..].iter_mut().zip(self.block) {
            *size = size.div_ceil(block);
        }
        if scales.shape() == expected {
            return Ok(());
        }
        Err(Error::Shape(format!(
            "{name} are {:?}, expected {expected:?}",
            scales.shape()
        )))
    }

    pub(crate) fn view(&self) -> nn_core::Weight<'_> {
        nn_core::Weight {
            values: self.codes.view(),
            quantization: Some(Quantization {
                format: self.format,
                block: self.block,
                scales: self.scales.view(),
                zeros: self.zeros.as_ref().map(Tensor::view),
                multiplier: self.multiplier,
                order: self.order,
            }),
        }
    }
}

fn check(name: &str, x: &Tensor, fits: bool) -> Result<()> {
    if fits {
        return Ok(());
    }
    Err(Error::Shape(format!(
        "{name} of a quantized weight cannot be {}",
        x.dtype()
    )))
}
