use crate::{Error, Result, Tensor, Weight, embedding, layer_norm, linear, rms_norm};

/// A linear layer: a weight and an optional bias.
#[derive(Debug, Clone)]
pub struct Linear {
    weight: Weight,
    bias: Option<Tensor>,
}

impl Linear {
    /// `weight` is `[out, in]` and `bias` is `[out]`.
    ///
    /// `weight` is a [`Tensor`] or [`Quantized`](crate::Quantized).
    pub fn new(weight: impl Into<Weight>, bias: Option<Tensor>) -> Self {
        let weight = weight.into();
        Self { weight, bias }
    }

    /// Calls [`linear`].
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        linear(x, &self.weight, self.bias.as_ref())
    }
}

/// An RMS normalization layer.
#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: Tensor,
    eps: f32,
}

impl RmsNorm {
    /// `weight` has one value for each value in the last dimension.
    pub fn new(weight: Tensor, eps: f32) -> Self {
        Self { weight, eps }
    }

    /// Calls [`rms_norm`].
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        rms_norm(x, Some(&self.weight), self.eps)
    }

    /// The weight and the small number, for rows of this size.
    pub(crate) fn parts(&self, dim: usize) -> Result<(&Tensor, f32)> {
        let shape = self.weight.shape();
        if shape != [dim] || !self.weight.dtype().is_float() {
            let message = format!("weight is {shape:?}, expected [{dim}]");
            return Err(Error::Shape(message));
        }
        Ok((&self.weight, self.eps))
    }
}

/// A layer normalization layer.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    weight: Tensor,
    bias: Option<Tensor>,
    eps: f32,
}

impl LayerNorm {
    /// `weight` and `bias` have one value for each value in the last
    /// dimension.
    pub fn new(weight: Tensor, bias: Option<Tensor>, eps: f32) -> Self {
        Self { weight, bias, eps }
    }

    /// Calls [`layer_norm`].
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        layer_norm(x, Some(&self.weight), self.bias.as_ref(), self.eps)
    }
}

/// An embedding table.
#[derive(Debug, Clone)]
pub struct Embedding {
    weight: Tensor,
}

impl Embedding {
    /// `weight` is `[count, dim]`.
    pub fn new(weight: Tensor) -> Self {
        Self { weight }
    }

    /// Calls [`embedding`].
    pub fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        embedding(ids, &self.weight)
    }
}
