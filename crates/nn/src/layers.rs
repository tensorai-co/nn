use crate::{
    DType, Error, Quantized, Result, Tensor, Weight, embedding, layer_norm, linear, rms_norm,
    round_rows,
};

/// A linear layer: a weight and an optional bias.
#[derive(Debug, Clone)]
pub struct Linear {
    weight: Weight,
    bias: Option<Tensor>,
    rounds_inputs: bool,
}

impl Linear {
    /// `weight` is `[out, in]` and `bias` is `[out]`.
    ///
    /// `weight` is a [`Tensor`] or [`Quantized`](crate::Quantized).
    pub fn new(weight: impl Into<Weight>, bias: Option<Tensor>) -> Self {
        let weight = weight.into();
        Self {
            weight,
            bias,
            rounds_inputs: false,
        }
    }

    /// Calls [`round_rows`] on everything that goes in, as BitNet does.
    pub fn with_rounded_inputs(mut self) -> Self {
        self.rounds_inputs = true;
        self
    }

    /// Calls [`linear`].
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.rounds_inputs {
            return linear(&round_rows(x)?, &self.weight, self.bias.as_ref());
        }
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
    weight: Weight,
    dtype: DType,
}

impl Embedding {
    /// `weight` is `[count, dim]`.
    pub fn new(weight: Tensor) -> Self {
        let dtype = weight.dtype();
        Self {
            weight: weight.into(),
            dtype,
        }
    }

    /// The same for a table that stays small. The results have the type `dtype`.
    pub fn quantized(weight: Quantized, dtype: DType) -> Self {
        Self {
            weight: weight.into(),
            dtype,
        }
    }

    /// Calls [`embedding`] or [`Quantized::rows`].
    pub fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        match &self.weight {
            Weight::Dense(weight) => embedding(ids, weight),
            Weight::Quantized(weight) => weight.rows(ids, self.dtype),
        }
    }
}
