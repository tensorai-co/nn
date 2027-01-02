use std::sync::Arc;

use nn_core::{DType, Error, Result};

use crate::{Device, Tensor};

/// One sequence that shares a cache with others.
#[derive(Debug, Clone, Default)]
pub struct Sequence {
    /// The pages that hold its keys and values, in order. Several sequences may
    /// use the same page, for example for a prompt they have in common.
    pub pages: Vec<usize>,
    /// How many positions are in the cache already
    pub cached: usize,
    /// How many new positions this step adds
    pub new: usize,
    /// The slot of its state, for layers that remember something of a fixed size,
    /// such as [`gated_delta`](crate::gated_delta). Each sequence needs its own. A
    /// sequence without cached positions starts with an empty state.
    pub state: usize,
    /// Whether all new positions see each other in [`attention`](crate::attention), also those
    /// that come later. A [window](crate::AttentionOptions::window) still hides those that are
    /// too far back. Some models read pictures in this way. If the prompt goes on after
    /// that, the rest can be another sequence of the same step, with the same pages and more
    /// cached positions.
    pub sees_ahead: bool,
}

/// Where the keys, values and states of several sequences are in one shared cache.
///
/// This is how a server runs many requests at once: each one has its own
/// length, and some may still be reading their prompt while others write.
///
/// The cache is one tensor for the keys and one for the values, of shape
/// `[1, key_heads, pages * page_length, head_dim]`. The new positions of all
/// sequences are packed one after the other, without padding. So queries are
/// `[1, heads, all new positions, head_dim]`.
///
/// ```
/// use nn::{AttentionOptions, DType, Device, Pages, Sequence, Tensor};
///
/// # fn main() -> nn::Result<()> {
/// let device = Device::cpu();
/// let (keys, values) = (
///     Tensor::zeros([1, 2, 8 * 16, 32], DType::F32, &device)?,
///     Tensor::zeros([1, 2, 8 * 16, 32], DType::F32, &device)?,
/// );
/// // One prompt of 20 tokens, and one sequence that adds its 6th.
/// let sequences = [
///     Sequence { pages: vec![0, 3], cached: 0, new: 20, ..Default::default() },
///     Sequence { pages: vec![5], cached: 5, new: 1, state: 1, sees_ahead: false },
/// ];
/// let pages = Pages::new(16, &sequences, &device)?;
///
/// // In each layer, after `rope` with `pages.positions()`:
/// let (q, k) = (
///     Tensor::zeros([1, 4, 21, 32], DType::F32, &device)?,
///     Tensor::zeros([1, 2, 21, 32], DType::F32, &device)?,
/// );
/// let v = k.clone();
/// keys.index_copy(2, pages.slots(), &k)?;
/// values.index_copy(2, pages.slots(), &v)?;
/// let options = AttentionOptions::new().causal(true).pages(pages);
/// let y = nn::attention(&q, &keys, &values, &options)?;
/// assert_eq!(y.shape(), [1, 4, 21, 32]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Pages {
    page_length: usize,
    all: Arc<[Sequence]>,
    table: Tensor,
    sequences: Tensor,
    positions: Tensor,
    slots: Tensor,
    tiles: [usize; 8],
    longest: usize,
    /// Positions that the cache must have
    needed: usize,
    /// Slots for states that the cache must have, or none if two sequences have the
    /// same one
    states: Option<usize>,
}

impl Pages {
    /// Describes one step. All layers can use the result.
    pub fn new(page_length: usize, sequences: &[Sequence], device: &Device) -> Result<Self> {
        let columns = sequences.iter().map(|s| s.pages.len()).max().unwrap_or(0);
        if page_length == 0 || columns == 0 {
            return Err(Error::Shape("there are no pages".into()));
        }
        let (mut table, mut rows) = (Vec::new(), Vec::new());
        let (mut positions, mut slots) = (Vec::new(), Vec::new());
        let (mut tiles, mut longest, mut needed) = ([0; 8], 0, 0);
        for (i, sequence) in sequences.iter().enumerate() {
            let Sequence {
                pages, cached, new, ..
            } = sequence;
            let length = cached + new;
            if length > pages.len() * page_length {
                return Err(Error::Shape(format!(
                    "sequence {i} has {length} positions, but only {} pages of {page_length}",
                    pages.len()
                )));
            }
            // Tiles of one row start where the rows do.
            rows.extend([positions.len(), *new, length, sequence.state]);
            rows.extend(&tiles[1..]);
            rows.push(sequence.sees_ahead.into());
            for (i, tiles) in tiles.iter_mut().enumerate() {
                *tiles += new.div_ceil(1 << i);
            }
            longest = longest.max(length);
            positions.extend(*cached..length);
            slots.extend(
                (*cached..length)
                    .map(|at| pages[at / page_length] * page_length + at % page_length),
            );
            let largest = pages.iter().max().map_or(0, |&page| page + 1);
            needed = needed.max(largest * page_length);
            table.extend(pages.iter().copied());
            table.resize((i + 1) * columns, 0);
        }
        let mut states: Vec<_> = sequences.iter().map(|s| s.state).collect();
        states.sort_unstable();
        let most = states.last().map_or(0, |state| state + 1);
        let is_unique = states.windows(2).all(|pair| pair[0] != pair[1]);
        if i32::try_from(needed.max(positions.len()).max(most)).is_err() {
            return Err(Error::Shape("the cache is too large".into()));
        }
        // One tensor, so that there is only one copy to the device. All values
        // are smaller than one of the sizes above.
        let parts = [table, rows, positions, slots];
        let all: Vec<i32> = parts.iter().flatten().map(|&value| value as i32).collect();
        let all = Tensor::from_slice(&all, [all.len()], device)?;
        let mut start = 0;
        let mut next = |shape: &[usize]| {
            let end = start + shape.iter().product::<usize>();
            let part = all.slice(0, start..end)?.reshape(shape);
            start = end;
            part
        };
        Ok(Self {
            page_length,
            all: sequences.into(),
            table: next(&[sequences.len(), columns])?,
            sequences: next(&[sequences.len(), 12])?,
            positions: next(&[parts[2].len()])?,
            slots: next(&[parts[3].len()])?,
            tiles,
            longest,
            needed,
            states: is_unique.then_some(most),
        })
    }

    /// The same step on another device, for layers that are there.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            table: self.table.to_device(device)?,
            sequences: self.sequences.to_device(device)?,
            positions: self.positions.to_device(device)?,
            slots: self.slots.to_device(device)?,
            all: self.all.clone(),
            ..*self
        })
    }

    /// How many positions one page has.
    pub fn page_length(&self) -> usize {
        self.page_length
    }

    /// The sequences of this step, in the order of their new positions. Layers that run at
    /// another speed, for example once for every four tokens, can describe their own step
    /// with them.
    pub fn sequences(&self) -> &[Sequence] {
        &self.all
    }

    /// `I32`: the position of each new token in its sequence, for
    /// [`rope`](crate::rope).
    pub fn positions(&self) -> &Tensor {
        &self.positions
    }

    /// Replaces [`positions`](Self::positions), for sequences that don't count them one by
    /// one. It is `[new positions]`, or `[directions, new positions]` for a [`rope`](crate::rope)
    /// with several directions.
    pub fn with_positions(mut self, positions: Tensor) -> Result<Self> {
        let length = self.slots.len();
        if positions.dtype() != DType::I32 || positions.shape().last() != Some(&length) {
            return Err(Error::Shape(format!(
                "the positions are {:?} as {}, but {length} are new",
                positions.shape(),
                positions.dtype()
            )));
        }
        self.slots.check_device(&positions)?;
        self.positions = positions;
        Ok(self)
    }

    /// `I32`: where each new key and value belongs in the cache, for
    /// [`Tensor::index_copy`].
    pub fn slots(&self) -> &Tensor {
        &self.slots
    }

    pub(crate) fn check(&self, batch: usize, length: usize, cache: usize) -> Result<()> {
        if batch == 1 && length == self.slots.len() && cache >= self.needed {
            return Ok(());
        }
        Err(Error::Shape(format!(
            "the pages have {} new positions and need a cache of {}; got a batch of {batch}, \
             {length} queries and a cache of {cache}",
            self.slots.len(),
            self.needed
        )))
    }

    /// For layers with a state: `length` rows, and `slots` places for states.
    pub(crate) fn check_states(&self, length: usize, slots: usize) -> Result<()> {
        let Some(needed) = self.states else {
            let message = "two sequences have the same `state`, but each needs its own";
            return Err(Error::Shape(message.into()));
        };
        if length == self.slots.len() && slots >= needed {
            return Ok(());
        }
        Err(Error::Shape(format!(
            "the pages have {} new positions and need {needed} states; got {length} rows and \
             {slots} states",
            self.slots.len()
        )))
    }

    pub(crate) fn view(&self) -> nn_core::Pages<'_> {
        nn_core::Pages {
            page_length: self.page_length,
            table: self.table.view(),
            sequences: self.sequences.view(),
            tiles: self.tiles,
            longest: self.longest,
        }
    }
}
