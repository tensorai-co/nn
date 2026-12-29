use std::ops::Range;

/// Where the values of a tensor sit in its memory.
///
/// Strides and the offset count values, not bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    /// Size of each dimension
    pub shape: Vec<usize>,
    /// Steps between neighbors in each dimension; 0 repeats a value
    pub strides: Vec<usize>,
    /// Position of the first value
    pub offset: usize,
}

impl Layout {
    /// Values packed in order, with the last dimension moving fastest.
    pub fn contiguous(shape: impl Into<Vec<usize>>) -> Self {
        let shape = shape.into();
        let mut strides = vec![1; shape.len()];
        for i in (1..shape.len()).rev() {
            strides[i - 1] = strides[i] * shape[i];
        }
        Self {
            shape,
            strides,
            offset: 0,
        }
    }

    /// How many values there are.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Whether there are no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the values are packed in order. The offset may be anything.
    pub fn is_contiguous(&self) -> bool {
        let mut expected = 1;
        for (&size, &stride) in self.shape.iter().zip(&self.strides).rev() {
            if size != 1 && stride != expected {
                return false;
            }
            expected *= size;
        }
        true
    }

    /// Part of one dimension.
    #[must_use]
    pub fn slice(&self, dim: usize, range: Range<usize>) -> Self {
        let mut layout = self.clone();
        layout.offset += range.start * self.strides[dim];
        layout.shape[dim] = range.len();
        layout
    }

    /// The same values in another shape of the same size, if this is possible
    /// without moving them.
    pub fn reshape(&self, shape: impl Into<Vec<usize>>) -> Option<Self> {
        let mut new = Self {
            offset: self.offset,
            ..Self::contiguous(shape)
        };
        if self.is_contiguous() || self.is_empty() {
            return Some(new);
        }
        let old = self.shape.iter().zip(&self.strides);
        let old: Vec<_> = old.filter(|(size, _)| **size != 1).collect();
        // Both shapes are split into groups of dimensions that hold the same number
        // of values. Within a group, the values have to be next to each other.
        let (mut to, mut from) = (0, 0);
        while from < old.len() {
            let (first_to, first_from) = (to, from);
            let (mut size, mut wanted) = (*new.shape.get(to)?, *old[from].0);
            (to, from) = (to + 1, from + 1);
            while size != wanted {
                if size < wanted {
                    size *= new.shape.get(to)?;
                    to += 1;
                } else {
                    wanted *= old.get(from)?.0;
                    from += 1;
                }
            }
            let is_joined = |pair: &[(&usize, &usize)]| *pair[0].1 == pair[1].0 * pair[1].1;
            if !old[first_from..from].windows(2).all(is_joined) {
                return None;
            }
            let mut stride = *old[from - 1].1;
            for dim in (first_to..to).rev() {
                new.strides[dim] = stride;
                stride *= new.shape[dim];
            }
        }
        Some(new)
    }

    /// Calls `f` with the position of every value, in order.
    pub fn for_each(&self, mut f: impl FnMut(usize)) {
        if self.is_empty() {
            return;
        }
        let mut index = vec![0; self.shape.len()];
        let mut at = self.offset;
        loop {
            f(at);
            let mut dim = self.shape.len();
            loop {
                if dim == 0 {
                    return;
                }
                dim -= 1;
                index[dim] += 1;
                at += self.strides[dim];
                if index[dim] < self.shape[dim] {
                    break;
                }
                at -= self.strides[dim] * self.shape[dim];
                index[dim] = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Layout;

    #[test]
    fn visits_every_value_in_order() {
        let transposed = Layout {
            shape: vec![3, 2],
            strides: vec![1, 3],
            offset: 1,
        };
        let mut seen = Vec::new();
        transposed.for_each(|at| seen.push(at));
        assert_eq!(seen, [1, 4, 2, 5, 3, 6]);
        assert!(!transposed.is_contiguous());
    }

    #[test]
    fn reshapes_without_moving_values() {
        let positions = |layout: &Layout| {
            let mut all = Vec::new();
            layout.for_each(|at| all.push(at));
            all
        };
        // Rows of 6 values, which are 10 apart
        let rows = Layout {
            shape: vec![4, 6],
            strides: vec![10, 1],
            offset: 3,
        };
        for shape in [
            vec![4, 2, 3],
            vec![2, 2, 6],
            vec![1, 4, 1, 3, 2, 1],
            vec![2, 2, 2, 3],
        ] {
            let new = rows.reshape(shape.clone()).unwrap();
            assert_eq!((&new.shape, positions(&new)), (&shape, positions(&rows)));
        }
        assert_eq!(rows.reshape([24]), None);
        assert_eq!(rows.reshape([8, 3]), None);
        let repeated = Layout {
            shape: vec![3, 4],
            strides: vec![0, 1],
            offset: 0,
        };
        let new = repeated.reshape([3, 2, 2]).unwrap();
        assert_eq!(positions(&new), positions(&repeated));
    }

    #[test]
    fn scalars_and_empty_shapes() {
        let mut count = 0;
        Layout::contiguous([]).for_each(|_| count += 1);
        assert_eq!(count, 1);
        Layout::contiguous([2, 0, 3]).for_each(|_| count += 1);
        assert_eq!(count, 1);
        assert!(Layout::contiguous([4, 1, 3]).is_contiguous());
    }
}
