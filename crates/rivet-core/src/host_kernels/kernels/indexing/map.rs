use crate::host_kernels::{AlignedBuffer, AlignedBufferBuilder};
use crate::tensor::ValidatedValues;
use crate::{Error, LayoutRef, Result};
pub(super) fn flip_map<T: Copy>(
    values: &[T],
    layout: LayoutRef<'_>,
    dims: &[usize],
) -> Result<AlignedBuffer<T>> {
    let values = ValidatedValues::new(values, layout)?;
    let output_len = layout.checked_elem_count()?;
    let mut reverse = vec![false; layout.dims().len()];
    for &dim in dims {
        if dim >= reverse.len() {
            return Err(Error::InvalidDim {
                dim,
                rank: reverse.len(),
            });
        }
        reverse[dim] = !reverse[dim];
    }

    let mut output = AlignedBufferBuilder::new(output_len)?;
    if output_len == 0 {
        return output.finish().map_err(Into::into);
    }

    // Copy whole forward blocks after the last reversed axis. The validated
    // layout bounds every coordinate, including each reverse starting point.
    let suffix = reverse.iter().rposition(|&r| r).map_or(0, |axis| axis + 1);
    let (split, block) = layout.contiguous_suffix(suffix);
    let mut position = vec![0; split];
    let mut offset = layout.start_offset();
    for (axis, &backwards) in reverse[..split].iter().enumerate() {
        if backwards {
            offset += (layout.dims()[axis] - 1) * layout.stride()[axis];
        }
    }
    for _ in 0..output_len / block {
        if block == 1 {
            output.write_next(values.read(offset))?;
        } else {
            output.extend_from_slice(values.block(offset, block)?)?;
        }
        // Advance in logical order, resetting completed axes in place.
        for axis in (0..split).rev() {
            let stride = layout.stride()[axis];
            let last = layout.dims()[axis] - 1;
            if position[axis] < last {
                position[axis] += 1;
                if reverse[axis] {
                    offset -= stride;
                } else {
                    offset += stride;
                }
                break;
            }
            position[axis] = 0;
            if reverse[axis] {
                offset += last * stride;
            } else {
                offset -= last * stride;
            }
        }
    }
    output.finish().map_err(Into::into)
}
