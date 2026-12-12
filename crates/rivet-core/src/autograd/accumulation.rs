//! Reuse an unpublished, uniquely owned gradient allocation. The ownership
//! transfer is the proof of exclusivity, including in the presence of weak
//! storage observers. A count check alone would race a concurrent upgrade.
use crate::{CpuStorageRef, DType, Error, ExclusiveTensor, Result, Storage, Tensor, WithDType};
use std::ops::Add;

#[inline]
fn dense_pair(previous: &Tensor, delta: &Tensor) -> bool {
    !previous.requires_grad()
        && !delta.requires_grad()
        && matches!(previous.dtype(), DType::F32 | DType::F64)
        && previous.dtype() == delta.dtype()
        && previous.device().same_device(delta.device())
        && previous.shape() == delta.shape()
        && previous.is_contiguous()
        && delta.is_contiguous()
}

// Avoid retaining a large parent allocation through a narrow gradient view.
// On failure, try_into_exclusive returns the original immutable tensor.
#[inline]
fn take(value: Tensor) -> std::result::Result<ExclusiveTensor, Tensor> {
    if value.storage_len() != value.elem_count() || !value.is_uniquely_owned() {
        return Err(value);
    }
    value.try_into_exclusive()
}

/// The workspace owns both operands. Higher-order or irregular contributions
/// use Tensor::add, including its original validation and diagnostic order.
pub(super) fn add_owned(previous: Tensor, delta: Tensor) -> Result<Tensor> {
    if !dense_pair(&previous, &delta) {
        return previous.add(&delta);
    }
    match take(previous) {
        Ok(previous) => merge::<true>(previous, &delta),
        Err(previous) => reuse_delta(&previous, delta),
    }
}

/// A published slot is read-only until all fallible updates are ready.
/// Only the incoming contribution may be consumed during this preparation.
pub(super) fn add_delta(previous: &Tensor, delta: Tensor) -> Result<Tensor> {
    if !dense_pair(previous, &delta) {
        return previous.add(&delta);
    }
    reuse_delta(previous, delta)
}

#[inline]
fn reuse_delta(previous: &Tensor, delta: Tensor) -> Result<Tensor> {
    match take(delta) {
        Ok(delta) => merge::<false>(delta, previous),
        Err(delta) => previous.add(&delta),
    }
}

fn merge<const LEFT: bool>(mut owned: ExclusiveTensor, other: &Tensor) -> Result<Tensor> {
    let Storage::Cpu(data) = &mut owned.storage;
    other.with_cpu_storage_inner(|source, layout| {
        let (start, end) = layout
            .contiguous_offsets()
            .ok_or(Error::StorageOutOfBounds)?;
        match source {
            CpuStorageRef::F32(v) => {
                add_slice::<_, LEFT>(f32::cpu_storage_as_mut_slice(data)?, &v[start..end])
            }
            CpuStorageRef::F64(v) => {
                add_slice::<_, LEFT>(f64::cpu_storage_as_mut_slice(data)?, &v[start..end])
            }
            _ => unreachable!("dense_pair checks both gradient dtypes"),
        }
        Ok(())
    })?;
    Ok(owned.into_tensor())
}

// Preserve the original operand order, without a multiply by one or an
// index iterator. Both slices span the entire logical contiguous result.
#[inline]
fn add_slice<T: Copy + Add<Output = T>, const LEFT: bool>(dst: &mut [T], src: &[T]) {
    debug_assert_eq!(dst.len(), src.len());
    for (value, &other) in dst.iter_mut().zip(src) {
        *value = if LEFT { *value + other } else { other + *value };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, autograd::grad};

    const CPU: Device = Device::Cpu;

    #[test]
    fn owned_workspace_and_unpublished_delta_reuse_dense_allocations() -> Result<()> {
        for dtype in [DType::F32, DType::F64] {
            let x = Tensor::ones([8, 8], dtype, &CPU)?;
            let other = x.ones_like()?;
            let ptr = x.storage_base_ptr();
            let id = x.id();
            let y = add_owned(x, other.clone())?;
            assert_eq!(y.storage_base_ptr(), ptr);
            assert_ne!(y.id(), id);
            assert_eq!(y.to_dtype(DType::F64)?.to_vec::<f64>()?, [2.; 64]);
            let delta = y.ones_like()?;
            let ptr = delta.storage_base_ptr();
            let z = add_delta(&y, delta)?;
            assert_eq!(z.storage_base_ptr(), ptr);
            assert_eq!(z.to_dtype(DType::F64)?.to_vec::<f64>()?, [3.; 64]);
            assert_eq!(y.to_dtype(DType::F64)?.to_vec::<f64>()?, [2.; 64]);
            let delta = other.ones_like()?;
            let ptr = delta.storage_base_ptr();
            let total = add_owned(other.clone(), delta)?;
            assert_eq!(total.storage_base_ptr(), ptr);
            assert_eq!(other.to_dtype(DType::F64)?.to_vec::<f64>()?, [1.; 64]);
        }
        Ok(())
    }

    #[test]
    fn shared_handles_views_and_upgraded_weak_observers_block_transfer() -> Result<()> {
        let x = Tensor::ones(8, DType::F64, &CPU)?;
        let y = x.ones_like()?;
        let output = add_owned(x.clone(), y.clone())?;
        assert!(!output.same_storage(&x) && !output.same_storage(&y));
        let view = x.narrow(0, 0, 8)?;
        let weak = y.weak_storage();
        let pinned = weak.upgrade().unwrap();
        let y_ptr = y.storage_base_ptr();
        let output = add_owned(x, y)?;
        assert_ne!(output.storage_base_ptr(), y_ptr);
        assert!(!output.same_storage(&view));
        assert_eq!(view.to_vec::<f64>()?, [1.; 8]);
        let Storage::Cpu(data) = pinned.as_ref();
        assert_eq!(f64::cpu_storage_as_slice(data)?, [1.; 8]);
        assert_eq!(output.to_vec::<f64>()?, [2.; 8]);
        Ok(())
    }

    #[test]
    fn irregular_destinations_fall_back_and_dense_sources_honor_offsets() -> Result<()> {
        let view = Tensor::from_slice(&[0f64, 1., 2., 3., 4., 5.], 6, &CPU)?.narrow(0, 1, 4)?;
        let delta = view.ones_like()?;
        let ptr = delta.storage_base_ptr();
        let merged = add_delta(&view, delta)?;
        assert_eq!(merged.storage_base_ptr(), ptr);
        assert_eq!(merged.to_vec::<f64>()?, [2., 3., 4., 5.]);
        let broadcast = Tensor::full(3f64, (), &CPU)?.broadcast_as([2, 2])?;
        let transpose = view.reshape([2, 2])?.t()?;
        let total = add_owned(broadcast, transpose)?;
        assert_eq!(total.to_vec::<f64>()?, [4., 6., 5., 7.]);
        assert!(total.is_contiguous());
        let empty = Tensor::zeros([0, 3], DType::F32, &CPU)?;
        assert_eq!(add_delta(&empty, empty.ones_like()?)?.dims(), [0, 3]);
        Ok(())
    }

    #[test]
    fn tracked_values_preserve_both_reverse_edges_and_add_errors() -> Result<()> {
        let df = grad(|x| add_owned(x.square()?, x.mul_scalar(3f64)?));
        let x = Tensor::full(2f64, (), &CPU)?;
        assert_eq!(df(&x)?.to_scalar::<f64>()?, 7.);
        assert_eq!(grad(df)(&x)?.to_scalar::<f64>()?, 2.);
        let y = Tensor::ones(2, DType::F32, &CPU)?;
        for invalid in [y, x.to_dtype(DType::F32)?] {
            let expected = x.add(&invalid).unwrap_err().to_string();
            let actual = add_delta(&x, invalid.clone()).unwrap_err().to_string();
            assert_eq!(actual, expected);
            assert_eq!(
                add_owned(x.clone(), invalid).unwrap_err().to_string(),
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn delta_addition_preserves_signed_zero_and_ieee_classification() -> Result<()> {
        let previous = Tensor::from_slice(&[-0f64, 0., 1., f64::INFINITY, f64::NAN], 5, &CPU)?;
        let delta =
            Tensor::from_slice(&[-0f64, -0., f64::INFINITY, f64::NEG_INFINITY, 1.], 5, &CPU)?;
        let expected = previous.add(&delta)?.to_vec::<f64>()?;
        let actual = add_delta(&previous, delta)?.to_vec::<f64>()?;
        for (a, b) in actual.iter().zip(expected) {
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
        }
        Ok(())
    }
}
