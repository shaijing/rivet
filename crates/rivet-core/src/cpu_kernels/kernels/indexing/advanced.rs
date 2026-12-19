//! Checked offsets for functional indexing. No typed data vectors are
//! materialized between the source tensors and the final aligned output.
use crate::cpu_kernels::CpuElement;
use crate::cpu_kernels::adapter::{native_input, native_output, parts};
use crate::cpu_kernels::storage::copy_logical;
use crate::tensor::ops::element::BinaryElement;
use crate::{BinaryOp, Error, LayoutRef, Result};
use crate::{HostStorage, HostStorageRef};

cpu_kernels! { KERNELS;
    ALL => [
        SliceAssign: Structured(Forward),
        SliceFill: Structured(Forward),
        GatherNd: Structured(Forward),
        ScatterNd: Structured(Forward),
        SelectAssign: Structured(Forward),
        RepeatInterleaveCounts: Structured(Forward),
        Take: Composite,
        RepeatDim: Composite,
        RepeatInterleave: Composite,
        RollDims: Composite,
        AdvancedIndex: Composite,
    ],
}

/// Read integer coordinates exactly, including large signed labels.
fn coordinate(values: HostStorageRef<'_>, offset: usize) -> Result<i64> {
    macro_rules! read {
        ($v:expr) => {
            $v.get(offset)
                .copied()
                .map(i64::from)
                .ok_or(Error::StorageOutOfBounds)
        };
    }
    match values {
        HostStorageRef::U8(v) => read!(v),
        HostStorageRef::U32(v) => read!(v),
        HostStorageRef::I16(v) => read!(v),
        HostStorageRef::I32(v) => read!(v),
        HostStorageRef::I64(v) => read!(v),
        _ => Err(Error::UnsupportedDTypeForOp {
            op: "index",
            dtype: values.dtype(),
        }),
    }
}

macro_rules! dispatch {
    ($storage:expr, |$values:ident| $body:expr) => {
        match $storage.as_ref() {
            HostStorageRef::U8($values) => $body,
            HostStorageRef::U32($values) => $body,
            HostStorageRef::I16($values) => $body,
            HostStorageRef::I32($values) => $body,
            HostStorageRef::I64($values) => $body,
            HostStorageRef::BF16($values) => $body,
            HostStorageRef::F16($values) => $body,
            HostStorageRef::F32($values) => $body,
            HostStorageRef::F64($values) => $body,
        }
    };
}

fn select(
    source: &HostStorage,
    offsets: impl ExactSizeIterator<Item = Result<usize>>,
) -> Result<HostStorage> {
    fn gather<T: CpuElement>(
        data: &[T],
        offsets: impl ExactSizeIterator<Item = Result<usize>>,
    ) -> Result<HostStorage> {
        T::try_into_host_storage_iter(
            offsets.map(|offset| data.get(offset?).copied().ok_or(Error::StorageOutOfBounds)),
        )
    }
    dispatch!(source, |values| gather(values, offsets))
}

/// The destination offsets address a compact logical copy. Aliased and
/// overlapping input layouts remain read-only throughout the operation.
fn update(
    target: &HostStorage,
    layout: LayoutRef<'_>,
    offsets: impl Iterator<Item = Result<usize>>,
    source: &HostStorage,
    source_layout: LayoutRef<'_>,
    add: bool,
) -> Result<HostStorage> {
    fn write<T: crate::cpu_kernels::IntoHostStorageBuffer + BinaryElement>(
        values: &[T],
        layout: LayoutRef<'_>,
        offsets: impl Iterator<Item = Result<usize>>,
        source: &HostStorage,
        source_layout: LayoutRef<'_>,
        add: bool,
    ) -> Result<HostStorage> {
        let source = T::host_storage_as_slice(source)?;
        let mut output = copy_logical(values, layout)?;
        for (target, src) in offsets.zip(source_layout.strided_index()) {
            let dst = output
                .as_mut_slice()
                .get_mut(target?)
                .ok_or(Error::StorageOutOfBounds)?;
            let value = *source.get(src).ok_or(Error::StorageOutOfBounds)?;
            *dst = if add {
                T::apply(BinaryOp::Add, *dst, value)?
            } else {
                value
            };
        }
        Ok(T::into_host_storage_buffer(output))
    }
    dispatch!(target, |values| write(
        values,
        layout,
        offsets,
        source,
        source_layout,
        add
    ))
}

cpu_kernels!(@bind internal_kernel Coordinate (data, offset) {
    coordinate(data.host()?.as_ref(),offset)
});

cpu_kernels!(@bind internal_kernel Select<F: ExactSizeIterator<Item = Result<usize>>> (x, offsets, shape) {
    native_output((select(native_input(x)?.storage, offsets)?, shape))
});

cpu_kernels!(@bind internal_kernel Update<F: Iterator<Item = Result<usize>>> (x, offsets, source, add) {
    let (a, l) = parts(x)?;
    let (b, r) = parts(source)?;
    native_output((
        update(a, l, offsets, b, r, add)?,
        x.shape().clone(),
    ))
});
