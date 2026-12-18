//! Checked offsets for functional indexing. No typed data vectors are
//! materialized between the source tensors and the final aligned output.
use crate::Storage;
use crate::backend::native::CpuElement;
use crate::backend::native::adapter::{native_input, native_output, parts};
use crate::backend::native::storage::copy_logical;
use crate::tensor::ops::element::BinaryElement;
use crate::{BinaryOp, Error, LayoutRef, Result};
use crate::{CpuStorage, CpuStorageRef};
use crate::{PrimitiveOp, primitives};

use crate::OpParams;
use crate::tensor::ops::with_op_scalar;

cpu_kernels! { KERNELS;
    ALL => [
        SliceAssign: Structured(|[x, src], OpParams::Slice(indices), _shape|
            primitives::SliceAssign.eager([x, src], indices)),
        SliceFill: Structured(|[x], OpParams::SliceFill { indices, value }, _shape|
            with_op_scalar!(*value, |v| primitives::SliceFill.eager([x], (indices, v)))),
        GatherNd: Structured(binary),
        ScatterNd: Structured(|[x, indices, src], OpParams::ScatterNd { add }, _shape|
            primitives::ScatterNd.eager([x, indices, src], *add)),
        SelectAssign: Structured(triple_axis),
        RepeatInterleaveCounts: Structured(pair_axis),
        Take: Composite,
        RepeatDim: Composite,
        RepeatInterleave: Composite,
        RollDims: Composite,
        AdvancedIndex: Composite,
    ],
}

/// Read integer coordinates exactly, including large signed labels.
fn coordinate(values: CpuStorageRef<'_>, offset: usize) -> Result<i64> {
    macro_rules! read {
        ($v:expr) => {
            $v.get(offset)
                .copied()
                .map(i64::from)
                .ok_or(Error::StorageOutOfBounds)
        };
    }
    match values {
        CpuStorageRef::U8(v) => read!(v),
        CpuStorageRef::U32(v) => read!(v),
        CpuStorageRef::I16(v) => read!(v),
        CpuStorageRef::I32(v) => read!(v),
        CpuStorageRef::I64(v) => read!(v),
        _ => Err(Error::UnsupportedDTypeForOp {
            op: "index",
            dtype: values.dtype(),
        }),
    }
}

macro_rules! dispatch {
    ($storage:expr, |$values:ident| $body:expr) => {
        match $storage.as_ref() {
            CpuStorageRef::U8($values) => $body,
            CpuStorageRef::U32($values) => $body,
            CpuStorageRef::I16($values) => $body,
            CpuStorageRef::I32($values) => $body,
            CpuStorageRef::I64($values) => $body,
            CpuStorageRef::BF16($values) => $body,
            CpuStorageRef::F16($values) => $body,
            CpuStorageRef::F32($values) => $body,
            CpuStorageRef::F64($values) => $body,
        }
    };
}

fn select(
    source: &CpuStorage,
    offsets: impl ExactSizeIterator<Item = Result<usize>>,
) -> Result<CpuStorage> {
    fn gather<T: CpuElement>(
        data: &[T],
        offsets: impl ExactSizeIterator<Item = Result<usize>>,
    ) -> Result<CpuStorage> {
        T::try_into_cpu_storage_iter(
            offsets.map(|offset| data.get(offset?).copied().ok_or(Error::StorageOutOfBounds)),
        )
    }
    dispatch!(source, |values| gather(values, offsets))
}

/// The destination offsets address a compact logical copy. Aliased and
/// overlapping input layouts remain read-only throughout the operation.
fn update(
    target: &CpuStorage,
    layout: LayoutRef<'_>,
    offsets: impl Iterator<Item = Result<usize>>,
    source: &CpuStorage,
    source_layout: LayoutRef<'_>,
    add: bool,
) -> Result<CpuStorage> {
    fn write<T: crate::backend::native::IntoCpuStorageBuffer + BinaryElement>(
        values: &[T],
        layout: LayoutRef<'_>,
        offsets: impl Iterator<Item = Result<usize>>,
        source: &CpuStorage,
        source_layout: LayoutRef<'_>,
        add: bool,
    ) -> Result<CpuStorage> {
        let source = T::cpu_storage_as_slice(source)?;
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
        Ok(T::into_cpu_storage_buffer(output))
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
    match data {
        Storage::Cpu(s) => coordinate(s.as_ref(), offset),
        #[cfg(feature = "cuda")]
        Storage::Cuda(_) => Err(crate::Error::DeviceMismatch),
    }
});

cpu_kernels!(@bind internal_kernel Select<F: ExactSizeIterator<Item = Result<usize>>> (x, offsets, shape) {
    native_output((select(native_input(x).storage, offsets)?, shape))
});

cpu_kernels!(@bind internal_kernel Update<F: Iterator<Item = Result<usize>>> (x, offsets, source, add) {
    let (a, l) = parts(x);
    let (b, r) = parts(source);
    native_output((
        update(a, l, offsets, b, r, add)?,
        x.shape().clone(),
    ))
});
