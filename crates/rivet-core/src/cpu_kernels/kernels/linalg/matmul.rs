use super::adapter::broadcast_matmul;
use super::vector::VectorOps;
use crate::cpu_kernels::adapter::{native_input, native_output};
use crate::cpu_kernels::kernels::linalg::{self, Input};
use crate::cpu_kernels::storage::HostStorage;
use crate::cpu_kernels::{AlignedBuffer, AlignedBufferBuilder};
use crate::{DType, Error, LayoutRef, Result, Shape, StridedIndex, Tensor};
use half::f16;

fn norm(x: &Tensor) -> Result<Tensor> {
    let a = native_input(x)?;
    native_output((a.storage.norm(a.layout)?, Shape::from(())))
}

fn dot(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    let (a, b) = (native_input(x)?, native_input(y)?);
    let values = a.storage.dot(a.layout, b.storage, b.layout)?;
    native_output((values, Shape::from(())))
}

fn matmul(x: &Tensor, y: &Tensor, shape: Shape) -> Result<Tensor> {
    if native_input(x)?.storage.matmul_requires_f32(x.dims()[1]) {
        if shape.dims().contains(&0) || x.dims()[1] == 0 {
            return Tensor::zeros(shape, x.dtype(), x.device());
        }
        return matmul(&x.to_dtype(DType::F32)?, &y.to_dtype(DType::F32)?, shape)?
            .to_dtype(x.dtype());
    }
    let (a, b) = (native_input(x)?, native_input(y)?);
    let values = a.storage.matmul(a.layout, b.storage, b.layout)?;
    native_output((values, shape))
}

cpu_kernels! { KERNELS;
    FLOATS => [
        Matmul: TypedStructured(|[x,y], shape| matmul(x, y, shape)),
        BroadcastMatmul: TypedStructured(|[x,y], shape| broadcast_matmul(x, y, shape)),
        Dot: TypedStructured(|[x,y], ()| dot(x, y)),
        Norm: TypedStructured(|[x], ()| norm(x)),
        Mv: Composite,
    ],
}

// gemm 0.19 accumulates in f32 within each depth panel and converts the
// result to f16 between panels. Its minimum panel depth is 512. Wider
// products are promoted to f32 by Tensor before dispatch.
pub(crate) const F16_FULL_ACCUMULATION_DEPTH: usize = 512;

pub(crate) trait MatmulOps: Sized {
    fn matmul_requires_f32(&self, depth: usize) -> bool;
    fn matmul(
        &self,
        lhs_layout: LayoutRef<'_>,
        rhs: &Self,
        rhs_layout: LayoutRef<'_>,
    ) -> Result<Self>;
}

impl MatmulOps for HostStorage {
    fn matmul_requires_f32(&self, depth: usize) -> bool {
        self.dtype() == crate::DType::BF16
            || (self.dtype() == crate::DType::F16 && depth > F16_FULL_ACCUMULATION_DEPTH)
    }

    fn matmul(
        &self,
        lhs_layout: LayoutRef<'_>,
        rhs: &Self,
        rhs_layout: LayoutRef<'_>,
    ) -> Result<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        match (self, rhs) {
            (Self::F32(lhs), Self::F32(rhs)) => Ok(Self::F32(linalg::addmm(
                Input::new(lhs, lhs_layout)?,
                Input::new(rhs, rhs_layout)?,
                None,
                1.0,
                0.0,
            )?)),
            (Self::F64(lhs), Self::F64(rhs)) => Ok(Self::F64(linalg::addmm(
                Input::new(lhs, lhs_layout)?,
                Input::new(rhs, rhs_layout)?,
                None,
                1.0,
                0.0,
            )?)),
            (Self::F16(lhs), Self::F16(rhs)) => {
                Ok(Self::F16(f16_batched(lhs, lhs_layout, rhs, rhs_layout)?))
            }
            _ => Err(Error::UnsupportedMatmulDType {
                dtype: self.dtype(),
            }),
        }
    }
}

pub(crate) fn f16_batched(
    lhs: &[f16],
    lhs_layout: LayoutRef<'_>,
    rhs: &[f16],
    rhs_layout: LayoutRef<'_>,
) -> Result<AlignedBuffer<f16>> {
    let lhs_dims = lhs_layout.dims();
    let rhs_dims = rhs_layout.dims();
    let rank = lhs_dims.len();
    let mismatch = || Error::MatmulShapeMismatch {
        lhs: lhs_dims.to_vec(),
        rhs: rhs_dims.to_vec(),
    };
    if rank < 2 || rhs_dims.len() != rank {
        return Err(mismatch());
    }
    let split = rank - 2;
    let (m, k, n) = (lhs_dims[split], lhs_dims[split + 1], rhs_dims[split + 1]);
    if rhs_dims[split] != k || lhs_dims[..split] != rhs_dims[..split] {
        return Err(mismatch());
    }
    debug_assert!(k <= F16_FULL_ACCUMULATION_DEPTH);
    lhs_layout.validate_for_storage(lhs.len())?;
    rhs_layout.validate_for_storage(rhs.len())?;
    let batch = &lhs_dims[..split];
    let count = crate::Shape::from(batch).checked_elem_count()?;
    let matrix_size = m.checked_mul(n).ok_or(Error::StorageOutOfBounds)?;
    let len = matrix_size
        .checked_mul(count)
        .ok_or(Error::StorageOutOfBounds)?;
    let mut output = AlignedBufferBuilder::new(len)?;
    if len == 0 || k == 0 {
        output.extend_repeated(f16::ZERO, len)?;
        return output.finish().map_err(Into::into);
    }
    let stride = |dim: usize, value: usize| {
        isize::try_from(if dim <= 1 { 0 } else { value })
            .map_err(|_| Error::UnsupportedMatmulLayout)
    };
    let lhs_rs = stride(m, lhs_layout.stride()[split])?;
    let lhs_cs = stride(k, lhs_layout.stride()[split + 1])?;
    let rhs_rs = stride(k, rhs_layout.stride()[split])?;
    let rhs_cs = stride(n, rhs_layout.stride()[split + 1])?;
    let dst_rs = isize::try_from(n).map_err(|_| Error::UnsupportedMatmulLayout)?;
    let lhs_offsets = StridedIndex::new(
        batch,
        &lhs_layout.stride()[..split],
        lhs_layout.start_offset(),
    );
    let rhs_offsets = StridedIndex::new(
        batch,
        &rhs_layout.stride()[..split],
        rhs_layout.start_offset(),
    );
    // SAFETY: input layouts cover all addressed elements, the output spans
    // count disjoint matrices, and read_dst=false initializes every value.
    unsafe {
        output.try_initialize(|dst| {
            for (i, (a, b)) in lhs_offsets.zip(rhs_offsets).enumerate() {
                gemm::gemm(
                    m,
                    n,
                    k,
                    dst.add(i * matrix_size),
                    1,
                    dst_rs,
                    false,
                    lhs.as_ptr().add(a),
                    lhs_cs,
                    lhs_rs,
                    rhs.as_ptr().add(b),
                    rhs_cs,
                    rhs_rs,
                    f16::ZERO,
                    f16::ONE,
                    false,
                    false,
                    false,
                    gemm::Parallelism::Rayon(0),
                );
            }
            true
        });
    }
    output.finish().map_err(Into::into)
}
