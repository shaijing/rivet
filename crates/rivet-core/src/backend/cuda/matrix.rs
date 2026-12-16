//! Matrix products and updates built from resident CUDA operations.
use super::kernels::adapter;
use super::{CudaDevice, CudaStorage};
use crate::tensor::ops::typed::{Kernel, KernelSpec};
use crate::tensor::ops::{special, typed};
use crate::{DType, Error, OpId, OpParams, Result, Tensor};
use cubecl::prelude::*;
use cubek_matmul::{
    definition::{MatmulElems, MatmulGlobalElems, MatmulSetupError},
    launch::{Strategy, launch_ref},
};
use cubek_std::InputBinding;

impl Kernel<typed::Matmul> for CudaDevice {
    fn run(([lhs, rhs], (), shape): <typed::Matmul as KernelSpec>::Args<'_>) -> Result<Tensor> {
        matmul(lhs, rhs, shape)
    }
}

impl Kernel<typed::BroadcastMatmul> for CudaDevice {
    fn run(
        ([lhs, rhs], (), shape): <typed::BroadcastMatmul as KernelSpec>::Args<'_>,
    ) -> Result<Tensor> {
        matmul(lhs, rhs, shape)
    }
}

impl Kernel<typed::Dot> for CudaDevice {
    fn run(([x, y], (), ()): <typed::Dot as KernelSpec>::Args<'_>) -> Result<Tensor> {
        x.unsqueeze(0)?.matmul(&y.unsqueeze(1)?)?.reshape(())
    }
}

impl Kernel<typed::Outer> for CudaDevice {
    fn run(([x, y], (), ()): <typed::Outer as KernelSpec>::Args<'_>) -> Result<Tensor> {
        x.unsqueeze(1)?.matmul(&y.unsqueeze(0)?)
    }
}

impl Kernel<typed::NormL1> for CudaDevice {
    fn run(([x], (), ()): <typed::NormL1 as KernelSpec>::Args<'_>) -> Result<Tensor> {
        x.abs()?.sum_all()
    }
}

fn matmul(lhs: &Tensor, rhs: &Tensor, shape: crate::Shape) -> Result<Tensor> {
    let [batch @ .., m, n] = shape.dims() else {
        unreachable!()
    };
    let (m, k, n) = (*m, lhs.dims()[lhs.rank() - 1], *n);
    if shape.checked_elem_count()? == 0 || k == 0 {
        return Tensor::zeros(shape, lhs.dtype(), lhs.device());
    }
    let packed = |x: &Tensor, rows, cols| {
        let mut dims = batch.to_vec();
        dims.extend([rows, cols]);
        CudaStorage::dense(&x.broadcast_as(dims)?)
    };
    let a = packed(lhs, m, k)?;
    let b = packed(rhs, k, n)?;
    let out = CudaStorage::empty(a.device.clone(), shape.checked_elem_count()?, a.dtype)?;
    let client = a.client();
    let dtype = match a.dtype {
        DType::F32 => f32::as_type_native_unchecked(),
        DType::F64 => f64::as_type_native_unchecked(),
        DType::F16 => half::f16::as_type_native_unchecked(),
        DType::BF16 => half::bf16::as_type_native_unchecked(),
        dtype => return Err(Error::UnsupportedMatmulDType { dtype }),
    }
    .storage_type();
    let launch = |strategy| {
        let mut elems = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: dtype,
            rhs: dtype,
            out: dtype,
        });
        launch_ref(
            &strategy,
            &client,
            InputBinding::Normal(a.matrix(m, k), dtype),
            InputBinding::Normal(b.matrix(k, n), dtype),
            out.matrix(m, n),
            &mut elems,
        )
    };
    let strategy = match a.dtype {
        DType::BF16 | DType::F16 => Strategy::SimpleCyclicCmma(Default::default()),
        DType::F64 => Strategy::Naive,
        _ => Strategy::SimpleUnit(Default::default()),
    };
    match launch(strategy) {
        Ok(()) => {}
        Err(MatmulSetupError::Launch(e)) => return Err(Error::Cuda(format!("{e:?}"))),
        Err(_) => launch(Strategy::Naive).map_err(|e| Error::Cuda(format!("{e:?}")))?,
    }
    out.tensor(shape)
}

// BLAS zero coefficients ignore the corresponding operand, including NaNs.
fn scale(x: &Tensor, factor: f64) -> Result<Tensor> {
    if factor == 0.0 {
        return x.zeros_like();
    }
    match x.dtype() {
        DType::F32 => x.mul_scalar(factor as f32),
        DType::F64 => x.mul_scalar(factor),
        DType::F16 => x.mul_scalar(half::f16::from_f64(factor)),
        DType::BF16 => x.mul_scalar(half::bf16::from_f64(factor)),
        dtype => Err(Error::UnsupportedMatmulDType { dtype }),
    }
}

fn update(
    base: &Tensor,
    alpha: f64,
    beta: f64,
    product: impl FnOnce() -> Result<Tensor>,
) -> Result<Tensor> {
    if alpha == 0.0 {
        return scale(base, beta);
    }
    let value = product()?;
    let value = if alpha == 1.0 {
        value
    } else {
        scale(&value, alpha)?
    };
    if beta == 0.0 {
        Ok(value)
    } else if beta == 1.0 {
        value.add(base)
    } else {
        value.add(&scale(base, beta)?)
    }
}

fn batch_mv(a: &Tensor, b: &Tensor, transpose: bool) -> Result<Tensor> {
    let m = if transpose {
        a.transpose(a.rank() - 2, a.rank() - 1)?
    } else {
        a.clone()
    };
    let out = m.broadcast_matmul(&b.unsqueeze(b.rank())?)?;
    out.squeeze(out.rank() - 1)
}

adapter!(
    Addmm,
    ([base, a, b], OpParams::Coefficients { alpha, beta }, _),
    update(base, *alpha, *beta, || a.matmul(b))
);
adapter!(
    Addmv,
    ([base, a, b], OpParams::Coefficients { alpha, beta }, _),
    update(base, *alpha, *beta, || a.mv(b))
);
adapter!(
    Addr,
    ([base, a, b], OpParams::Coefficients { alpha, beta }, _),
    update(base, *alpha, *beta, || a.outer(b))
);
adapter!(
    Gram,
    ([a], OpParams::Transpose(t), _),
    if *t {
        a.t()?.matmul(a)
    } else {
        a.matmul(&a.t()?)
    }
);
adapter!(
    MatrixCopy,
    ([a], OpParams::MatrixCopy { transpose, alpha }, _),
    if *transpose {
        scale(&a.t()?, *alpha)
    } else {
        scale(a, *alpha)
    }
);
adapter!(
    BatchMv,
    ([a, b], OpParams::Transpose(t), _),
    batch_mv(a, b, *t)
);
adapter!(
    BatchAddmv,
    (
        [base, a, b],
        OpParams::BatchAddmv {
            alpha,
            beta,
            transpose
        },
        _
    ),
    update(base, *alpha, *beta, || batch_mv(a, b, *transpose))
);
adapter!(
    Baddbmm,
    ([base, a, b], OpParams::Coefficients { alpha, beta }, _),
    update(base, *alpha, *beta, || a.broadcast_matmul(b))
);
adapter!(
    Addbmm,
    ([base, a, b], OpParams::Coefficients { alpha, beta }, _),
    update(base, *alpha, *beta, || {
        let product = a.broadcast_matmul(b)?;
        let axes: Vec<_> = (0..product.rank() as isize - 2).collect();
        product.sum_dims(&axes, false)
    })
);
