//! Whole-operand kernels preserve individual layouts and optional operands.
use super::{KernelDef, KernelDispatch, native::kernels::spectral};
use crate::tensor::ops::Transform;
use crate::{DType, Error, FftNorm, OpId, OpParams, OpResult, OutputSpec, Result, Shape, Tensor};

use crate::tensor::{native_input, native_output};
fn norm(x: &Tensor) -> Result<Tensor> {
    let a = native_input(x);
    native_output((a.storage.norm(a.layout)?, Shape::from(())))
}

fn dot(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    let (a, b) = (native_input(x), native_input(y));
    let values = a.storage.dot(a.layout, b.storage, b.layout)?;
    native_output((values, Shape::from(())))
}

fn matmul(x: &Tensor, y: &Tensor, shape: Shape) -> Result<Tensor> {
    if native_input(x).storage.matmul_requires_f32(x.dims()[1]) {
        if shape.dims().contains(&0) || x.dims()[1] == 0 {
            return Tensor::zeros(shape, x.dtype(), x.device());
        }
        return matmul(&x.to_dtype(DType::F32)?, &y.to_dtype(DType::F32)?, shape)?
            .to_dtype(x.dtype());
    }
    let (a, b) = (native_input(x), native_input(y));
    let values = a.storage.matmul(a.layout, b.storage, b.layout)?;
    native_output((values, shape))
}

fn transform(
    x: &Tensor,
    id: OpId,
    dim: isize,
    n: Option<usize>,
    norm: FftNorm,
    shape: Shape,
) -> Result<Tensor> {
    let kind = Transform::for_op(id).ok_or(Error::UnsupportedBackendOperation { op: id.name() })?;
    let axis = crate::tensor::resolve_axis(dim, x.rank() - usize::from(kind.complex_input()))?;
    let length = if kind == Transform::OneSided {
        n.unwrap_or(x.dims()[axis])
    } else {
        shape.dims()[axis]
    };
    spectral::transform(native_input(x), shape.into_dims(), axis, length, norm, kind)
        .and_then(native_output)
}

// The CPU table names one selector per operation. A missing binding fails
// compilation, and each pattern accepts only its declared parameter type.
macro_rules! structured_kernels {
    (|$xs:ident, $shape:ident, $id:ident| $($key:ident, $params:pat => $body:expr;)+) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum StructuredKernel { $($key,)+ }

        impl KernelDef {
            pub(crate) fn dispatch_structured(
                &self,
                $xs: &[&Tensor],
                params: &OpParams,
                expected: &OutputSpec,
            ) -> Result<OpResult> {
                let $id = self.id;
                let KernelDispatch::Structured(kernel) = self.dispatch else {
                    return Err(Error::UnsupportedBackendOperation { op: $id.name() });
                };
                let $shape = || expected.tensors.first()
                    .and_then(|t| t.concrete())
                    .map(|t| t.shape)
                    .ok_or(Error::InvalidArgument {
                        op: $id.name(),
                        reason: "expected a concrete output",
                    });
                match (kernel, params) {
                    $((StructuredKernel::$key, $params) => $body.map(Into::into),)+
                    _ => Err(Error::InvalidArgument {
                        op: $id.name(),
                        reason: "invalid kernel parameters",
                    }),
                }
            }
        }
    }
}

structured_kernels! { |xs, shape, id|
    Matmul, OpParams::None => matmul(xs[0], xs[1], shape()?);
    Norm, OpParams::None => norm(xs[0]);
    Dot, OpParams::None => dot(xs[0], xs[1]);
    NormL1, OpParams::None => xs[0].run_norm_l1();
    Outer, OpParams::None => xs[0].run_outer(xs[1]);
    Addmm, OpParams::Coefficients { alpha, beta } => xs[0].run_addmm(xs[1], xs[2], *alpha, *beta);
    Addmv, OpParams::Coefficients { alpha, beta } => xs[0].run_addmv(xs[1], xs[2], *alpha, *beta);
    Addr, OpParams::Coefficients { alpha, beta } => xs[0].run_addr(xs[1], xs[2], *alpha, *beta);
    Gram, OpParams::Transpose(transpose) => xs[0].run_gram(*transpose);
    SymmetricMatmul, OpParams::Upper { upper } => xs[0].run_symmetric_matmul(xs[1], *upper);
    SymmetricMv, OpParams::Upper { upper } => xs[0].run_symmetric_mv(xs[1], *upper);
    TriangularSolve, OpParams::Triangle { upper, unit_diagonal } =>
        xs[0].run_triangular_solve(xs[1], *upper, *unit_diagonal);
    SymmetricRank1Update, OpParams::RankUpdate { alpha, beta, upper } =>
        xs[0].run_symmetric_rank1_update(xs[1], *alpha, *beta, *upper);
    SymmetricRank2Update, OpParams::RankUpdate { alpha, beta, upper } =>
        xs[0].run_symmetric_rank2_update(xs[1], xs[2], *alpha, *beta, *upper);
    GramUpdate, OpParams::GramUpdate { transpose, alpha, beta, upper } =>
        xs[0].run_gram_update(xs[1], *transpose, *alpha, *beta, *upper);
    SymmetricRank2kUpdate, OpParams::GramUpdate { transpose, alpha, beta, upper } =>
        xs[0].run_symmetric_rank2k_update(xs[1], xs[2], *transpose, *alpha, *beta, *upper);
    Baddbmm, OpParams::Coefficients { alpha, beta } =>
        xs[0].run_baddbmm(xs[1], xs[2], *alpha, *beta);
    Addbmm, OpParams::Coefficients { alpha, beta } =>
        xs[0].run_addbmm(xs[1], xs[2], *alpha, *beta);
    SymmetricMatmulWithSide, OpParams::Symmetric { upper, side } =>
        xs[0].run_symmetric_matmul_with_side(xs[1], *upper, *side);
    TriangularMatmul, OpParams::Triangle { upper, unit_diagonal } =>
        xs[0].run_triangular_matmul(xs[1], *upper, *unit_diagonal);
    TriangularMatmulWithOptions, OpParams::Triangular { options } =>
        xs[0].run_triangular_matmul_with_options(xs[1], *options);
    TriangularMv, OpParams::Triangle { upper, unit_diagonal } =>
        xs[0].run_triangular_mv(xs[1], *upper, *unit_diagonal);
    TriangularSolveWithOptions, OpParams::Triangular { options } =>
        xs[0].run_triangular_solve_with_options(xs[1], *options);
    MatrixCopy, OpParams::MatrixCopy { transpose, alpha } =>
        xs[0].run_matrix_copy(*transpose, *alpha);
    ArgMaxAbs, OpParams::None => xs[0].run_argmax_abs();
    BatchMv, OpParams::Transpose(transpose) => xs[0].run_batch_mv(xs[1], *transpose);
    BatchAddmv, OpParams::BatchAddmv { alpha, beta, transpose } =>
        xs[0].run_batch_addmv(xs[1], xs[2], *alpha, *beta, *transpose);
    BatchTriangularSolve, OpParams::Triangular { options } =>
        xs[0].run_batch_triangular_solve(xs[1], *options);
    BatchTriangularSolveVector, OpParams::Triangular { options } =>
        xs[0].run_batch_triangular_solve_vector(xs[1], *options);
    Fft, OpParams::Fft { dim, n, norm } => transform(xs[0], id, *dim, *n, *norm, shape()?);
    FftComplex, OpParams::Fft { dim, n, norm } => transform(xs[0], id, *dim, *n, *norm, shape()?);
    Ifft, OpParams::Fft { dim, n, norm } => transform(xs[0], id, *dim, *n, *norm, shape()?);
    Rfft, OpParams::Fft { dim, n, norm } => transform(xs[0], id, *dim, *n, *norm, shape()?);
    Irfft, OpParams::Fft { dim, n, norm } => transform(xs[0], id, *dim, *n, *norm, shape()?);
    Stft, OpParams::Stft { options } =>
        spectral::frames(native_input(xs[0]), shape()?.into_dims(), *options, xs.get(1).map(|x|native_input(x))).and_then(native_output);
    MaxPool2d, OpParams::MaxPool { options } => xs[0].run_max_pool2d(*options);
    AdaptiveMaxPool2d, OpParams::Size2d { size, layout } =>
        xs[0].run_adaptive_max_pool2d(*size, *layout);
    Interpolate1d, OpParams::Resize1d { size, options } =>
        xs[0].run_interpolate1d(*size, *options);
    Interpolate2d, OpParams::Resize2d { size, options } =>
        xs[0].run_interpolate2d(*size, *options);
    Fold, OpParams::Fold { dim, output_size, step } =>
        xs[0].run_fold(crate::tensor::resolve_axis(*dim, xs[0].rank().saturating_sub(1))?, *output_size, *step);
    Fold2d, OpParams::Fold2d { output_size, kernel_size, options } =>
        xs[0].run_fold2d(*output_size, *kernel_size, *options);
    AvgPool2d, OpParams::AvgPool { options, count_include_pad } =>
        xs[0].run_avg_pool2d(*options, *count_include_pad);
    AdaptiveAvgPool2d, OpParams::Size2d { size, layout } =>
        xs[0].run_adaptive_avg_pool2d(*size, *layout);
    GridSample2d, OpParams::Grid { options } => xs[0].run_grid_sample_2d(xs[1], *options);
    Conv1d, OpParams::Conv1d { options } => xs[0].run_conv1d(xs[1], xs.get(2).copied(), *options);
    Conv2d, OpParams::Conv2d { options } => xs[0].run_conv2d(xs[1], xs.get(2).copied(), *options);
    ConvTranspose1d, OpParams::Conv1d { options } =>
        xs[0].run_conv_transpose1d(xs[1], xs.get(2).copied(), *options);
    ConvTranspose2d, OpParams::Conv2d { options } =>
        xs[0].run_conv_transpose2d(xs[1], xs.get(2).copied(), *options);
}
