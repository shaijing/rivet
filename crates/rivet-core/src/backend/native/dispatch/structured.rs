//! Whole-operand kernels preserve individual layouts and optional operands.
use super::{
    super::kernels::spectral, CpuKernel, KernelDispatch, linear::broadcast_inputs, native_input,
    native_output, spatial,
};
use crate::tensor::ops::{RankOptions, RankUpdate, Transform};
use crate::{
    DType, Error, FftNorm, MatrixSide, OpId, OpParams, OpResult, OutputSpec, Result, Shape, Tensor,
    TriangularOptions,
};

macro_rules! linear {
    ($xs:ident, $id:ident, $fun:ident, $($arg:expr),+) => {
        super::linear::linear!($xs[0].dtype(), $id.name(), $fun, $($arg),+)
    }
}

// Vector operands share the matrix kernel without re-entering Tensor::apply.
fn column(rhs: &Tensor, apply: impl FnOnce(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    if rhs.rank() == 1 {
        apply(&rhs.unsqueeze(1)?)?.squeeze(1)
    } else {
        apply(rhs)
    }
}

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

fn select(xs: &[&Tensor], shape: Shape, axis: usize) -> Result<Tensor> {
    let x = native_input(xs[0]);
    let i = native_input(xs[1]);
    native_output((
        x.storage
            .index_select(x.layout, i.storage, i.layout, axis)?,
        shape,
    ))
}

fn scatter(xs: &[&Tensor], shape: Shape, dim: isize, add: bool) -> Result<Tensor> {
    let x = native_input(xs[0]);
    let i = native_input(xs[1]);
    let y = native_input(xs[2]);
    let axis = xs[0].normalize_axis(dim)?;
    let output = x.storage.scatter(
        x.layout,
        (i.storage, i.layout),
        (y.storage, y.layout),
        axis,
        add,
    )?;
    native_output((output, shape))
}

// The CPU table names one selector per operation. A missing binding fails
// compilation, and each pattern accepts only its declared parameter type.
macro_rules! structured_kernels {
    (|$xs:ident, $shape:ident, $id:ident| $($key:ident, $params:pat => $body:expr;)+) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum StructuredKernel { $($key,)+ }

        impl CpuKernel {
            pub(super) fn structured(
                &self,
                $xs: &[&Tensor],
                params: &OpParams,
                expected: &OutputSpec,
            ) -> Result<OpResult> {
                let $id = self.definition.id;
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
    Embedding, OpParams::None => select(xs, shape()?, 0);
    IndexSelect, OpParams::Dim(d) => select(xs, shape()?, xs[0].normalize_axis(*d)?);
    Gather, OpParams::Dim(d) => {
        let x = native_input(xs[0]);
        let i = native_input(xs[1]);
        let axis = xs[0].normalize_axis(*d)?;
        native_output((x.storage.gather(x.layout, i.storage, i.layout, axis)?, shape()?))
    };
    Scatter, OpParams::Dim(d) => scatter(xs, shape()?, *d, false);
    ScatterAdd, OpParams::Dim(d) => scatter(xs, shape()?, *d, true);
    IndexAdd, OpParams::Dim(d) => {
        let x = native_input(xs[0]);
        let i = native_input(xs[1]);
        let y = native_input(xs[2]);
        let axis = xs[0].normalize_axis(*d)?;
        let output = x.storage.index_add(x.layout, i.storage, i.layout, y.storage, y.layout, axis)?;
        native_output((output, shape()?))
    };
    Flip, OpParams::Dims(dims) => {
        let x = native_input(xs[0]);
        let axes = dims.iter().map(|&d| xs[0].normalize_axis(d)).collect::<Result<Vec<_>>>()?;
        native_output((x.storage.flip(x.layout, &axes)?, shape()?))
    };
    BroadcastMatmul, OpParams::None => super::linear::broadcast_matmul(xs[0], xs[1], shape()?);
    Matmul, OpParams::None => matmul(xs[0], xs[1], shape()?);
    Norm, OpParams::None => norm(xs[0]);
    Dot, OpParams::None => dot(xs[0], xs[1]);
    NormL1, OpParams::None =>
        linear!(xs, id, norm_l1, xs[0]);
    Outer, OpParams::None =>
        linear!(xs, id, outer, xs[0], xs[1], None, 1., 0.);
    Addmm, OpParams::Coefficients { alpha, beta } =>
        linear!(xs, id, addmm, xs[0], xs[1], xs[2], *alpha, *beta);
    Addmv, OpParams::Coefficients { alpha, beta } =>
        linear!(xs, id, addmv, xs[0], xs[1], xs[2], *alpha, *beta);
    Addr, OpParams::Coefficients { alpha, beta } =>
        linear!(xs, id, outer, xs[1], xs[2], Some(xs[0]), *alpha, *beta);
    Gram, OpParams::Transpose(transpose) =>
        linear!(xs, id, gram, xs[0], *transpose);
    SymmetricMatmul, OpParams::Upper { upper } =>
        linear!(xs, id, symmetric, xs[0], xs[1], *upper);
    SymmetricMv, OpParams::Upper { upper } =>
        column(xs[1], |rhs| linear!(xs, id, symmetric, xs[0], rhs, *upper));
    TriangularSolve, OpParams::Triangle { upper, unit_diagonal } =>
        column(xs[1], |rhs| linear!(xs, id, triangular, xs[0], rhs, *upper, *unit_diagonal));
    SymmetricRank1Update, OpParams::RankUpdate { alpha, beta, upper } =>
        linear!(xs, id, rank, xs[0], xs[1], None, RankOptions {
            kind: RankUpdate::One, transpose: false, upper: *upper, alpha: *alpha, beta: *beta,
        });
    SymmetricRank2Update, OpParams::RankUpdate { alpha, beta, upper } =>
        linear!(xs, id, rank, xs[0], xs[1], Some(xs[2]), RankOptions {
            kind: RankUpdate::Two, transpose: false, upper: *upper, alpha: *alpha, beta: *beta,
        });
    GramUpdate, OpParams::GramUpdate { transpose, alpha, beta, upper } =>
        linear!(xs, id, rank, xs[0], xs[1], None, RankOptions {
            kind: RankUpdate::Gram, transpose: *transpose, upper: *upper, alpha: *alpha, beta: *beta,
        });
    SymmetricRank2kUpdate, OpParams::GramUpdate { transpose, alpha, beta, upper } =>
        linear!(xs, id, rank, xs[0], xs[1], Some(xs[2]), RankOptions {
            kind: RankUpdate::TwoK, transpose: *transpose, upper: *upper, alpha: *alpha, beta: *beta,
        });
    Baddbmm, OpParams::Coefficients { alpha, beta } => {
        let (a, b, shape) = broadcast_inputs(xs[1], xs[2], false)?;
        linear!(xs, id, batch, xs[0], &a, &b, shape, *alpha, *beta, false)
    };
    Addbmm, OpParams::Coefficients { alpha, beta } => {
        let (a, b, shape) = broadcast_inputs(xs[1], xs[2], true)?;
        linear!(xs, id, batch, xs[0], &a, &b, shape, *alpha, *beta, true)
    };
    SymmetricMatmulWithSide, OpParams::Symmetric { upper, side } =>
        linear!(xs, id, structured, xs[0], xs[1], TriangularOptions {
            upper: *upper, side: *side, ..Default::default()
        }, false, true);
    TriangularMatmul, OpParams::Triangle { upper, unit_diagonal } =>
        column(xs[1], |rhs| linear!(xs, id, structured, xs[0], rhs, TriangularOptions {
            upper: *upper, unit_diagonal: *unit_diagonal, ..Default::default()
        }, false, false));
    TriangularMatmulWithOptions, OpParams::Triangular { options } =>
        linear!(xs, id, structured, xs[0], xs[1], *options, false, false);
    TriangularMv, OpParams::Triangle { upper, unit_diagonal } =>
        column(xs[1], |rhs| linear!(xs, id, structured, xs[0], rhs, TriangularOptions {
            upper: *upper, unit_diagonal: *unit_diagonal, ..Default::default()
        }, false, false));
    TriangularSolveWithOptions, OpParams::Triangular { options } => if options.side == MatrixSide::Left {
        column(xs[1], |rhs| linear!(xs, id, structured, xs[0], rhs, *options, true, false))
    } else {
        linear!(xs, id, structured, xs[0], xs[1], *options, true, false)
    };
    MatrixCopy, OpParams::MatrixCopy { transpose, alpha } =>
        linear!(xs, id, matrix_copy, xs[0], *transpose, *alpha);
    ArgMaxAbs, OpParams::None =>
        linear!(xs, id, argmax_abs, xs[0]);
    BatchMv, OpParams::Transpose(transpose) =>
        linear!(xs, id, mv, xs[0], xs[1], None, *transpose, 1., 0.);
    BatchAddmv, OpParams::BatchAddmv { alpha, beta, transpose } =>
        linear!(xs, id, mv, xs[1], xs[2], Some(xs[0]), *transpose, *alpha, *beta);
    BatchTriangularSolve, OpParams::Triangular { options } =>
        linear!(xs, id, solve_result, xs[0], xs[1], *options, false);
    BatchTriangularSolveVector, OpParams::Triangular { options } =>
        linear!(xs, id, solve_result, xs[0], xs[1], *options, true);
    Fft, OpParams::Fft { dim, n, norm } => transform(xs[0], id, *dim, *n, *norm, shape()?);
    FftComplex, OpParams::Fft { dim, n, norm } => transform(xs[0], id, *dim, *n, *norm, shape()?);
    Ifft, OpParams::Fft { dim, n, norm } => transform(xs[0], id, *dim, *n, *norm, shape()?);
    Rfft, OpParams::Fft { dim, n, norm } => transform(xs[0], id, *dim, *n, *norm, shape()?);
    Irfft, OpParams::Fft { dim, n, norm } => transform(xs[0], id, *dim, *n, *norm, shape()?);
    Stft, OpParams::Stft { options } =>
        spectral::frames(native_input(xs[0]), shape()?.into_dims(), *options, xs.get(1).map(|x|native_input(x))).and_then(native_output);
    MaxPool2d, OpParams::MaxPool { options } => spatial::pool(xs[0], *options, None);
    AdaptiveMaxPool2d, OpParams::Size2d { size, layout } =>
        spatial::adaptive(xs[0], *size, *layout, false);
    Interpolate1d, OpParams::Resize1d { size, options } =>
        spatial::resize1d(xs[0], *size, *options);
    Interpolate2d, OpParams::Resize2d { size, options } =>
        spatial::resize(xs[0], *size, *options);
    Fold, OpParams::Fold { dim, step, .. } =>
        spatial::fold(xs[0], *dim, shape()?, *step);
    Fold2d, OpParams::Fold2d { output_size, kernel_size, options } =>
        spatial::fold2d(xs[0], *output_size, *kernel_size, *options);
    AvgPool2d, OpParams::AvgPool { options, count_include_pad } =>
        spatial::pool(xs[0], *options, Some(*count_include_pad));
    AdaptiveAvgPool2d, OpParams::Size2d { size, layout } =>
        spatial::adaptive(xs[0], *size, *layout, true);
    GridSample2d, OpParams::Grid { options } => spatial::grid(xs[0], xs[1], *options);
    Conv1d, OpParams::Conv1d { options } => spatial::conv1d(xs[0], xs[1], xs.get(2).copied(), *options, false);
    Conv2d, OpParams::Conv2d { options } => spatial::conv(xs[0], xs[1], xs.get(2).copied(), *options, false);
    ConvTranspose1d, OpParams::Conv1d { options } =>
        spatial::conv1d(xs[0], xs[1], xs.get(2).copied(), *options, true);
    ConvTranspose2d, OpParams::Conv2d { options } =>
        spatial::conv(xs[0], xs[1], xs.get(2).copied(), *options, true);
}
