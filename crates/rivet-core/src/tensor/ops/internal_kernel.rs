//! Internal kernel contracts for validated operands. Keep iterators and
//! callbacks generic so offsets and output buffers can be consumed directly.
use super::{Order, Outputs, Tolerance, typed::KernelSpec};
use crate::backend::dispatch::Dispatch;
use crate::{ExactOutput, PadMode, Result, Shape, Storage, Tensor, TensorElement};

macro_rules! internal_kernel {
    ($op:ident, $device:expr, fn $name:ident <$lt:lifetime $(, $ty:ident : $bound:path)?> ($($arg:ident: $type:ty),+) -> $out:ty) => {
        pub(crate) struct $op $(<$ty>(std::marker::PhantomData<$ty>))?;
        impl $(<$ty: $bound>)? KernelSpec for $op $(<$ty>)? {
            type Args<$lt> = ($($type,)+);
            type Return = $out;
        }
        crate::backend::dispatch::bind!(@internal_kernel $op [$($ty: $bound)?], $name);
        #[inline]
        pub(super) fn $name<$lt $(, $ty: $bound)?>($($arg:$type),+) -> $out {
            <$op $(<$ty>)? as Dispatch>::run($device, ($($arg,)+))
        }
    };
}

internal_kernel!(Coordinate, &data.device(),
    fn coordinate<'a>(data: &'a Storage, offset: usize) -> Result<i64>
);
internal_kernel!(Select, x.device(),
    fn select<'a, F: ExactSizeIterator<Item = Result<usize>>>(
        x: &'a Tensor, offsets: F, shape: Shape
    ) -> Result<Tensor>
);
internal_kernel!(Update, x.device(),
    fn update<'a, F: Iterator<Item = Result<usize>>>(
        x: &'a Tensor, offsets: F, source: &'a Tensor, add: bool
    ) -> Result<Tensor>
);
internal_kernel!(FeatureNorm, x.device(),
    fn feature_norm<'a>(
        x: &'a Tensor, width: usize, weight: Option<&'a Tensor>, bias: Option<&'a Tensor>, eps: f64, center: bool
    ) -> Result<Tensor>
);
internal_kernel!(Pad, x.device(),
    fn pad<'a>(
        x: &'a Tensor, shape: Shape, widths: &'a [(usize, usize)], mode: PadMode
    ) -> Result<Tensor>
);
internal_kernel!(PadConstant, x.device(),
    fn pad_constant<'a, T: TensorElement>(
        x: &'a Tensor, shape: Shape, widths: &'a [(usize, usize)], value: T
    ) -> Result<Tensor>
);
internal_kernel!(OrderRows, x.device(),
    fn order<'a>(
        x: &'a Tensor, dim: usize, op: Order, outputs: Outputs, shape: Shape
    ) -> Result<(Tensor, Option<Tensor>)>
);
internal_kernel!(ArgsortLastDim, x.device(),
    fn argsort_last_dim<'a>(x: &'a Tensor, descending: bool) -> Result<Tensor>
);
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum Classification {
    Nan,
    Infinite,
    Finite,
}
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum Logic {
    And,
    Or,
    Xor,
}

internal_kernel!(Classify, x.device(),
    fn classify<'a>(x: &'a Tensor, predicate: Classification) -> Result<Tensor>
);
internal_kernel!(ContainsNan, x.device(),
    fn contains_nan<'a>(x: &'a Tensor) -> Result<bool>
);
internal_kernel!(NanToNum, x.device(),
    fn nan_to_num<'a>(
        x: &'a Tensor, nan: f64, posinf: Option<f64>, neginf: Option<f64>
    ) -> Result<Tensor>
);
internal_kernel!(Logical, x.device(),
    fn logical<'a>(x: &'a Tensor, y: &'a Tensor, op: Logic) -> Result<Tensor>
);
internal_kernel!(ReduceTruth, x.device(),
    fn reduce_truth<'a>(x: &'a Tensor, dim: Option<usize>, all: bool, shape: Shape) -> Result<Tensor>
);
internal_kernel!(MaskSelect, x.device(),
    fn mask_select<'a>(x: &'a Tensor, y: &'a Tensor) -> Result<Tensor>
);
internal_kernel!(Argwhere, x.device(),
    fn argwhere<'a>(x: &'a Tensor) -> Result<Tensor>
);
internal_kernel!(VisitLabels, x.device(),
    fn visit_labels<'a, F: FnMut(usize, usize)>(
        x: &'a Tensor, classes: usize, ignore: Option<i64>, visit: F
    ) -> Result<()>
);
internal_kernel!(CompareClose, x.device(),
    fn compare_close<'a>(
        x: &'a Tensor, y: &'a Tensor, tol: Tolerance, out: Option<&'a mut ExactOutput<u8>>
    ) -> Result<bool>
);

// Scalar rotation has no tensor operand from which to infer a device.
pub(crate) struct Givens;
impl KernelSpec for Givens {
    type Args<'a> = (f64, f64);
    type Return = (f64, f64, f64);
}
pub(super) fn givens(a: f64, b: f64) -> (f64, f64, f64) {
    <crate::CpuDevice as super::typed::Kernel<Givens>>::run((a, b))
}
