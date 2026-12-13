//! Eager loops run callbacks per step. Staged scans trace one closed region.
use super::{Expr, IndexAction, Primitive, TensorSpec};
use crate::{Device, Error, Result, Shape, Tensor};

/// The output signature describes one step, before adding the sequence axis.
#[derive(Clone, Debug, Default)]
pub struct ScanOptions {
    /// If specified this must match the leading dimension of xs.
    pub length: Option<usize>,
    /// Visit the last element first, retaining the original order in ys.
    pub reverse: bool,
    /// Inferred from the first result, or from init for an empty sequence.
    pub output_spec: Option<TensorSpec>,
}

fn invalid(op: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { op, reason }
}

fn leading(size: usize, lane: &Shape) -> Shape {
    let mut dims = Vec::with_capacity(lane.rank() + 1);
    dims.push(size);
    dims.extend_from_slice(lane.dims());
    dims.into()
}

fn indices(start: usize, end: usize) -> Result<Tensor> {
    let end = i64::try_from(end).map_err(|_| Error::ShapeElementCountOverflow)?;
    Tensor::arange(start as i64, end, &Device::Cpu)
}

mod private {
    use super::*;
    pub trait Ops: Clone {
        fn signature(&self) -> TensorSpec;
        fn staged(
            &self,
            _xs: &Self,
            _lane: &Shape,
            _n: usize,
            _options: &ScanOptions,
            _f: &mut impl FnMut(&Self, &Self) -> Result<(Self, Self)>,
        ) -> Option<Result<(Self, Self)>> {
            None
        }
        fn check_peer(&self, other: &Self) -> Result<()>;
        fn element(&self, index: usize, lane: &Shape) -> Result<Self>;
        fn empty(&self, spec: &TensorSpec) -> Result<Self>;
        fn singleton(&self, shape: &Shape) -> Result<Self>;
        fn append(
            &self,
            other: &Self,
            shape: &Shape,
            left: &Tensor,
            right: &Tensor,
            axis: usize,
        ) -> Result<Self>;
        fn direct_stack(_values: &[Self], _axis: usize) -> Option<Result<Self>> {
            None
        }
    }

    impl Ops for Tensor {
        fn signature(&self) -> TensorSpec {
            TensorSpec::of(self)
        }
        fn check_peer(&self, _: &Self) -> Result<()> {
            Ok(())
        }
        fn element(&self, index: usize, lane: &Shape) -> Result<Self> {
            self.index_select(&indices(index, index + 1)?, 0)?
                .reshape(lane)
        }
        fn empty(&self, spec: &TensorSpec) -> Result<Self> {
            Tensor::zeros(leading(0, &spec.shape), spec.dtype, &spec.device)
        }
        fn singleton(&self, shape: &Shape) -> Result<Self> {
            self.reshape(shape)
        }
        fn append(
            &self,
            other: &Self,
            shape: &Shape,
            left: &Tensor,
            right: &Tensor,
            axis: usize,
        ) -> Result<Self> {
            let zero = Primitive::Scalar(-0., self.dtype())
                .execute(&[])?
                .broadcast_as(shape)?;
            zero.index_add(left, self, axis)?
                .index_add(right, other, axis)
        }
        fn direct_stack(values: &[Self], axis: usize) -> Option<Result<Self>> {
            values
                .iter()
                .all(|v| !v.requires_grad())
                .then(|| Tensor::stack(&values.iter().collect::<Vec<_>>(), axis))
        }
    }

    impl Ops for Expr {
        fn staged(
            &self,
            xs: &Self,
            lane: &Shape,
            n: usize,
            options: &ScanOptions,
            f: &mut impl FnMut(&Self, &Self) -> Result<(Self, Self)>,
        ) -> Option<Result<(Self, Self)>> {
            Some(self.trace_scan(
                xs,
                lane,
                n,
                options.reverse,
                options.output_spec.as_ref(),
                f,
            ))
        }
        fn signature(&self) -> TensorSpec {
            self.spec().clone()
        }
        fn check_peer(&self, other: &Self) -> Result<()> {
            self.check_scan_peer(other)
        }
        fn element(&self, index: usize, lane: &Shape) -> Result<Self> {
            self.index_select(&indices(index, index + 1)?, 0)?
                .reshape(lane)
        }
        fn empty(&self, spec: &TensorSpec) -> Result<Self> {
            self.bind(Primitive::Scalar(0., spec.dtype), &[])?
                .broadcast_as(leading(0, &spec.shape))
        }
        fn singleton(&self, shape: &Shape) -> Result<Self> {
            self.reshape(shape)
        }
        fn append(
            &self,
            other: &Self,
            shape: &Shape,
            left: &Tensor,
            right: &Tensor,
            axis: usize,
        ) -> Result<Self> {
            let left = IndexAction::placement(shape, left, axis)?;
            let right = IndexAction::placement(shape, right, axis)?;
            let base = self.bind(Primitive::Index(left), &[self])?;
            self.bind(Primitive::IndexedAdd(right), &[&base, other])
        }
    }
}

/// Values accepted by static loops. Both Tensor and Expr implement this trait.
pub trait ScanValue: private::Ops {}
impl ScanValue for Tensor {}
impl ScanValue for Expr {}

// Grow disjoint contiguous runs in pairs. Successive full-length scatter
// updates would retain quadratic intermediate storage in a differentiated scan.
pub(crate) fn stack<T: ScanValue>(mut values: Vec<T>, lane: &Shape, axis: usize) -> Result<T> {
    if let Some(stacked) = T::direct_stack(&values, axis) {
        return stacked;
    }
    let stacked = |count| {
        let mut dims = lane.dims().to_vec();
        dims.insert(axis, count);
        Shape::from(dims)
    };
    let one = stacked(1);
    for value in &mut values {
        *value = value.singleton(&one)?;
    }
    while values.len() > 1 {
        let mut merged = Vec::with_capacity(values.len().div_ceil(2));
        let mut runs = values.into_iter();
        while let Some(left) = runs.next() {
            let Some(right) = runs.next() else {
                merged.push(left);
                break;
            };
            let split = left.signature().shape.dims()[axis];
            let count = split + right.signature().shape.dims()[axis];
            merged.push(left.append(
                &right,
                &stacked(count),
                &indices(0, split)?,
                &indices(split, count)?,
                axis,
            )?);
        }
        values = merged;
    }
    values.pop().ok_or(Error::EmptyTensorList)
}

/// Run body(index, carry) for the half-open integer range lower..upper.
/// Bounds are static and a reversed or empty range returns init unchanged.
/// This host-index API unrolls Expr calls. Use [Expr::fori_loop] for a
/// symbolic scalar index and a single traced region.
pub fn fori_loop<T: ScanValue>(
    lower: isize,
    upper: isize,
    mut body: impl FnMut(isize, &T) -> Result<T>,
    init: &T,
) -> Result<T> {
    init.check_peer(init)?;
    let spec = init.signature();
    let mut carry = init.clone();
    for i in lower..upper {
        let next = body(i, &carry)?;
        init.check_peer(&next)?;
        if next.signature() != spec {
            return Err(invalid(
                "fori_loop",
                "carry shape, dtype and device must match init",
            ));
        }
        carry = next;
    }
    Ok(carry)
}

/// Scan the leading axis of xs in order. The empty result uses init's
/// signature. See [scan_with] to specify a different per-step signature.
pub fn scan<T: ScanValue>(
    f: impl FnMut(&T, &T) -> Result<(T, T)>,
    init: &T,
    xs: &T,
) -> Result<(T, T)> {
    scan_with(f, init, xs, ScanOptions::default())
}

/// Run (carry, output) = f(carry, x) for each leading-axis slice. The body
/// runs per eager step, traces once for Expr, and never runs for length zero.
pub fn scan_with<T: ScanValue>(
    mut f: impl FnMut(&T, &T) -> Result<(T, T)>,
    init: &T,
    xs: &T,
    options: ScanOptions,
) -> Result<(T, T)> {
    init.check_peer(xs)?;
    let input = xs.signature();
    let Some((&n, dimensions)) = input.shape.dims().split_first() else {
        return Err(invalid("scan", "xs must have a leading sequence axis"));
    };
    if options.length.is_some_and(|requested| requested != n) {
        return Err(invalid(
            "scan",
            "length must match the leading dimension of xs",
        ));
    }
    let expected = init.signature();
    let mut carry = init.clone();
    let mut spec = options.output_spec.clone();
    if n == 0 {
        let empty = init.empty(spec.as_ref().unwrap_or(&expected))?;
        return Ok((carry, empty));
    }
    let lane = Shape::from(dimensions);
    if let Some(result) = init.staged(xs, &lane, n, &options, &mut f) {
        return result;
    }
    let mut outputs = Vec::new();
    outputs
        .try_reserve_exact(n)
        .map_err(|_| Error::ShapeElementCountOverflow)?;
    for step in 0..n {
        let i = if options.reverse { n - 1 - step } else { step };
        let (next, value) = f(&carry, &xs.element(i, &lane)?)?;
        init.check_peer(&next)?;
        init.check_peer(&value)?;
        if next.signature() != expected {
            return Err(invalid(
                "scan",
                "carry shape, dtype and device must match init",
            ));
        }
        let actual = value.signature();
        if spec.get_or_insert_with(|| actual.clone()) != &actual {
            return Err(invalid(
                "scan",
                "output shape, dtype and device must match the step signature",
            ));
        }
        outputs.push(value);
        carry = next;
    }
    if options.reverse {
        outputs.reverse();
    }
    let result = stack(outputs, &spec.expect("nonempty scan").shape, 0)?;
    Ok((carry, result))
}
