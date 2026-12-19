//! Structured control flow. Callbacks build closed regions once, including
//! for an empty range. Runtime values never decide the traced graph.

use std::sync::Arc;

use crate::{
    DType, Device, Result, Tensor, TensorSpec, TransformContext as Trace,
    ir::{
        control::{Control, Region, RegionPrimitive, verify_carry},
        invalid,
    },
};

/// A tensor tree whose structure is preserved across a control-flow edge.
pub trait LoopValue: Sized {
    fn leaves(&self) -> Vec<Tensor>;
    /// Compare container structure independently of tensor metadata.
    fn same_structure(&self, other: &Self) -> bool {
        self.leaves().len() == other.leaves().len()
    }
    fn check_structure(&self, other: &Self) -> Result<()> {
        if self.same_structure(other) {
            Ok(())
        } else {
            Err(invalid("control flow tree structure changed"))
        }
    }
    fn rebuild(&self, it: &mut std::vec::IntoIter<Tensor>) -> Result<Self>;
    fn replace_leaves(&self, values: Vec<Tensor>) -> Result<Self> {
        let mut it = values.into_iter();
        let v = self.rebuild(&mut it)?;
        if it.len() != 0 {
            return Err(invalid("loop output structure mismatch"));
        }
        Ok(v)
    }
}
impl LoopValue for Tensor {
    fn leaves(&self) -> Vec<Tensor> {
        vec![self.clone()]
    }
    fn rebuild(&self, it: &mut std::vec::IntoIter<Tensor>) -> Result<Self> {
        it.next().ok_or_else(|| invalid("missing loop leaf"))
    }
}
impl<T: LoopValue> LoopValue for Vec<T> {
    fn same_structure(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().zip(other).all(|(a, b)| a.same_structure(b))
    }
    fn leaves(&self) -> Vec<Tensor> {
        self.iter().flat_map(T::leaves).collect()
    }
    fn rebuild(&self, it: &mut std::vec::IntoIter<Tensor>) -> Result<Self> {
        self.iter().map(|x| x.rebuild(it)).collect()
    }
}
impl<T: LoopValue, const N: usize> LoopValue for [T; N] {
    fn same_structure(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().zip(other).all(|(a, b)| a.same_structure(b))
    }
    fn leaves(&self) -> Vec<Tensor> {
        self.iter().flat_map(T::leaves).collect()
    }
    fn rebuild(&self, it: &mut std::vec::IntoIter<Tensor>) -> Result<Self> {
        self.iter()
            .map(|x| x.rebuild(it))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| invalid("wrong loop array size"))
    }
}
impl LoopValue for () {
    fn leaves(&self) -> Vec<Tensor> {
        vec![]
    }
    fn rebuild(&self, _: &mut std::vec::IntoIter<Tensor>) -> Result<Self> {
        Ok(())
    }
}
macro_rules! tuple{
    ($($i:tt:$t:ident),+)=>{impl<$($t:LoopValue),+> LoopValue for ($($t,)+){
        fn same_structure(&self,other:&Self)->bool{true $(&& self.$i.same_structure(&other.$i))+}
        fn leaves(&self)->Vec<Tensor>{[$(self.$i.leaves()),+].concat()}
        fn rebuild(&self,it:&mut std::vec::IntoIter<Tensor>)->Result<Self>{Ok(($(self.$i.rebuild(it)?,)+))}
    }}
}
tuple!(0:A,1:B);
tuple!(0:A,1:B,2:C);
tuple!(0:A,1:B,2:C,3:D);

#[derive(Clone, Debug)]
pub enum LoopBound {
    Static(i64),
    Dynamic(Tensor),
}
impl From<i64> for LoopBound {
    fn from(n: i64) -> Self {
        Self::Static(n)
    }
}
impl From<Tensor> for LoopBound {
    fn from(x: Tensor) -> Self {
        Self::Dynamic(x)
    }
}
impl From<&Tensor> for LoopBound {
    fn from(x: &Tensor) -> Self {
        Self::Dynamic(x.clone())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LoopOptions {
    pub max_steps: Option<usize>,
    pub unroll: usize,
    pub checkpoint: bool,
}
impl Default for LoopOptions {
    fn default() -> Self {
        Self {
            max_steps: None,
            unroll: 1,
            checkpoint: false,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct ScanOptions {
    pub length: Option<usize>,
    pub reverse: bool,
    pub unroll: usize,
    pub checkpoint: bool,
}
impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            length: None,
            reverse: false,
            unroll: 1,
            checkpoint: false,
        }
    }
}

fn specs(xs: &[Tensor]) -> Vec<TensorSpec> {
    xs.iter().map(|x| x.spec().clone()).collect()
}
pub(crate) fn scalar(n: i64, device: &Device) -> Result<Tensor> {
    Tensor::from_slice(&[n], (), device)
}
fn checked(n: usize) -> Result<i64> {
    i64::try_from(n).map_err(|_| invalid("loop length exceeds i64"))
}

/// Trace both branches, then run only the selected branch.
pub fn cond<O: LoopValue>(
    pred: &Tensor,
    on_true: impl FnOnce() -> Result<O>,
    on_false: impl FnOnce() -> Result<O>,
) -> Result<O> {
    let mut tree = None;
    let a = Region::trace(&[], |_| {
        let x = on_true()?;
        let leaves = x.leaves();
        tree = Some(x);
        Ok(leaves)
    })?;
    let b = Region::trace(&[], |_| {
        let y = on_false()?;
        tree.as_ref().unwrap().check_structure(&y)?;
        Ok(y.leaves())
    })?;
    let control = Arc::new(Control {
        kind: RegionPrimitive::Cond,
        a: a.region,
        b: b.region,
        checkpoint: false,
    });
    let out = control.bind(&[vec![pred.clone()], a.values, b.values].concat())?;
    tree.unwrap().replace_leaves(out)
}

pub(crate) fn loop_flat(
    init: &[Tensor],
    kind: RegionPrimitive,
    checkpoint: bool,
    condition: impl FnOnce(&[Tensor]) -> Result<Tensor>,
    body: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<Vec<Tensor>> {
    let sig = specs(init);
    let a = Region::trace(&sig, |xs| Ok(vec![condition(xs)?]))?;
    let b = Region::trace(&sig, body)?;
    let control = Arc::new(Control {
        kind,
        a: a.region,
        b: b.region,
        checkpoint,
    });
    control.bind(&[init.to_vec(), a.values, b.values].concat())
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WhileOptions {
    pub max_steps: Option<usize>,
    pub checkpoint: bool,
}
impl From<Option<usize>> for WhileOptions {
    fn from(max_steps: Option<usize>) -> Self {
        Self {
            max_steps,
            checkpoint: false,
        }
    }
}

/// Iterate until the scalar U8 predicate is false. A still-active loop
/// after the optional budget is exhausted reports an error. Reverse mode
/// automatically uses binary checkpointing when the budget is absent.
pub fn while_loop<I: LoopValue>(
    condition: impl FnOnce(&I) -> Result<Tensor>,
    body: impl FnOnce(&I) -> Result<I>,
    init: &I,
    options: impl Into<WhileOptions>,
) -> Result<I> {
    let WhileOptions {
        max_steps,
        checkpoint,
    } = options.into();
    max_steps.map(checked).transpose()?;
    let out = loop_flat(
        &init.leaves(),
        RegionPrimitive::While { max_steps },
        checkpoint,
        |xs| condition(&init.replace_leaves(xs.to_vec())?),
        |xs| {
            let y = body(&init.replace_leaves(xs.to_vec())?)?;
            init.check_structure(&y)?;
            Ok(y.leaves())
        },
    )?;
    init.replace_leaves(out)
}

fn bound(x: LoopBound, device: &Device) -> Result<Tensor> {
    match x {
        LoopBound::Static(n) => scalar(n, device),
        LoopBound::Dynamic(x) if x.rank() == 0 && x.dtype().is_int() && x.device() == device => {
            x.to_dtype(DType::I64)
        }
        _ => Err(invalid(
            "loop bounds must be scalar integers on the carry device",
        )),
    }
}

/// Run a half-open range with a scalar I64 index. Static trip counts
/// use scan semantics. Dynamic bounds become runtime operands and support
/// reverse mode without a caller-supplied step budget.
pub fn fori_loop<I: LoopValue>(
    lower: impl Into<LoopBound>,
    upper: impl Into<LoopBound>,
    body: impl FnOnce(&Tensor, &I) -> Result<I>,
    init: &I,
    options: LoopOptions,
) -> Result<I> {
    let (lo, hi) = (lower.into(), upper.into());
    let xs = init.leaves();
    let device = &xs
        .first()
        .ok_or_else(|| invalid("empty fori carry"))?
        .device()
        .to_owned();
    let n = match (&lo, &hi) {
        (LoopBound::Static(l), LoopBound::Static(h)) => Some(h.max(l).abs_diff(*l) as usize),
        _ => None,
    };
    if options.unroll == 0 || (n.is_none() && options.unroll != 1) {
        return Err(invalid(
            "unroll requires a positive factor and static bounds",
        ));
    }
    options.max_steps.map(checked).transpose()?;
    if let Some(len) = n {
        checked(len)?;
        if options.max_steps.is_some_and(|m| m < len) {
            return Err(invalid("loop exceeded max_steps"));
        }
    }
    let static_end = match &hi {
        LoopBound::Static(x) => Some(*x),
        _ => None,
    };
    let start = bound(lo, device)?;
    let end = bound(hi, device)?;
    let one = scalar(1, device)?;
    let mut initial = vec![start];
    initial.extend(xs);
    let step = Region::trace(&specs(&initial), |v| {
        let next = body(&v[0], &init.replace_leaves(v[1..].to_vec())?)?;
        init.check_structure(&next)?;
        let mut out = vec![v[0].add(&one)?];
        out.extend(next.leaves());
        Ok(out)
    })?;
    step.region.verify_device(*device)?;
    verify_carry(
        &step.region.signature.inputs[1..initial.len()],
        &step.region.signature.outputs[1..],
    )?;
    if n == Some(0) {
        return init.replace_leaves(initial[1..].to_vec());
    }
    let u = options.unroll.min(n.unwrap_or(1));
    let length = n.map(|len| len / u);
    let stop = if let Some(len) = n {
        scalar(static_end.unwrap() - (len % u) as i64, device)?
    } else {
        end.clone()
    };
    let kind = match length {
        Some(length) => RegionPrimitive::Scan { length },
        None => RegionPrimitive::While {
            max_steps: options.max_steps,
        },
    };
    let mut result = loop_flat(
        &initial,
        kind,
        options.checkpoint,
        |v| v[0].lt(&stop),
        |v| {
            let mut out = v.to_vec();
            for _ in 0..u {
                out = step.region.eval(&out, &step.values)?;
            }
            Ok(out)
        },
    )?;
    for _ in 0..n.unwrap_or(0) % u {
        result = step.region.eval(&result, &step.values)?;
    }
    init.replace_leaves(result[1..].to_vec())
}

pub(crate) fn lane(x: &Tensor, i: &Tensor) -> Result<Tensor> {
    x.dynamic_slice(&i.reshape([1])?, &[1])?.squeeze(0)
}
pub(crate) fn write(x: &Tensor, i: &Tensor, y: &Tensor) -> Result<Tensor> {
    x.scatter_nd(&i.reshape([1])?, y, false)
}
pub(crate) fn history(n: usize, s: &TensorSpec) -> Result<Tensor> {
    let dims = std::iter::once(n)
        .chain(s.dims().iter().copied())
        .collect::<Vec<_>>();
    Tensor::zeros(dims, s.dtype, &s.device)
}

/// Scan the leading axis. The returned history uses the original input
/// ordering even for a reverse scan. Pass an empty input tree with length
/// for a counted scan without sequence operands.
pub fn scan<I: LoopValue, X: LoopValue, Y: LoopValue>(
    body: impl FnOnce(&I, &X) -> Result<(I, Y)>,
    init: &I,
    xs: &X,
    options: ScanOptions,
) -> Result<(I, Y)> {
    if options.unroll == 0 {
        return Err(invalid("scan requires positive unroll"));
    }
    let carry = init.leaves();
    let inputs = xs.leaves();
    let device = carry
        .first()
        .or(inputs.first())
        .ok_or_else(|| invalid("scan needs a carry or input"))?
        .device();
    let n = options
        .length
        .or_else(|| inputs.first()?.dims().first().copied())
        .ok_or_else(|| invalid("scan requires a length or sequence"))?;
    let mut sig = specs(&carry);
    for x in &inputs {
        if x.dims().first() != Some(&n) || x.device() != device {
            return Err(invalid("scan input lengths or devices differ"));
        }
        sig.push(TensorSpec::new(&x.dims()[1..], x.dtype(), *device));
    }
    let m = carry.len();
    let mut tree = None;
    let step = Region::trace(&sig, |v| {
        let (c, y) = body(
            &init.replace_leaves(v[..m].to_vec())?,
            &xs.replace_leaves(v[m..].to_vec())?,
        )?;
        init.check_structure(&c)?;
        let mut out = c.leaves();
        verify_carry(&sig[..m], &specs(&out))?;
        out.extend(y.leaves());
        tree = Some(y);
        Ok(out)
    })?;
    step.region.verify_device(*device)?;
    let end = checked(n)?;
    let mut state = carry.clone();
    for s in &step.region.signature.outputs[m..] {
        state.push(history(n, s)?);
    }
    let last = scalar(end - 1, device)?;
    let out = if n == 0 {
        state
    } else {
        fori_loop(
            0,
            end,
            |idx, v: &Vec<Tensor>| {
                let i = if options.reverse {
                    last.sub(idx)?
                } else {
                    idx.clone()
                };
                let mut args = v[..m].to_vec();
                for x in &inputs {
                    args.push(lane(x, &i)?);
                }
                let ys = step.region.eval(&args, &step.values)?;
                let mut out = ys[..m].to_vec();
                for (x, y) in v[m..].iter().zip(&ys[m..]) {
                    out.push(write(x, &i, y)?);
                }
                Ok(out)
            },
            &state,
            LoopOptions {
                unroll: options.unroll,
                checkpoint: options.checkpoint,
                ..Default::default()
            },
        )?
    };
    Ok((
        init.replace_leaves(out[..m].to_vec())?,
        tree.unwrap().replace_leaves(out[m..].to_vec())?,
    ))
}

fn vectorized(
    c: &Control,
    xs: &[Tensor],
    size: usize,
    shared_predicate: bool,
) -> Result<Vec<Tensor>> {
    let (carry, a, b) = c.split(xs);
    let mapped = |r: &Region, v: &[Tensor], caps: &[Tensor]| {
        crate::vmap_with_options(
            |lane: &Vec<Tensor>| r.program.eval(lane),
            &[v, caps].concat(),
            &crate::VmapOptions {
                axis_size: Some(size),
                ..Default::default()
            },
        )
    };
    let mask = |p: &Tensor, x: &Tensor| {
        let mut shape = vec![1; x.rank()];
        shape[0] = size;
        p.reshape(shape)?.broadcast_as(x.shape())
    };
    // Select on the inputs as well as the results. A zero cotangent
    // through an inactive sqrt or division can otherwise become NaN
    // before it reaches a shared input in reverse mode.
    let guarded = |p: &Tensor, values: &[Tensor], positive: bool| {
        values
            .iter()
            .map(|x| {
                if !x.dtype().is_float() {
                    return Ok(x.clone());
                }
                let m = mask(p, x)?;
                let zero = x.zeros_like()?;
                if positive {
                    m.where_cond(x, &zero)
                } else {
                    m.where_cond(&zero, x)
                }
            })
            .collect::<Result<Vec<_>>>()
    };
    let select = |p: &Tensor, x: &[Tensor], y: &[Tensor]| {
        x.iter()
            .zip(y)
            .map(|(a, b)| mask(p, a)?.where_cond(a, b))
            .collect::<Result<Vec<_>>>()
    };
    if matches!(c.kind, RegionPrimitive::Cond) {
        if shared_predicate {
            return cond(&carry[0], || mapped(&c.a, &[], a), || mapped(&c.b, &[], b));
        }
        let lhs = guarded(&carry[0], a, true)?;
        let rhs = guarded(&carry[0], b, false)?;
        return select(
            &carry[0],
            &mapped(&c.a, &[], &lhs)?,
            &mapped(&c.b, &[], &rhs)?,
        );
    }
    if matches!(c.kind, RegionPrimitive::Scan { .. }) {
        return loop_flat(
            carry,
            c.kind,
            c.checkpoint,
            |v| mapped(&c.a, v, a)?.remove(0).any(),
            |v| mapped(&c.b, v, b),
        );
    }
    // Carry the active mask so each predicate evaluation serves both
    // the global termination test and the per-lane state selection.
    let n = carry.len();
    let mut init = carry.to_vec();
    init.push(mapped(&c.a, carry, a)?.remove(0));
    let mut out = loop_flat(
        &init,
        c.kind,
        c.checkpoint,
        |v| v[n].any(),
        |v| {
            let state = guarded(&v[n], &v[..n], true)?;
            let captures = guarded(&v[n], b, true)?;
            let next = mapped(&c.b, &state, &captures)?;
            let mut merged = select(&v[n], &next, &v[..n])?;
            let active = mapped(&c.a, &merged, a)?.remove(0);
            merged.push(active);
            Ok(merged)
        },
    )?;
    out.pop();
    Ok(out)
}

// Execute a mapped region with independent lane predicates. Inactive
// branches never execute checked operations or advance random streams.
pub(crate) fn batch(c: &Arc<Control>, xs: &[Tensor]) -> Result<Vec<Tensor>> {
    let dims = xs.iter().map(Tensor::batch_dim).collect::<Vec<_>>();
    let values = xs
        .iter()
        .map(|x| x.primal().cloned())
        .collect::<Result<Vec<_>>>()?;
    let out = Trace::with_parent(|| {
        let mut mapped = vec![];
        for (x, dim) in values.iter().zip(&dims) {
            if let Some(d) = dim {
                mapped.push(super::vmap::move_axis(x, *d, 0)?);
            }
        }
        let size = mapped[0].dims()[0];
        let shared_predicate = matches!(c.kind, RegionPrimitive::Cond) && dims[0].is_none();
        if size > 0
            && c.a.program.can_vectorize(shared_predicate)
            && c.b
                .program
                .can_vectorize(shared_predicate || matches!(c.kind, RegionPrimitive::Scan { .. }))
        {
            let mut lanes = mapped.iter();
            let args = values
                .iter()
                .zip(&dims)
                .enumerate()
                .map(|(i, (x, d))| {
                    if shared_predicate && i == 0 {
                        Ok(x.clone())
                    } else if d.is_some() {
                        Ok(lanes.next().unwrap().clone())
                    } else {
                        x.broadcast_left([size])
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            return vectorized(c, &args, size, shared_predicate);
        }
        scan(
            |_, lane: &Vec<Tensor>| {
                let mut it = lane.iter();
                let args = values
                    .iter()
                    .zip(&dims)
                    .map(|(x, d)| {
                        if d.is_some() {
                            it.next().unwrap().clone()
                        } else {
                            x.clone()
                        }
                    })
                    .collect::<Vec<_>>();
                Ok(((), c.bind(&args)?))
            },
            &(),
            &mapped,
            ScanOptions::default(),
        )
        .map(|(_, ys)| ys)
    })?;
    out.iter().map(|y| y.as_batch_tracer(0)).collect()
}
