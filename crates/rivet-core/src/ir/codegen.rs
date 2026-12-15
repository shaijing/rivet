//! Lower fixed-shape programs to C11. Each stage is a native loop over a
//! whole array. Fuse single-consumer expressions into the loop that needs
//! them, including the input of a reduction. No per-element IR dispatch.
use super::{Primitive, Program};
use crate::{DType, Error, Result, Shape};
use std::fmt::Write;

pub(super) struct KernelSource {
    pub source: String,
    pub scratch_bytes: usize,
    /// Whole-array stages, excluding raw copies and inner contraction loops.
    pub loops: usize,
}

// Only numeric indices, counts, and IEEE bit patterns enter generated code.
// memcpy permits untyped scratch storage to be reused at either precision.
const HEADER: &str = r#"#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
extern double jn(int, double);
extern double yn(int, double);
static inline double rv_positive_lgamma(double x) {
    return x > 0.0 && isfinite(x) ? lgamma(x) : NAN;
}
_Static_assert(sizeof(float)==4 && sizeof(double)==8, "unsupported float width");
static inline double rv_literal(uint64_t bits) {
    double v;
    memcpy(&v, &bits, sizeof v);
    return v;
}
static inline double rv_sigmoid(double x) {
    if (x >= 0.0) return 1.0 / (1.0 + exp(-x));
    double z = exp(x);
    return z / (1.0 + z);
}
#define RV_READ(T) static inline T rv_##T(const unsigned char *p) { T x; memcpy(&x, p, sizeof x); return x; }
RV_READ(uint8_t)
RV_READ(uint32_t)
RV_READ(int16_t)
RV_READ(int32_t)
RV_READ(int64_t)
static inline float rv_float(const unsigned char *p) {
    float x;
    memcpy(&x, p, sizeof x);
    return x;
}
static inline double rv_double(const unsigned char *p) {
    double x;
    memcpy(&x, p, sizeof x);
    return x;
}
void rivet_run(const void *const *inputs, void *const *outputs, unsigned char *scratch) {
    (void)inputs; (void)outputs; (void)scratch;
"#;

fn ty(dtype: DType) -> &'static str {
    match dtype {
        DType::U8 => "uint8_t",
        DType::U32 => "uint32_t",
        DType::I16 => "int16_t",
        DType::I32 => "int32_t",
        DType::I64 => "int64_t",
        DType::F32 => "float",
        DType::F64 => "double",
        _ => unreachable!("validated IR precision"),
    }
}

fn literal(value: f64) -> String {
    format!("rv_literal(UINT64_C(0x{:016x}))", value.to_bits())
}

#[derive(Clone, Copy)]
enum Location {
    Inline,
    Register(usize),
    Input(usize),
    Output(usize),
    Scratch(usize),
}

impl Location {
    fn load(self, dtype: DType, index: &str) -> String {
        let t = ty(dtype);
        match self {
            Self::Register(id) => format!("v{id}"),
            Self::Input(slot) => format!("((const {t} *)inputs[{slot}])[{index}]"),
            Self::Output(slot) => format!("((const {t} *)outputs[{slot}])[{index}]"),
            Self::Scratch(offset) => {
                format!("rv_{t}(scratch + {offset}ULL + ({index}) * sizeof({t}))")
            }
            Self::Inline => unreachable!("value has no allocation"),
        }
    }
}

#[derive(Default)]
struct Scratch {
    // (offset, reserved bytes, last reading stage)
    blocks: Vec<(usize, usize, usize)>,
    bytes: usize,
}

impl Scratch {
    fn assign(&mut self, start: usize, end: usize, bytes: usize) -> Result<Location> {
        // A stage may read its operands out of order; never overwrite them
        // until the entire consuming loop is finished.
        if let Some(block) = self
            .blocks
            .iter_mut()
            .filter(|(_, capacity, last)| *capacity >= bytes && *last < start)
            .min_by_key(|(_, capacity, _)| *capacity)
        {
            block.2 = end;
            return Ok(Location::Scratch(block.0));
        }
        let aligned = self
            .bytes
            .checked_add(63)
            .ok_or(Error::ShapeElementCountOverflow)?
            & !63;
        self.bytes = aligned
            .checked_add(bytes)
            .filter(|&v| v <= isize::MAX as usize)
            .ok_or(Error::ShapeElementCountOverflow)?;
        self.blocks.push((aligned, bytes, end));
        Ok(Location::Scratch(aligned))
    }
}

#[derive(Clone, Default)]
struct Plan {
    output: Option<usize>,
    barrier: bool,
    last: Option<usize>,
}

fn schedule(p: &Program) -> Vec<Plan> {
    let n = p.body.inputs.len();
    let mut plan = vec![Plan::default(); p.body.uses.len()];
    for (slot, &id) in p.body.outputs.iter().enumerate() {
        plan[id].output.get_or_insert(slot);
        plan[id].last = Some(id);
        plan[id].barrier = true;
    }
    // A shared value is computed once. Repeated positions of one binary
    // operation (e.g. x*x) refer to a single scalar in the fused loop.
    let mut consumer = vec![None; plan.len()];
    for (i, step) in p.body.steps.iter().enumerate() {
        let id = n + i;
        if matches!(
            step.op,
            Primitive::Matmul
                | Primitive::Sum(..)
                | Primitive::Mean(..)
                | Primitive::Min(..)
                | Primitive::Max(..)
                | Primitive::Index(_)
                | Primitive::IndexedAdd(_)
        ) {
            plan[id].barrier = true;
        }
        for &arg in &step.args {
            if consumer[arg].replace(id).is_some_and(|old| old != id) {
                plan[arg].barrier = true;
            }
        }
    }
    // Compute arithmetic feeding a matrix product once outside the K loop.
    // Leave single-use views inline: the transposes generated by reverse AD
    // and scalar broadcasts then need only index arithmetic, no packed copy.
    for step in &p.body.steps {
        if matches!(step.op, Primitive::Matmul) {
            for &operand in &step.args {
                let mut id = operand;
                while id >= n && !plan[id].barrier {
                    let producer = &p.body.steps[id - n];
                    if !matches!(
                        producer.op,
                        Primitive::Reshape(_)
                            | Primitive::Broadcast(_)
                            | Primitive::Permute(_)
                            | Primitive::StopGradient
                    ) {
                        break;
                    }
                    id = producer.args[0];
                }
                plan[id].barrier = true;
            }
        }
    }
    for (i, step) in p.body.steps.iter().enumerate().rev() {
        let id = n + i;
        let Some(last) = plan[id].last else { continue };
        let used_at = if plan[id].barrier { id } else { last };
        for &arg in &step.args {
            plan[arg].last = Some(plan[arg].last.map_or(used_at, |old| old.max(used_at)));
        }
    }
    plan
}

// Convert a flat row-major position to an offset with a different stride
// for each coordinate. Called only for nonempty validated shapes; each
// contribution and their sum fit within the source's element count.
pub(super) fn offset(index: &str, dims: &[usize], strides: &[usize]) -> String {
    let mut terms = Vec::new();
    let mut divisor = 1usize;
    let mut unit = None;
    let mut linear = true;
    for (&extent, &stride) in dims.iter().zip(strides).rev() {
        if extent > 1 {
            let step = *unit.get_or_insert(stride);
            linear &= step.checked_mul(divisor) == Some(stride);
        }
        if extent > 1 && stride != 0 {
            terms.push(format!(
                "(({index} / {divisor}ULL) % {extent}ULL) * {stride}ULL"
            ));
        }
        divisor = divisor
            .checked_mul(extent)
            .expect("validated nonempty shape");
    }
    // Unit-stride and regular strided groups (including full reductions)
    // need no index decomposition, even at high rank.
    match (linear, unit) {
        (true, None | Some(0)) => "0".into(),
        (true, Some(1)) => index.into(),
        (true, Some(step)) => format!("{index} * {step}ULL"),
        _ => terms.join(" + "),
    }
}

pub(super) fn broadcast(index: &str, source: &[usize], target: &[usize]) -> String {
    if source == target {
        return index.into();
    }
    let mut strides = vec![0; target.len() - source.len()];
    strides.extend(
        Shape::from(source)
            .stride_contiguous()
            .into_iter()
            .zip(source)
            .map(|(stride, &dim)| if dim == 1 { 0 } else { stride }),
    );
    offset(index, target, &strides)
}

struct Emitter<'a> {
    p: &'a Program,
    locations: Vec<Location>,
    source: String,
}

impl Emitter<'_> {
    // Generate declarations in dependency order. Iterative traversal also
    // handles deep unary chains without producing nested C expressions.
    fn scalar(&mut self, root: usize, index: &str) -> String {
        enum Task {
            Read(usize, String),
            Apply(usize),
        }
        let mut tasks = vec![Task::Read(root, index.into())];
        let mut values = Vec::new();
        while let Some(task) = tasks.pop() {
            let id = match task {
                Task::Read(id, ref index) => {
                    let location = self.locations[id];
                    if !matches!(location, Location::Inline) {
                        values.push(location.load(self.p.spec(id).dtype, index));
                        continue;
                    }
                    let step = &self.p.body.steps[id - self.p.body.inputs.len()];
                    tasks.push(Task::Apply(id));
                    for (pos, &arg) in step.args.iter().enumerate().rev() {
                        if pos > 0
                            && (arg == step.args[0] || matches!(step.op, Primitive::Custom(_)))
                        {
                            continue;
                        }
                        let input = &self.p.spec(arg).shape;
                        let shape = &step.spec.shape;
                        let next = match &step.op {
                            Primitive::Permute(axes) => {
                                let strides = input.stride_contiguous();
                                let order = axes.iter().map(|&i| strides[i]).collect::<Vec<_>>();
                                offset(index, shape.dims(), &order)
                            }
                            Primitive::Broadcast(_)
                            | Primitive::Add
                            | Primitive::Sub
                            | Primitive::Mul
                            | Primitive::Div
                            | Primitive::Pow
                            | Primitive::Less
                            | Primitive::Eq
                            | Primitive::Ne
                            | Primitive::Le
                            | Primitive::Ge
                            | Primitive::Atan2
                            | Primitive::WhereCond
                            | Primitive::Minimum
                            | Primitive::Maximum
                            | Primitive::Hypot => broadcast(index, input.dims(), shape.dims()),
                            _ => index.clone(),
                        };
                        let next = if next != *index && next != "0" {
                            writeln!(self.source, "        const size_t i{id}_{pos} = {next};")
                                .expect("string");
                            format!("i{id}_{pos}")
                        } else {
                            next
                        };
                        tasks.push(Task::Read(arg, next));
                    }
                    continue;
                }
                Task::Apply(id) => id,
            };
            let step = &self.p.body.steps[id - self.p.body.inputs.len()];
            let third = if matches!(step.op, Primitive::WhereCond) && step.args[2] != step.args[0] {
                Some(values.pop().expect("false branch"))
            } else {
                None
            };
            let rhs = if (step.args.len() == 2 || matches!(step.op, Primitive::WhereCond))
                && step.args[0] != step.args[1]
                && !matches!(step.op, Primitive::Custom(_))
            {
                values.pop().expect("right argument")
            } else {
                String::new()
            };
            let a = if step.args.is_empty() {
                String::new()
            } else {
                values.pop().expect("left argument")
            };
            let b = if rhs.is_empty() { &a } else { &rhs };
            use Primitive::*;
            let expr = match &step.op {
                Scalar(value, DType::F32) => literal(f64::from(*value as f32)),
                Scalar(value, _) => literal(*value),
                Add => format!("{a} + {b}"),
                Sub => format!("{a} - {b}"),
                Mul => format!("{a} * {b}"),
                Div => format!("{a} / {b}"),
                WhereCond => format!("{a} != 0 ? {b} : {}", third.as_ref().unwrap_or(&a)),
                Less => format!("{a} < {b}"),
                Eq => format!("{a} == {b}"),
                Ne => format!("{a} != {b}"),
                Le => format!("{a} <= {b}"),
                Ge => format!("{a} >= {b}"),
                Pow => format!("pow({a}, {b})"),
                Atan2 => format!("atan2({a}, {b})"),
                Hypot => format!("hypot({a}, {b})"),
                // Unsigned subtraction preserves wrapping_abs at signed MIN.
                Abs if step.spec.dtype.is_int() => {
                    format!("{a} < 0 ? 0ULL - (uint64_t){a} : (uint64_t){a}")
                }
                Minimum if step.spec.dtype.is_int() => format!("{a} < {b} ? {a} : {b}"),
                Maximum if step.spec.dtype.is_int() => format!("{a} > {b} ? {a} : {b}"),
                Abs => format!("fabs({a})"),
                Minimum => format!(
                    "isnan({a}) ? {b} : isnan({b}) || {a} < {b} || ({a} == {b} && signbit({a})) ? {a} : {b}"
                ),
                Maximum => format!(
                    "isnan({a}) ? {b} : isnan({b}) || {a} > {b} || ({a} == {b} && !signbit({a})) ? {a} : {b}"
                ),
                Powf(n) => format!("pow({a}, {})", literal(*n)),
                Neg => format!("-{a}"),
                Log1p if step.spec.dtype == DType::F32 => format!("log1pf({a})"),
                Expm1 if step.spec.dtype == DType::F32 => format!("expm1f({a})"),
                Log1p => format!("log1p({a})"),
                Expm1 => format!("expm1({a})"),
                Asin => format!("asin({a})"),
                Acos => format!("acos({a})"),
                Atan => format!("atan({a})"),
                Sinh => format!("sinh({a})"),
                Cosh => format!("cosh({a})"),
                Asinh => format!("asinh({a})"),
                Acosh => format!("acosh({a})"),
                Atanh => format!("atanh({a})"),
                Softplus => format!("fmax({a},0.0) + log1p(exp(-fabs({a})))"),
                Deg2Rad => format!("{a} * {}", literal(std::f64::consts::PI / 180.)),
                Rad2Deg => format!("{a} * {}", literal(180. / std::f64::consts::PI)),
                Copy | Contiguous | ForceContiguous => a,
                Floor => format!("floor({a})"),
                Sin => format!("sin({a})"),
                Cos => format!("cos({a})"),
                // ElementwiseOp computes these three in storage precision.
                // The other numeric functions use double before rounding.
                Exp if step.spec.dtype == DType::F32 => format!("expf({a})"),
                Log if step.spec.dtype == DType::F32 => format!("logf({a})"),
                Sqrt if step.spec.dtype == DType::F32 => format!("sqrtf({a})"),
                Exp => format!("exp({a})"),
                Log => format!("log({a})"),
                Sqrt => format!("sqrt({a})"),
                Tanh => format!("tanh({a})"),
                Sigmoid => format!("rv_sigmoid({a})"),
                Special(op) => {
                    let name = super::backend::lowering::native_symbol(op.kind())
                        .expect("checked during lowering");
                    match op {
                        crate::Special::BesselJn(n) | crate::Special::BesselYn(n) => {
                            format!("{name}({n}, {a})")
                        }
                        _ => format!("{name}({a})"),
                    }
                }
                DeviceCopy(_) | Factor(_) | FactorJvp(_) | FactorVjp(_) => {
                    unreachable!("matrix factorization requires interpreter")
                }
                LoopIndex | LoopGuard => unreachable!("interpreted control flow"),
                Custom(_) | Cast(_) | Reshape(_) | StopGradient | Permute(_) | Broadcast(_) => a,
                Index(_) | IndexedAdd(_) => unreachable!("index stage boundary"),
                Constant(_) | Random(_) | Remat(_) | Loop(_) | Branch(_) | Matmul | Sum(..)
                | Mean(..) | Min(..) | Max(..) => {
                    unreachable!("stage boundary")
                }
            };
            let t = ty(step.spec.dtype);
            writeln!(self.source, "        const {t} v{id} = ({t})({expr});").expect("string");
            values.push(format!("v{id}"));
        }
        values.pop().expect("one fused value")
    }

    fn reduction(&mut self, arg: usize, axes: &[usize], op: &Primitive) -> String {
        let mean = matches!(op, Primitive::Mean(..));
        if axes.is_empty() {
            return self.scalar(arg, "i");
        }
        let spec = self.p.spec(arg);
        let shape = &spec.shape;
        if shape.elem_count() == 0 {
            return "0".into();
        }
        let mut selected = vec![false; shape.rank()];
        for &axis in axes {
            selected[axis] = true;
        }
        // Partition coordinates in logical order, including for unsorted
        // axis lists. Singleton keepdims axes do not change flat positions.
        let mut outer = Vec::new();
        let mut inner = Vec::new();
        let mut outer_stride = Vec::new();
        let mut inner_stride = Vec::new();
        for ((&extent, stride), reduce) in shape
            .dims()
            .iter()
            .zip(shape.stride_contiguous())
            .zip(selected)
        {
            if reduce {
                inner.push(extent);
                inner_stride.push(stride);
            } else {
                outer.push(extent);
                outer_stride.push(stride);
            }
        }
        let count = Shape::from(inner.as_slice())
            .checked_elem_count()
            .expect("validated nonempty reduction");
        let base = offset("i", &outer, &outer_stride);
        let delta = offset("k", &inner, &inner_stride);
        let t = if mean { "double" } else { ty(spec.dtype) };
        writeln!(self.source,"        {t} acc = 0;\n        for (size_t k=0; k<{count}ULL; ++k) {{\n        const size_t j = {base} + {delta};").expect("string");
        let term = self.scalar(arg, "j");
        if matches!(op, Primitive::Min(..) | Primitive::Max(..)) {
            let cmp = if matches!(op, Primitive::Min(..)) {
                "<"
            } else {
                ">"
            };
            let nan = if spec.dtype.is_float() {
                format!(" || (!isnan(acc) && isnan({term}))")
            } else {
                String::new()
            };
            writeln!(
                self.source,
                "        if (k == 0 || {term} {cmp} acc{nan}) acc = {term};\n        }}"
            )
            .expect("string");
        } else {
            writeln!(self.source, "        acc += {term};\n        }}").expect("string");
        }
        if mean {
            format!("acc / (double){count}ULL")
        } else {
            "acc".into()
        }
    }

    fn matmul(&mut self, lhs: usize, rhs: usize, output: &Shape, width: usize) -> String {
        let a = self.p.spec(lhs).shape.dims();
        let b = self.p.spec(rhs).shape.dims();
        let k = a[a.len() - 1];
        if k == 0 {
            return "0".into();
        }
        let m = if a.len() == 1 { 1 } else { a[a.len() - 2] };
        let n = if b.len() == 1 { 1 } else { b[b.len() - 1] };
        let batch_rank = output.rank() - usize::from(a.len() > 1) - usize::from(b.len() > 1);
        let batch = &output.dims()[..batch_rank];
        let left = broadcast("batch", &a[..a.len().saturating_sub(2)], batch);
        let right = broadcast("batch", &b[..b.len().saturating_sub(2)], batch);
        let dtype = self.p.spec(lhs).dtype;
        // Rivet accumulates a vector dot in double at either precision.
        let t = if a.len() == 1 && b.len() == 1 {
            "double"
        } else {
            ty(dtype)
        };
        writeln!(
            self.source,
            "        const size_t batch = i / {m}ULL / {n}ULL;
        const size_t row = (({left}) * {m}ULL + (i / {n}ULL) % {m}ULL) * {k}ULL;
        const size_t col = ({right}) * {k}ULL * {n}ULL + i % {n}ULL;
        {t} acc[{width}] = {{0}};
        for (size_t k=0; k<{k}ULL; ++k) {{
            const size_t left_index = row + k;"
        )
        .expect("string");
        let x = self.scalar(lhs, "left_index");
        writeln!(
            self.source,
            "            const {t} a = ({t}){x};
            for (size_t lane=0; lane<{width}; ++lane) {{
                const size_t right_index = col + k * {n}ULL + lane;"
        )
        .expect("string");
        let y = self.scalar(rhs, "right_index");
        writeln!(
            self.source,
            "                acc[lane] += a * ({t}){y};\n            }}\n        }}"
        )
        .expect("string");
        "acc[lane]".into()
    }

    // If all nonconstant results use the same iteration space, keep
    // shared values in scalar registers until every output has consumed
    // them. Views that can change the index require the normal scheduler.
    fn pointwise_outputs(&mut self) -> bool {
        let Some(&first) = self.p.body.outputs.first() else {
            return false;
        };
        let shape = &self.p.spec(first).shape;
        let count = shape.elem_count();
        if self.p.body.outputs.len() < 2
            || count == 0
            || self
                .p
                .body
                .outputs
                .iter()
                .any(|&id| self.p.spec(id).shape != *shape)
            || self.p.body.steps.iter().any(|s| match &s.op {
                Primitive::Constant(_) => false,
                Primitive::Sum(..)
                | Primitive::Mean(..)
                | Primitive::Min(..)
                | Primitive::Max(..)
                | Primitive::Matmul
                | Primitive::Index(_)
                | Primitive::IndexedAdd(_)
                | Primitive::Permute(_) => true,
                _ => s.spec.shape != *shape,
            })
        {
            return false;
        }
        writeln!(self.source, "    for (size_t i=0; i<{count}ULL; ++i) {{").expect("string");
        for id in self.p.body.inputs.len()..self.locations.len() {
            if matches!(self.locations[id], Location::Inline) {
                self.scalar(id, "i");
                self.locations[id] = Location::Register(id);
            }
        }
        for (i, &id) in self.p.body.outputs.iter().enumerate() {
            let dtype = self.p.spec(id).dtype;
            let t = ty(dtype);
            let result = self.locations[id].load(dtype, "i");
            writeln!(self.source, "        (({t} *)outputs[{i}])[i] = {result};").expect("string");
        }
        self.source.push_str("    }\n");
        true
    }

    // Static indices can be embedded as validated integers. The coordinate
    // table is shared across rows for index_select. Scatter runs in logical
    // order so repeated destinations see all earlier additions.
    fn index_stage(
        &mut self,
        id: usize,
        dst: Location,
        action: &super::IndexAction,
    ) -> Result<usize> {
        let step = &self.p.body.steps[id - self.p.body.inputs.len()];
        let (full, selected, ids, dim, shared, scatter) = action.native_parts();
        let t = ty(step.spec.dtype);
        let count = selected.elem_count();
        let store = |index: &str, value: &str| match dst {
            Location::Output(slot) => {
                format!("(({t} *)outputs[{slot}])[{index}] = ({t})({value});")
            }
            Location::Scratch(offset) => format!(
                "const {t} result = ({t})({value}); memcpy(scratch + {offset}ULL + ({index}) * sizeof({t}), &result, sizeof result);"
            ),
            _ => unreachable!("read-only destination"),
        };
        if scatter {
            let n = full.elem_count();
            writeln!(self.source, "    for (size_t i=0; i<{n}ULL; ++i) {{").expect("string");
            let initial = if step.args.len() == 2 {
                self.scalar(step.args[0], "i")
            } else if action.is_placement() {
                "-0.0".into()
            } else {
                "0".into()
            };
            writeln!(self.source, "        {}\n    }}", store("i", &initial)).expect("string");
        }
        if count > 0 {
            let indices = ids.to_dtype(DType::I64)?.to_vec::<i64>()?;
            writeln!(self.source, "    static const size_t ids{id}[] = {{").expect("string");
            for index in indices {
                if index < 0 || index as usize >= full.dims()[dim] {
                    return Err(Error::InvalidArgument {
                        op: action.name(),
                        reason: "invalid fixed coordinate",
                    });
                }
                write!(self.source, "{index}ULL,").expect("string");
            }
            let mut strides = full.stride_contiguous();
            let step_size = strides[dim];
            strides[dim] = 0;
            let base = offset("i", selected.dims(), &strides);
            let coordinate = if shared {
                let width = selected.dims()[dim];
                let stride = selected.stride_contiguous()[dim];
                format!("(i / {stride}ULL) % {width}ULL")
            } else {
                "i".into()
            };
            writeln!(self.source,"    }};\n    for (size_t i=0; i<{count}ULL; ++i) {{\n        const size_t j = ({base}) + ids{id}[{coordinate}] * {step_size}ULL;").expect("string");
            let assignment = if scatter {
                let source = self.scalar(*step.args.last().expect("indexed source"), "i");
                let old = dst.load(step.spec.dtype, "j");
                store("j", &format!("{old} + {source}"))
            } else {
                let value = self.scalar(step.args[0], "j");
                store("i", &value)
            };
            writeln!(self.source, "        {assignment}\n    }}").expect("string");
        }
        self.locations[id] = dst;
        Ok(usize::from(scatter) + usize::from(count > 0))
    }

    fn stage(&mut self, id: usize, dst: Location) {
        let spec = self.p.spec(id);
        let t = ty(spec.dtype);
        let count = spec.shape.elem_count();
        let step = &self.p.body.steps[id - self.p.body.inputs.len()];
        // Adjacent columns share a left operand. A fixed-width strip lets
        // the C compiler vectorize across independent columns without
        // reassociating any dot products. A strip never crosses a row.
        let width = if matches!(step.op, Primitive::Matmul) {
            let rhs = self.p.spec(step.args[1]).shape.dims();
            let cols = if rhs.len() == 1 {
                1
            } else {
                rhs[rhs.len() - 1]
            };
            [8, 4, 2]
                .into_iter()
                .find(|&w| cols.is_multiple_of(w))
                .unwrap_or(1)
        } else {
            1
        };
        writeln!(
            self.source,
            "    for (size_t i=0; i<{count}ULL; i+={width}) {{"
        )
        .expect("string");
        let result = match &step.op {
            Primitive::Matmul => self.matmul(step.args[0], step.args[1], &spec.shape, width),
            Primitive::Sum(axes, _)
            | Primitive::Mean(axes, _)
            | Primitive::Min(axes, _)
            | Primitive::Max(axes, _) => self.reduction(step.args[0], axes, &step.op),
            _ => self.scalar(id, "i"),
        };
        let matrix = matches!(step.op, Primitive::Matmul);
        let index = if matrix {
            writeln!(
                self.source,
                "        for (size_t lane=0; lane<{width}; ++lane) {{"
            )
            .expect("string");
            "i + lane"
        } else {
            "i"
        };
        match dst {
            Location::Output(slot) => {
                writeln!(self.source,"        (({t} *)outputs[{slot}])[{index}] = ({t})({result});")
            }
            Location::Scratch(offset) => {
                writeln!(self.source,"        const {t} result = ({t})({result});").expect("string");
                writeln!(self.source,"        memcpy(scratch + {offset}ULL + ({index}) * sizeof({t}), &result, sizeof result);")
            }
            _ => unreachable!("read-only destination"),
        }.expect("string");
        if matrix {
            self.source.push_str("        }\n");
        }
        self.source.push_str("    }\n");
        self.locations[id] = dst;
    }
}

pub(super) fn check(p: &Program) -> Result<()> {
    if let Some(s) = p
        .inputs()
        .iter()
        .chain(p.body.steps.iter().map(|s| &s.spec))
        .find(|s| matches!(s.dtype, DType::F16 | DType::BF16))
    {
        return Err(Error::UnsupportedDTypeForOp {
            op: "native",
            dtype: s.dtype,
        });
    }
    if let Some(s) = p.body.steps.iter().find(|s| {
        // C conversions from out-of-range floats to integers are undefined.
        matches!(s.op,Primitive::Cast(to) if to.is_int() && p.spec(s.args[0]).dtype.is_float())
            || s.op.native_lowering().restriction().is_some()
    }) {
        return Err(Error::UnsupportedBackendOperation { op: s.op.name() });
    }
    Ok(())
}
pub(super) fn emit(p: &Program) -> Result<KernelSource> {
    check(p)?;
    let bytes = (0..p.body.uses.len())
        .map(|id| {
            let spec = p.spec(id);
            spec.shape
                .checked_elem_count()?
                .checked_mul(spec.dtype.size_in_bytes())
                .filter(|&v| v <= isize::MAX as usize)
                .ok_or(Error::ShapeElementCountOverflow)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut emitter = Emitter {
        p,
        locations: vec![Location::Inline; p.body.uses.len()],
        source: HEADER.into(),
    };
    for (id, slot) in emitter
        .locations
        .iter_mut()
        .take(p.body.inputs.len())
        .enumerate()
    {
        *slot = Location::Input(id);
    }
    for (i, (id, _)) in p.residuals().enumerate() {
        emitter.locations[id] = Location::Input(p.body.inputs.len() + i);
    }
    if emitter.pointwise_outputs() {
        emitter.source.push_str("}\n");
        return Ok(KernelSource {
            source: emitter.source,
            scratch_bytes: 0,
            loops: 1,
        });
    }
    let mut scratch = Scratch::default();
    let mut loops = 0;
    for (id, slot) in schedule(p).into_iter().enumerate() {
        let Some(last) = slot.last else { continue };
        if !slot.barrier || bytes[id] == 0 || !matches!(emitter.locations[id], Location::Inline) {
            continue;
        }
        let dst = match slot.output {
            Some(index) => Location::Output(index),
            None => scratch.assign(id, last, bytes[id])?,
        };
        match &p.body.steps[id - p.body.inputs.len()].op {
            Primitive::Index(action) | Primitive::IndexedAdd(action) => {
                loops += emitter.index_stage(id, dst, action)?
            }
            _ => {
                emitter.stage(id, dst);
                loops += 1
            }
        }
    }
    // Only identity results, captured arrays and repeated outputs need a
    // copy. Outputs are independent writable buffers supplied by the caller.
    for (i, &id) in p.body.outputs.iter().enumerate() {
        let len = bytes[id];
        if len == 0 {
            continue;
        }
        let from = match emitter.locations[id] {
            Location::Input(slot) => format!("inputs[{slot}]"),
            Location::Output(slot) if slot == i => continue,
            Location::Output(slot) => format!("outputs[{slot}]"),
            _ => unreachable!("unmaterialized output"),
        };
        writeln!(
            emitter.source,
            "    memcpy(outputs[{i}], {from}, {len}ULL);"
        )
        .expect("string");
    }
    emitter.source.push_str("}\n");
    Ok(KernelSource {
        source: emitter.source,
        scratch_bytes: scratch.bytes,
        loops,
    })
}
