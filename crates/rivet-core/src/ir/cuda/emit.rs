//! Kernel parameters are contiguous device buffers. Every address is the
//! image of a checked logical coordinate, never a user-supplied pointer.
//! Only fixed numeric literals and operation-specific templates enter NVRTC.
use super::super::{
    Definition, IndexAction, Primitive, Program, TensorSpec,
    codegen::{broadcast, offset},
};
use crate::{DType, Error, Result, Shape};
use std::fmt::Write;

fn ty(t: DType) -> &'static str {
    match t {
        DType::F32 => "float",
        DType::F64 => "double",
        _ => unreachable!("validated by Program"),
    }
}
fn literal(x: f64) -> String {
    format!("__longlong_as_double((long long)0x{:016x}ULL)", x.to_bits())
}

fn matrix(a: &Shape, b: &Shape, out: &Shape, dt: DType) -> String {
    let da = a.dims();
    let db = b.dims();
    let k = da[da.len() - 1];
    if k == 0 {
        return "out[i]=0;".into();
    }
    let m = if da.len() == 1 { 1 } else { da[da.len() - 2] };
    let n = if db.len() == 1 { 1 } else { db[db.len() - 1] };
    let prefix = &out.dims()[..out.rank() - usize::from(da.len() > 1) - usize::from(db.len() > 1)];
    let left = broadcast("batch", &da[..da.len().saturating_sub(2)], prefix);
    let right = broadcast("batch", &db[..db.len().saturating_sub(2)], prefix);
    let t = if da.len() == 1 && db.len() == 1 {
        "double"
    } else {
        ty(dt)
    };
    format!(
        r#"const U batch=i/{m}ULL/{n}ULL;
        const U row=(({left})*{m}ULL+i/{n}ULL%{m}ULL)*{k}ULL;
        const U col=({right})*{k}ULL*{n}ULL+i%{n}ULL;
        {t} acc=0;
        for(U j=0;j<{k}ULL;++j) acc+=({t})a[row+j]*({t})b[col+j*{n}ULL];
        out[i]=acc;"#
    )
}

fn reduce(x: &TensorSpec, axes: &[usize], op: &Primitive) -> String {
    let mean = matches!(op, Primitive::Mean(..));
    if x.shape.elem_count() == 0 {
        return "out[i]=0;".into();
    }
    let mut lane = vec![];
    let mut strides = vec![];
    let mut outer = vec![];
    let mut bases = vec![];
    for (axis, (&dim, stride)) in x
        .shape
        .dims()
        .iter()
        .zip(x.shape.stride_contiguous())
        .enumerate()
    {
        if axes.contains(&axis) {
            lane.push(dim);
            strides.push(stride)
        } else {
            outer.push(dim);
            bases.push(stride)
        }
    }
    let size = lane.iter().product::<usize>();
    let base = offset("i", &outer, &bases);
    let delta = offset("j", &lane, &strides);
    let t = if mean { "double" } else { ty(x.dtype) };
    if matches!(op, Primitive::Min(..) | Primitive::Max(..)) {
        let cmp = if matches!(op, Primitive::Min(..)) {
            "<"
        } else {
            ">"
        };
        return format!(
            "const U base={base}; {t} acc=a[base]; for(U j=1;j<{size}ULL;++j) {{ {t} v=a[base+({delta})]; if (v {cmp} acc || (!isnan(acc) && isnan(v))) acc=v; }} out[i]=acc;"
        );
    }
    let result = if mean {
        format!("acc / {size}ULL")
    } else {
        "acc".into()
    };
    format!(
        "const U base={base}; {t} acc=0; for(U j=0;j<{size}ULL;++j) acc+=a[base+({delta})]; out[i]={result};"
    )
}

// Each destination has one writer, including when a gather contains
// duplicates. The reverse table is a stable list of source coordinates.
fn indexed(action: &IndexAction, has_base: bool) -> Result<(String, Vec<u64>)> {
    let (full, selected, indices, axis, shared, scatter) = action.native_parts();
    let init = if has_base {
        "a[i]"
    } else if action.is_placement() {
        "-0.0"
    } else {
        "0.0"
    };
    if selected.elem_count() == 0 {
        return Ok((format!("out[i]={init};"), vec![]));
    }
    let ids = indices.to_dtype(DType::I64)?.to_vec::<i64>()?;
    let dims = selected.dims();
    let strides = full.stride_contiguous();
    let lane = selected.stride_contiguous()[axis];
    let mut positions = Vec::new();
    let count = if shared {
        dims[axis]
    } else {
        selected.elem_count()
    };
    let width = if shared {
        full.dims()[axis]
    } else {
        full.elem_count()
    };
    positions
        .try_reserve_exact(count)
        .map_err(|_| Error::ShapeElementCountOverflow)?;
    for (i, &raw) in ids.iter().enumerate() {
        if raw < 0 || raw as usize >= full.dims()[axis] {
            return Err(Error::InvalidArgument {
                op: action.name(),
                reason: "invalid coordinate in CUDA lowering",
            });
        }
        let mut pos = raw as usize;
        if !shared {
            pos *= strides[axis];
            let mut rest = i;
            for j in (0..dims.len()).rev() {
                if j != axis {
                    pos += rest % dims[j] * strides[j];
                }
                rest /= dims[j];
            }
        }
        positions.push(pos as u64);
    }
    if positions.len() != count {
        return Err(Error::InvalidArgument {
            op: action.name(),
            reason: "invalid index length",
        });
    }
    let from = if scatter { width } else { count };
    let to = if scatter { count } else { width };
    let coords = if shared {
        format!(
            "const U axis=i/{lane}ULL%{from}ULL, base=(i/{lane}ULL/{from}ULL)*{to}ULL*{lane}ULL+i%{lane}ULL;"
        )
    } else {
        "const U axis=i,base=0;".into()
    };
    let step = if shared { lane } else { 1 };
    if !scatter {
        return Ok((
            format!("{coords} out[i]=a[base+map[axis]*{step}ULL];"),
            positions,
        ));
    }
    let mut table = Vec::<u64>::new();
    let length = width
        .checked_add(1)
        .and_then(|n| n.checked_add(count))
        .ok_or(Error::ShapeElementCountOverflow)?;
    table
        .try_reserve_exact(length)
        .map_err(|_| Error::ShapeElementCountOverflow)?;
    table.resize(length, 0);
    for &dest in &positions {
        table[dest as usize] += 1;
    }
    let mut cursor = (width + 1) as u64;
    for end in &mut table[..width] {
        cursor += *end;
        *end = cursor;
    }
    table[width] = cursor;
    for (j, dest) in positions.into_iter().enumerate().rev() {
        let p = &mut table[dest as usize];
        *p -= 1;
        let slot = *p as usize;
        table[slot] = j as u64;
    }
    let src = if has_base { "b" } else { "a" };
    Ok((
        format!(
            "{coords} auto acc=(decltype(out[0]+out[0])){init}; for(U j=map[axis];j<map[axis+1];++j) acc+={src}[base+map[j]*{step}ULL]; out[i]=acc;"
        ),
        table,
    ))
}

pub(super) const HEADER: &str = "typedef unsigned long long U;\n";
pub(super) fn kernel(p: &Program, s: &Definition, i: usize, code: &mut String) -> Result<Vec<u64>> {
    use Primitive::*;
    let spec = |j: usize| p.spec(s.args[j]);
    let shape = &s.spec.shape;
    let n = shape.elem_count();
    let t = ty(s.spec.dtype);
    let mut table = Vec::new();
    let unsupported = || Error::UnsupportedBackendOperation { op: s.op.name() };
    let body = match &s.op {
        Random(_) | Loop(_) | Branch(_) | LoopIndex | LoopGuard => return Err(unsupported()),
        Constant(_) => unreachable!("uploaded during lowering"),
        _ if n == 0 => return Ok(table),
        Matmul => matrix(&spec(0).shape, &spec(1).shape, shape, s.spec.dtype),
        Index(action) | IndexedAdd(action) => {
            let (body, mapping) = indexed(action, s.args.len() == 2)?;
            table = mapping;
            body
        }
        Sum(axes, _) | Mean(axes, _) | Min(axes, _) | Max(axes, _) => reduce(spec(0), axes, &s.op),
        Permute(axes) => {
            let st = spec(0).shape.stride_contiguous();
            let strides = axes.iter().map(|&j| st[j]).collect::<Vec<_>>();
            format!("out[i]=a[{}];", offset("i", shape.dims(), &strides))
        }
        Cast(_) | Reshape(_) | StopGradient => "out[i]=a[i];".into(),
        Scalar(x, _) => format!("out[i]={};", literal(*x)),
        op => {
            let mut loads = String::new();
            for (j, &arg) in s.args.iter().enumerate() {
                let address = broadcast("i", p.spec(arg).shape.dims(), shape.dims());
                let (v, name) = [("x", "a"), ("y", "b"), ("z", "c")][j];
                write!(loads, "const {t} {v}={name}[{address}]; ").expect("string");
            }
            let expr = match op {
                Add => "x+y",
                Sub => "x-y",
                Mul => "x*y",
                Div => "x/y",
                Less => "x<y",
                Eq => "x==y",
                Ne => "x!=y",
                Le => "x<=y",
                Ge => "x>=y",
                Neg => "-x",
                Pow => "pow((double)x,(double)y)",
                Atan2 => "atan2((double)x,(double)y)",
                Hypot => "hypot((double)x,(double)y)",
                WhereCond => "x != 0 ? y : z",
                Abs => "fabs((double)x)",
                Minimum => "fmin((double)x,(double)y)",
                Maximum => "fmax((double)x,(double)y)",
                Log1p => "log1p((double)x)",
                Expm1 => "expm1((double)x)",
                Asin => "asin((double)x)",
                Acos => "acos((double)x)",
                Atan => "atan((double)x)",
                Sinh => "sinh((double)x)",
                Cosh => "cosh((double)x)",
                Asinh => "asinh((double)x)",
                Acosh => "acosh((double)x)",
                Atanh => "atanh((double)x)",
                Softplus => "fmax((double)x,0.0)+log1p(exp(-fabs((double)x)))",
                Deg2Rad => "(double)x * 0.017453292519943295",
                Rad2Deg => "(double)x * 57.29577951308232",
                Copy | Contiguous | ForceContiguous => "x",
                Floor => "floor((double)x)",
                Sin => "sin((double)x)",
                Cos => "cos((double)x)",
                Tanh => "tanh((double)x)",
                Exp => "exp(x)",
                Log => "log(x)",
                Sqrt => "sqrt(x)",
                Sigmoid => "x>=0 ? 1.0/(1.0+exp(-(double)x)) : exp((double)x)/(1.0+exp((double)x))",
                Broadcast(_) => "x",
                Powf(y) => &format!("pow((double)x,{})", literal(*y)),
                Special(crate::Special::Erf) => "erf((double)x)",
                Special(crate::Special::Erfc) => "erfc((double)x)",
                _ => return Err(unsupported()),
            };
            format!("{loads}out[i]={expr};")
        }
    };
    write!(code, "extern \"C\" __global__ void rv_{i}({t} *out").expect("string");
    for (j, &arg) in s.args.iter().enumerate() {
        let name = ["a", "b", "c"][j];
        write!(code, ",const {} *{name}", ty(p.spec(arg).dtype)).expect("string");
    }
    if !table.is_empty() {
        code.push_str(",const U *map")
    }
    writeln!(code,"){{ for(U i=(U)blockIdx.x*blockDim.x+threadIdx.x;i<{n}ULL;i+=(U)gridDim.x*blockDim.x){{ {body} }} }}").expect("string");
    Ok(table)
}
