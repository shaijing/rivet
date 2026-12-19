//! Separate hashable static controls from runtime scalar operands at the call boundary.

use crate::jit::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StaticValue {
    Bool(bool),
    Int(i64),
    /// IEEE bits preserve signed zero and NaN payloads.
    Float(u64),
    String(String),
    Tuple(Vec<StaticValue>),
    None,
}

#[derive(Clone, Debug)]
pub enum JitArg {
    Tensor(Tensor),
    Value(StaticValue),
}
impl From<Tensor> for JitArg {
    fn from(x: Tensor) -> Self {
        Self::Tensor(x)
    }
}
impl From<i64> for JitArg {
    fn from(x: i64) -> Self {
        Self::Value(StaticValue::Int(x))
    }
}
impl From<f64> for JitArg {
    fn from(x: f64) -> Self {
        Self::Value(StaticValue::Float(x.to_bits()))
    }
}
impl From<bool> for JitArg {
    fn from(x: bool) -> Self {
        Self::Value(StaticValue::Bool(x))
    }
}
impl JitArg {
    pub fn tensor(&self) -> rivet_core::Result<&Tensor> {
        match self {
            Self::Tensor(x) => Ok(x),
            _ => Err(rivet_core::Error::Ir(
                "expected a dynamic JIT argument".into(),
            )),
        }
    }
    pub fn static_int(&self) -> rivet_core::Result<i64> {
        match self {
            Self::Value(StaticValue::Int(x)) => Ok(*x),
            _ => Err(rivet_core::Error::Ir("expected a static integer".into())),
        }
    }
}

/// Indices refer to the ordered call arguments. Pass the corresponding
/// parameter names to `call_named` when using static_argnames.
#[derive(Default, Clone, Debug)]
pub struct JitOptions {
    pub static_argnums: Vec<usize>,
    pub static_argnames: Vec<String>,
}

#[derive(Clone, PartialEq, Eq, Default)]
pub(super) struct JitSignature {
    names: Vec<String>,
    constants: Vec<(usize, StaticValue)>,
    pub(super) weak: Vec<usize>,
}
impl JitSignature {
    pub(super) fn difference(&self, other: &Self) -> &'static str {
        if self.names != other.names {
            "argument_structure"
        } else if self.constants != other.constants {
            "static_argument"
        } else {
            "weak_type"
        }
    }
}

impl<M: Clone> JitCache<M> {
    /// Runtime numbers reach the callback as weak rank-zero tensors.
    /// Static values reach it unchanged and participate in specialization.
    pub fn run_args(
        &self,
        args: &[JitArg],
        names: &[String],
        options: &JitOptions,
        trace: impl FnOnce(&[JitArg]) -> rivet_core::Result<(Vec<Tensor>, M)>,
    ) -> Result<(Vec<Tensor>, M)> {
        if (!names.is_empty() && names.len() != args.len())
            || options.static_argnums.iter().any(|&i| i >= args.len())
            || options.static_argnames.iter().any(|s| !names.contains(s))
        {
            return Err(Error::Signature("invalid static argument name or position"));
        }
        let device = args
            .iter()
            .find_map(|x| match x {
                JitArg::Tensor(t) => Some(*t.device()),
                _ => None,
            })
            .unwrap_or_else(|| match &self.clients {
                Clients::Fixed(client) => *client.device(),
                _ => Device::Cpu,
            });
        let mut key = JitSignature {
            names: names.to_vec(),
            ..Default::default()
        };
        let mut inputs = Vec::with_capacity(args.len());
        for (i, x) in args.iter().enumerate() {
            if options.static_argnums.contains(&i)
                || names
                    .get(i)
                    .is_some_and(|s| options.static_argnames.contains(s))
            {
                let JitArg::Value(v) = x else {
                    return Err(Error::Signature("a Tensor cannot be a static argument"));
                };
                key.constants.push((i, v.clone()));
                continue;
            }
            let x = match x {
                JitArg::Tensor(t) => {
                    if t.is_weak_scalar() {
                        key.weak.push(inputs.len());
                    }
                    t.clone()
                }
                JitArg::Value(v) => {
                    key.weak.push(inputs.len());
                    match v {
                        StaticValue::Int(z) => Tensor::from_slice(&[*z], (), &device)?,
                        StaticValue::Bool(z) => Tensor::from_slice(&[u8::from(*z)], (), &device)?,
                        StaticValue::Float(z) => {
                            Tensor::from_slice(&[f64::from_bits(*z)], (), &device)?
                        }
                        _ => {
                            return Err(Error::Signature(
                                "non-numeric values must be static JIT arguments",
                            ));
                        }
                    }
                }
            };
            inputs.push(x);
        }
        self.run_specialized(&inputs, &key, |xs| {
            let mut traced = xs.iter().cloned().map(JitArg::Tensor).collect::<Vec<_>>();
            for (i, value) in &key.constants {
                traced.insert(*i, JitArg::Value(value.clone()));
            }
            trace(&traced)
        })
    }
}

/// JIT with mixed static and dynamic inputs. The callback sees the same
/// argument order as the caller, with dynamic values replaced by tracers.
pub struct ParameterizedJit<F> {
    f: F,
    cache: JitCache<()>,
    options: JitOptions,
}
pub fn jit_with_options<F, O>(options: JitOptions, f: F) -> ParameterizedJit<F>
where
    F: Fn(&[JitArg]) -> rivet_core::Result<O>,
    O: DiffValue,
{
    ParameterizedJit {
        f,
        cache: JitCache::default(),
        options,
    }
}
impl XlaClient {
    pub fn jit_with_options<F, O>(&self, options: JitOptions, f: F) -> ParameterizedJit<F>
    where
        F: Fn(&[JitArg]) -> rivet_core::Result<O>,
        O: DiffValue,
    {
        ParameterizedJit {
            f,
            cache: JitCache::new(self.clone()),
            options,
        }
    }
}
impl<F> ParameterizedJit<F> {
    pub fn call<O: DiffValue>(&self, args: &[JitArg]) -> rivet_core::Result<O>
    where
        F: Fn(&[JitArg]) -> rivet_core::Result<O>,
    {
        self.call_named(&[], args)
    }
    pub fn call_named<O: DiffValue>(
        &self,
        names: &[String],
        args: &[JitArg],
    ) -> rivet_core::Result<O>
    where
        F: Fn(&[JitArg]) -> rivet_core::Result<O>,
    {
        let (ys, ()) = self.cache.run_args(args, names, &self.options, |xs| {
            Ok(((self.f)(xs)?.tensors(), ()))
        })?;
        O::from_tensors(ys)
    }
    pub fn cache_info(&self) -> CacheInfo {
        self.cache.cache_info()
    }
    pub fn clear_cache(&self) {
        self.cache.clear_cache()
    }
}
