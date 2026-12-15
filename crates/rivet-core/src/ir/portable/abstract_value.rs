//! Storage-independent value and tangent signatures.
use crate::ir::portable::{IrError, Result, TensorType};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElementType {
    Bool,
    U8,
    U32,
    I16,
    I32,
    I64,
    F16,
    BF16,
    F32,
    F64,
    C64,
    C128,
}
impl ElementType {
    pub fn name(self) -> &'static str {
        use ElementType::*;
        match self {
            Bool => "bool",
            U8 => "uint8",
            U32 => "uint32",
            I16 => "int16",
            I32 => "int32",
            I64 => "int64",
            F16 => "float16",
            BF16 => "bfloat16",
            F32 => "float32",
            F64 => "float64",
            C64 => "complex64",
            C128 => "complex128",
        }
    }
    pub fn parse(name: &str) -> Result<Self> {
        use ElementType::*;
        [Bool, U8, U32, I16, I32, I64, F16, BF16, F32, F64, C64, C128]
            .into_iter()
            .find(|e| e.name() == name)
            .ok_or_else(|| IrError(format!("unknown element type {name}")))
    }
    pub fn differentiable(self) -> bool {
        matches!(
            self,
            Self::F16 | Self::BF16 | Self::F32 | Self::F64 | Self::C64 | Self::C128
        )
    }
    pub fn byte_width(self) -> usize {
        use ElementType::*;
        match self {
            Bool | U8 => 1,
            I16 | F16 | BF16 => 2,
            U32 | I32 | F32 => 4,
            I64 | F64 | C64 => 8,
            C128 => 16,
        }
    }
}

pub type SymbolId = String;
pub type ShapeBindings = BTreeMap<SymbolId, usize>;
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DimExpr {
    Static(usize),
    Symbol(SymbolId),
    Add(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),
    Broadcast(Box<Self>, Box<Self>),
}
impl DimExpr {
    pub fn evaluate(&self, bindings: &ShapeBindings) -> Result<usize> {
        use DimExpr::*;
        match self {
            Static(n) => Ok(*n),
            Symbol(s) => bindings
                .get(s)
                .copied()
                .ok_or_else(|| IrError(format!("unbound dimension {s}"))),
            Add(a, b) => a
                .evaluate(bindings)?
                .checked_add(b.evaluate(bindings)?)
                .ok_or_else(|| IrError("dimension addition overflow".into())),
            Mul(a, b) => a
                .evaluate(bindings)?
                .checked_mul(b.evaluate(bindings)?)
                .ok_or_else(|| IrError("dimension product overflow".into())),
            Broadcast(a, b) => broadcast(a.evaluate(bindings)?, b.evaluate(bindings)?),
        }
    }
    pub fn broadcast(&self, b: &Self) -> Result<Self> {
        use DimExpr::*;
        match (self, b) {
            (Static(1), _) => Ok(b.clone()),
            (_, Static(1)) => Ok(self.clone()),
            (Static(a), Static(b)) => Ok(Static(broadcast(*a, *b)?)),
            _ if self == b => Ok(self.clone()),
            _ => Ok(Broadcast(Box::new(self.clone()), Box::new(b.clone()))),
        }
    }
}
fn broadcast(a: usize, b: usize) -> Result<usize> {
    if a == 1 {
        Ok(b)
    } else if b == 1 || a == b {
        Ok(a)
    } else {
        Err(IrError(format!("cannot broadcast dimensions {a} and {b}")))
    }
}
impl From<usize> for DimExpr {
    fn from(n: usize) -> Self {
        Self::Static(n)
    }
}
impl From<&str> for DimExpr {
    fn from(s: &str) -> Self {
        Self::Symbol(s.into())
    }
}
impl std::ops::Add for DimExpr {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::Add(Box::new(self), Box::new(rhs))
    }
}
impl std::ops::Mul for DimExpr {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(rhs))
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct ShapeExpr(pub Vec<DimExpr>);
impl ShapeExpr {
    pub fn concrete(dims: &[usize]) -> Self {
        Self(dims.iter().copied().map(DimExpr::Static).collect())
    }
    pub fn evaluate(&self, b: &ShapeBindings) -> Result<Vec<usize>> {
        self.0.iter().map(|d| d.evaluate(b)).collect()
    }
    pub fn elements(&self) -> DimExpr {
        self.0
            .iter()
            .cloned()
            .reduce(|a, b| a * b)
            .unwrap_or(DimExpr::Static(1))
    }
    pub fn broadcast(&self, other: &Self) -> Result<Self> {
        let (mut out, short) = if self.0.len() >= other.0.len() {
            (self.clone(), other)
        } else {
            (other.clone(), self)
        };
        for (a, b) in out.0.iter_mut().rev().zip(short.0.iter().rev()) {
            *a = a.broadcast(b)?
        }
        Ok(out)
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ShapeConstraint {
    Equal(DimExpr, DimExpr),
    AtLeast(DimExpr, usize),
    AtMost(DimExpr, usize),
    Divisible(DimExpr, usize),
    Broadcastable(DimExpr, DimExpr),
}
impl ShapeConstraint {
    pub fn check(&self, bindings: &ShapeBindings) -> Result<()> {
        use ShapeConstraint::*;
        let ok = match self {
            Equal(a, b) => a.evaluate(bindings)? == b.evaluate(bindings)?,
            AtLeast(a, n) => a.evaluate(bindings)? >= *n,
            AtMost(a, n) => a.evaluate(bindings)? <= *n,
            Divisible(a, n) => *n != 0 && a.evaluate(bindings)?.is_multiple_of(*n),
            Broadcastable(a, b) => broadcast(a.evaluate(bindings)?, b.evaluate(bindings)?).is_ok(),
        };
        if !ok {
            return Err(IrError(format!("shape guard failed: {self:?}")));
        }
        Ok(())
    }
}
/// Bind bare symbols first, then verify dependent dimensions in any order.
pub fn bind_shapes(
    patterns: &[ShapeExpr],
    actual: &[&[usize]],
    constraints: &[ShapeConstraint],
) -> Result<ShapeBindings> {
    if patterns.len() != actual.len() {
        return Err(IrError("shape input count mismatch".into()));
    }
    let mut b = ShapeBindings::new();
    for (p, dims) in patterns.iter().zip(actual) {
        if p.0.len() != dims.len() {
            return Err(IrError("input rank mismatch".into()));
        }
        for (d, &n) in p.0.iter().zip(*dims) {
            if let DimExpr::Symbol(s) = d
                && (s.is_empty() || b.insert(s.clone(), n).is_some_and(|v| v != n))
            {
                return Err(IrError(format!("inconsistent dimension {s}")));
            }
        }
    }
    for (p, dims) in patterns.iter().zip(actual) {
        if p.evaluate(&b)? != *dims {
            return Err(IrError(format!("shape guard failed: {p:?} != {dims:?}")));
        }
    }
    for guard in constraints {
        guard.check(&b)?
    }
    Ok(b)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AbstractTensorType {
    pub dtype: ElementType,
    pub shape: ShapeExpr,
    pub weak_type: bool,
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ValueType {
    Tensor(AbstractTensorType),
    Token(String),
    RandomKey(String),
    Index,
}
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TangentType {
    Tensor(AbstractTensorType),
    Float0(ShapeExpr),
    NoTangent,
}
impl ValueType {
    pub fn tensor(dtype: ElementType, shape: ShapeExpr, weak_type: bool) -> Self {
        Self::Tensor(AbstractTensorType {
            dtype,
            shape,
            weak_type,
        })
    }
    pub fn has_tensor_tangent(&self) -> bool {
        matches!(self,Self::Tensor(t) if t.dtype.differentiable())
    }
    pub fn tangent(&self) -> TangentType {
        match self {
            Self::Tensor(t) if t.dtype.differentiable() => TangentType::Tensor(t.clone()),
            Self::Tensor(t) => TangentType::Float0(t.shape.clone()),
            Self::Index => TangentType::Float0(ShapeExpr::default()),
            Self::RandomKey(_) | Self::Token(_) => TangentType::NoTangent,
        }
    }
    pub fn as_tensor(&self) -> Result<&AbstractTensorType> {
        match self {
            Self::Tensor(t) => Ok(t),
            _ => Err(IrError("expected tensor type".into())),
        }
    }
}
impl AbstractTensorType {
    pub fn specialize(&self, b: &ShapeBindings) -> Result<TensorType> {
        let dims = self.shape.evaluate(b)?;
        dims.iter()
            .try_fold(self.dtype.byte_width(), |n, &d| n.checked_mul(d))
            .ok_or_else(|| IrError("tensor byte size overflow".into()))?;
        Ok(TensorType {
            element: self.dtype,
            dims,
        })
    }
}
impl TensorType {
    pub fn value_type(&self) -> ValueType {
        ValueType::tensor(self.element, ShapeExpr::concrete(&self.dims), false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::portable::{Builder, Function};
    #[test]
    fn all_elements_roundtrip() -> Result<()> {
        use ElementType::*;
        let elems = [Bool, U8, U32, I16, I32, I64, F16, BF16, F32, F64, C64, C128];
        let types = elems
            .iter()
            .map(|&element| TensorType {
                element,
                dims: vec![2, 3],
            })
            .collect::<Vec<_>>();
        let f = Builder::new(types.clone(), types.clone())
            .finish(&(0..types.len()).collect::<Vec<_>>())?;
        let plan = Function::parse(&f.text())?.freeze()?;
        assert_eq!(plan.inputs, types);
        for (v, element) in plan.values.iter().zip(elems) {
            assert_eq!(
                matches!(v.ty.tangent(), TangentType::Tensor(_)),
                element.differentiable()
            )
        }
        assert_eq!(
            ValueType::RandomKey("key".into()).tangent(),
            TangentType::NoTangent
        );
        assert_eq!(
            ValueType::Token("state".into()).tangent(),
            TangentType::NoTangent
        );
        assert_eq!(
            ValueType::Index.tangent(),
            TangentType::Float0(ShapeExpr::default())
        );
        Ok(())
    }
    #[test]
    fn symbols_are_bound_before_expression_checks() -> Result<()> {
        let b = DimExpr::from("B");
        let s = ShapeExpr(vec![b.clone() * 2.into() + 1.into(), b.clone()]);
        assert_eq!(bind_shapes(&[s], &[&[7, 3]], &[])?["B"], 3);
        assert_eq!(
            b.broadcast(&0.into())?
                .evaluate(&ShapeBindings::from([("B".into(), 1)]))?,
            0
        );
        assert!(
            (b.clone() + 1.into())
                .evaluate(&ShapeBindings::from([("B".into(), usize::MAX)]))
                .is_err()
        );
        assert!(b.evaluate(&Default::default()).is_err());
        Ok(())
    }
}
