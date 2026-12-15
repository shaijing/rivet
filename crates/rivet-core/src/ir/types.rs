//! The portable type layer also describes values without Tensor storage.
use super::{Expr, Primitive, TensorSpec};
pub use crate::ir::portable::{
    AbstractTensorType, DimExpr, ElementType, ShapeBindings, ShapeConstraint, ShapeExpr, SymbolId,
    TangentType, ValueType,
};
use crate::{DType, Device, Error, Result, Tensor};

impl From<DType> for ElementType {
    fn from(d: DType) -> Self {
        match d {
            DType::U8 => Self::U8,
            DType::U32 => Self::U32,
            DType::I16 => Self::I16,
            DType::I32 => Self::I32,
            DType::I64 => Self::I64,
            DType::F16 => Self::F16,
            DType::BF16 => Self::BF16,
            DType::F32 => Self::F32,
            DType::F64 => Self::F64,
        }
    }
}
impl TryFrom<ElementType> for DType {
    type Error = Error;
    fn try_from(t: ElementType) -> Result<Self> {
        Ok(match t {
            ElementType::U8 => Self::U8,
            ElementType::U32 => Self::U32,
            ElementType::I16 => Self::I16,
            ElementType::I32 => Self::I32,
            ElementType::I64 => Self::I64,
            ElementType::F16 => Self::F16,
            ElementType::BF16 => Self::BF16,
            ElementType::F32 => Self::F32,
            ElementType::F64 => Self::F64,
            _ => {
                return Err(Error::Compilation(format!(
                    "{} has no runtime Tensor storage",
                    t.name()
                )));
            }
        })
    }
}

impl TensorSpec {
    pub fn value_type(&self) -> ValueType {
        ValueType::tensor(
            self.dtype.into(),
            ShapeExpr::concrete(self.shape.dims()),
            false,
        )
    }
    pub fn tangent_type(&self) -> TangentType {
        self.value_type().tangent()
    }
    pub fn from_abstract(
        value: &ValueType,
        bindings: &ShapeBindings,
        device: Device,
    ) -> Result<Self> {
        let t = value
            .as_tensor()
            .and_then(|t| t.specialize(bindings))
            .map_err(super::staging::compilation)?;
        Self::new(t.dims, t.element.try_into()?, device)
    }
}

fn integer_fits(n: i64, dtype: DType) -> bool {
    match dtype {
        DType::I64 => true,
        DType::I32 => i32::try_from(n).is_ok(),
        DType::I16 => i16::try_from(n).is_ok(),
        DType::U32 => u32::try_from(n).is_ok(),
        DType::U8 => u8::try_from(n).is_ok(),
        _ => false,
    }
}
impl Expr {
    /// Exact integer literals avoid passing indices through floating point.
    pub fn integer(&self, n: i64, dtype: DType) -> Result<Self> {
        let valid = integer_fits(n, dtype);
        if !valid {
            return Err(super::invalid("expected a representable integer literal"));
        }
        self.constant(&Tensor::full(n, (), &self.spec().device)?.to_dtype(dtype)?)
    }
}

impl Primitive {
    pub(super) fn check_numeric(&self, dtype: DType) -> Result<()> {
        let supported = match self {
            Primitive::Scalar(x, _) if dtype.is_int() => {
                x.fract() == 0. && x.abs() < 9007199254740992. && integer_fits(*x as i64, dtype)
            }
            _ => supports_dtype(self.kind(), dtype),
        };
        if !supported {
            return Err(Error::UnsupportedDTypeForOp {
                op: self.name(),
                dtype,
            });
        }
        Ok(())
    }
}

pub(super) fn supports_dtype(kind: crate::OpKind, dtype: DType) -> bool {
    use crate::OpKind::*;
    match kind {
        Factor | FactorJvp | FactorVjp | RandomNormal | RandomUniform => {
            matches!(dtype, DType::F32 | DType::F64)
        }
        Div | Pow | Powf | Sin | Cos | Log1p | Expm1 | Asin | Acos | Atan | Sinh | Cosh | Asinh
        | Acosh | Atanh | Deg2Rad | Rad2Deg | Softplus | Exp | Log | Tanh | Sqrt | Sigmoid
        | Atan2 | Hypot | Matmul | Mean => dtype.is_float(),
        Neg => !matches!(dtype, DType::U8 | DType::U32),
        _ if kind.schema().category == crate::ops::Category::Special => {
            matches!(dtype, DType::F32 | DType::F64)
        }
        _ => true,
    }
}
