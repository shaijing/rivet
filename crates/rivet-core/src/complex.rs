//! Complex CPU arrays backed by an ordinary differentiable tensor whose
//! final dimension contains the real and imaginary components, in that order.
//! All public shape and axis arguments refer to the logical complex array.
use crate::{DType, Device, Error, FftNorm, Result, Shape, Tensor};

/// Storage precision of a pair of floating-point components.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComplexDType {
    C64,
    C128,
}

impl ComplexDType {
    pub fn name(self) -> &'static str {
        match self {
            Self::C64 => "complex64",
            Self::C128 => "complex128",
        }
    }
    pub fn real_dtype(self) -> DType {
        match self {
            Self::C64 => DType::F32,
            Self::C128 => DType::F64,
        }
    }
    fn component(dtype: DType) -> Result<Self> {
        match dtype {
            DType::F32 => Ok(Self::C64),
            DType::F64 => Ok(Self::C128),
            _ => Err(Error::UnsupportedDTypeForOp {
                op: "complex",
                dtype,
            }),
        }
    }
    pub fn promote(self, other: Self) -> Self {
        if self == Self::C128 || other == Self::C128 {
            Self::C128
        } else {
            Self::C64
        }
    }
}

/// A complex array with interleaved components and a logical shape excluding
/// the pair axis. Arithmetic broadcasts logical dimensions from the right.
#[derive(Clone, Debug)]
pub struct ComplexTensor {
    packed: Tensor,
    shape: Shape,
    dtype: ComplexDType,
}

impl ComplexTensor {
    /// Reuse a packed FFT result or materialize interleaved pairs if needed.
    pub fn from_packed(packed: Tensor) -> Result<Self> {
        let dtype = ComplexDType::component(packed.dtype())?;
        let [dims @ .., 2] = packed.dims() else {
            return Err(Error::InvalidArgument {
                op: "complex",
                reason: "expected a trailing component axis of length 2",
            });
        };
        let shape = Shape::from(dims);
        let packed = if packed.stride().last() == Some(&1) {
            packed
        } else {
            packed.contiguous()?
        };
        Ok(Self {
            packed,
            shape,
            dtype,
        })
    }

    /// Broadcast real components and promote F32/F64 to the wider format.
    pub fn from_parts(real: &Tensor, imag: &Tensor) -> Result<Self> {
        let dtype = ComplexDType::component(real.dtype())?
            .promote(ComplexDType::component(imag.dtype())?)
            .real_dtype();
        let shape = real.shape().broadcast_shape_binary_op(imag.shape())?;
        let part = |t: &Tensor| {
            let t = t.to_dtype(dtype)?;
            if t.shape() == &shape {
                Ok(t)
            } else {
                t.broadcast_as(&shape)
            }
        };
        Self::from_packed(Tensor::stack(&[&part(real)?, &part(imag)?], shape.rank())?)
    }
    pub fn from_real(real: &Tensor) -> Result<Self> {
        Self::from_parts(real, &Tensor::zeros((), real.dtype(), real.device())?)
    }
    pub fn packed(&self) -> &Tensor {
        &self.packed
    }
    pub fn into_packed(self) -> Tensor {
        self.packed
    }
    pub fn dtype(&self) -> ComplexDType {
        self.dtype
    }
    pub fn device(&self) -> &Device {
        self.packed.device()
    }
    pub fn shape(&self) -> &Shape {
        &self.shape
    }
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }
    pub fn elem_count(&self) -> usize {
        self.shape.elem_count()
    }
    pub fn to_dtype(&self, dtype: ComplexDType) -> Result<Self> {
        Self::from_packed(self.packed.to_dtype(dtype.real_dtype())?)
    }

    fn component(&self, index: usize) -> Result<Tensor> {
        // A fixed read has a directly transposable tape fragment. Ordinary
        // untracked reads can expose the corresponding strided view.
        #[cfg(feature = "autograd")]
        if self.packed.requires_grad() {
            let ids = Tensor::from_slice(&[index as u8], 1, self.device())?;
            return self
                .packed
                .index_select(&ids, self.rank())?
                .squeeze(self.rank());
        }
        self.packed.get_on_dim(self.rank(), index)
    }

    pub fn real(&self) -> Result<Tensor> {
        self.component(0)
    }
    pub fn imag(&self) -> Result<Tensor> {
        self.component(1)
    }
    pub fn conj(&self) -> Result<Self> {
        Self::from_parts(&self.real()?, &self.imag()?.neg()?)
    }
    pub fn neg(&self) -> Result<Self> {
        Self::from_packed(self.packed.neg()?)
    }
    /// Transpose the final two logical dimensions without conjugation.
    pub fn t(&self) -> Result<Self> {
        if self.rank() < 2 {
            return Err(Error::InvalidRank {
                expected: 2,
                actual: self.rank(),
            });
        }
        Self::from_packed(self.packed.transpose(self.rank() - 2, self.rank() - 1)?)
    }
    pub fn hermitian(&self) -> Result<Self> {
        self.t()?.conj()
    }

    fn promote(&self, rhs: &Self) -> Result<(Self, Self)> {
        let dtype = self.dtype.promote(rhs.dtype);
        Ok((self.to_dtype(dtype)?, rhs.to_dtype(dtype)?))
    }
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        let (a, b) = self.promote(rhs)?;
        Self::from_packed(a.packed.broadcast_add(&b.packed)?)
    }
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        let (a, b) = self.promote(rhs)?;
        Self::from_packed(a.packed.broadcast_sub(&b.packed)?)
    }

    fn product(&self, rhs: &Self, op: fn(&Tensor, &Tensor) -> Result<Tensor>) -> Result<Self> {
        let (a, b) = self.promote(rhs)?;
        let (x, y, u, v) = (a.real()?, a.imag()?, b.real()?, b.imag()?);
        let real = op(&x, &u)?.sub(&op(&y, &v)?)?;
        let imag = op(&x, &v)?.add(&op(&y, &u)?)?;
        Self::from_parts(&real, &imag)
    }
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.product(rhs, Tensor::broadcast_mul)
    }
    /// Matrix product with standard vector promotion and batch broadcasting.
    /// The left operand is not conjugated implicitly.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        self.product(rhs, Tensor::broadcast_matmul)
    }
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        let (a, b) = self.promote(rhs)?;
        let (u, v) = (b.real()?, b.imag()?);
        // Normalize before forming the squared denominator to avoid
        // overflow and underflow for large or tiny finite divisors.
        let scale = u.abs()?.maximum(&v.abs()?)?;
        let (u, v) = (u.div(&scale)?, v.div(&scale)?);
        let d = u.square()?.add(&v.square()?)?;
        let x = a.real()?.broadcast_div(&scale)?;
        let y = a.imag()?.broadcast_div(&scale)?;
        let real = x
            .broadcast_mul(&u)?
            .add(&y.broadcast_mul(&v)?)?
            .broadcast_div(&d)?;
        let imag = y
            .broadcast_mul(&u)?
            .sub(&x.broadcast_mul(&v)?)?
            .broadcast_div(&d)?;
        Self::from_parts(&real, &imag)
    }
    pub fn add_real(&self, rhs: &Tensor) -> Result<Self> {
        self.add(&Self::from_real(rhs)?)
    }
    pub fn sub_real(&self, rhs: &Tensor) -> Result<Self> {
        self.sub(&Self::from_real(rhs)?)
    }
    pub fn mul_real(&self, rhs: &Tensor) -> Result<Self> {
        self.mul(&Self::from_real(rhs)?)
    }
    pub fn div_real(&self, rhs: &Tensor) -> Result<Self> {
        self.div(&Self::from_real(rhs)?)
    }
    pub fn matmul_real(&self, rhs: &Tensor) -> Result<Self> {
        self.matmul(&Self::from_real(rhs)?)
    }

    pub fn exp(&self) -> Result<Self> {
        let scale = self.real()?.exp()?;
        let y = self.imag()?;
        Self::from_parts(&scale.mul(&y.cos()?)?, &scale.mul(&y.sin()?)?)
    }
    pub fn abs_square(&self) -> Result<Tensor> {
        self.packed.square()?.sum(self.rank())
    }
    pub fn abs(&self) -> Result<Tensor> {
        self.real()?.hypot(&self.imag()?)
    }
    pub fn sum(&self, dim: isize, keepdim: bool) -> Result<Self> {
        self.sum_dims(&[dim], keepdim)
    }
    pub fn sum_all(&self) -> Result<Self> {
        self.sum_dims(&(0..self.rank() as isize).collect::<Vec<_>>(), false)
    }
    pub fn sum_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        let rank = self.rank();
        let axes = dims
            .iter()
            .map(|&axis| {
                if axis < 0 {
                    rank.checked_sub(axis.unsigned_abs())
                } else {
                    ((axis as usize) < rank).then_some(axis as usize)
                }
                .map(|v| v as isize)
                .ok_or(Error::InvalidAxis { axis, rank })
            })
            .collect::<Result<Vec<_>>>()?;
        Self::from_packed(self.packed.sum_dims(&axes, keepdim)?)
    }
    pub fn fft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        Self::from_packed(self.packed.fft_complex(dim, n, norm)?)
    }
    pub fn ifft(&self, dim: isize, n: Option<usize>, norm: FftNorm) -> Result<Self> {
        Self::from_packed(self.packed.ifft(dim, n, norm)?)
    }
}

#[cfg(feature = "autograd")]
impl ComplexTensor {
    pub fn require_grad(&self) -> Result<Self> {
        Self::from_packed(self.packed.require_grad()?)
    }
    pub fn requires_grad(&self) -> bool {
        self.packed.requires_grad()
    }
    pub fn detach(&self) -> Self {
        Self {
            packed: self.packed.detach(),
            ..self.clone()
        }
    }
    pub fn grad(&self) -> Result<Option<Self>> {
        self.packed.grad()?.map(Self::from_packed).transpose()
    }
    /// Accumulate the real-inner-product pullback of an explicit complex seed.
    pub fn backward(&self, seed: &Self) -> Result<()> {
        self.packed.backward_with(seed.packed())
    }
    pub fn zero_grad(&self) -> Result<()> {
        self.packed.zero_grad()
    }
}

macro_rules! binary {
    ($trait:ident,$op:ident,$real:ident) => {
        impl std::ops::$trait<&ComplexTensor> for &ComplexTensor {
            type Output = Result<ComplexTensor>;
            fn $op(self, rhs: &ComplexTensor) -> Self::Output {
                ComplexTensor::$op(self, rhs)
            }
        }
        impl std::ops::$trait<&Tensor> for &ComplexTensor {
            type Output = Result<ComplexTensor>;
            fn $op(self, rhs: &Tensor) -> Self::Output {
                self.$real(rhs)
            }
        }
        impl std::ops::$trait<&ComplexTensor> for &Tensor {
            type Output = Result<ComplexTensor>;
            fn $op(self, rhs: &ComplexTensor) -> Self::Output {
                ComplexTensor::from_real(self)?.$op(rhs)
            }
        }
    };
}
binary!(Add, add, add_real);
binary!(Sub, sub, sub_real);
binary!(Mul, mul, mul_real);
binary!(Div, div, div_real);

impl std::ops::Neg for &ComplexTensor {
    type Output = Result<ComplexTensor>;
    fn neg(self) -> Self::Output {
        ComplexTensor::neg(self)
    }
}
