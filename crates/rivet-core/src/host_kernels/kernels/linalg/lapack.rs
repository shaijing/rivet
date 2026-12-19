//! LAPACKE overwrites its operands. Pack logical values once, then publish
//! the overwritten aligned allocations as tensor results whenever possible.
use super::{LinearFloat, adapter::finish};
use crate::host_kernels::{AlignedBuffer, AlignedBufferBuilder, storage::copy_logical};
use crate::{DType, Error, OpParams, Result, Tensor};
use rivet_blas_sys::lapacke::*;

macro_rules! real {
    ($x:ident, $method:ident $(, $rhs:ident)?) => {
        match $x.dtype() {
            DType::F32 => Matrix::<f32>::pack($x)?.$method($($rhs)?),
            DType::F64 => Matrix::<f64>::pack($x)?.$method($($rhs)?),
            dtype => Err(Error::UnsupportedDTypeForOp { op: stringify!($method), dtype }),
        }
    }
}

host_kernels! { KERNELS;
    F32_F64 => [
        Solve: Output(|[a, b], OpParams::None| real!(a, solve, b)),
        Inv: Output(|[a], OpParams::None| real!(a, inv)),
        Det: Output(|[a], OpParams::None| real!(a, det)),
        Cholesky: Output(|[a], OpParams::None| real!(a, cholesky)),
        Lu: Output(|[a], OpParams::None| real!(a, factors)),
        Qr: Output(|[a], OpParams::None| real!(a, qr)),
        Svd: Output(|[a], OpParams::None| real!(a, svd)),
        Eigh: Output(|[a], OpParams::None| real!(a, eigh)),
    ],
}

pub(crate) use rivet_kernels::lapack::Factor;
impl From<rivet_kernels::lapack::Error> for Error {
    fn from(err: rivet_kernels::lapack::Error) -> Self {
        use rivet_kernels::lapack::Error::*;
        match err {
            Lapack { routine, info } => Self::Lapack { routine, info },
            SingularPivot { index } => Self::SingularPivot { index },
            NotPositiveDefinite { minor } => Self::NotPositiveDefinite { minor },
            ShapeElementCountOverflow => Self::ShapeElementCountOverflow,
        }
    }
}
fn zeros<T: Copy + Default>(len: usize) -> Result<AlignedBuffer<T>> {
    let mut buf = AlignedBufferBuilder::new(len)?;
    buf.extend_repeated(T::default(), len)?;
    buf.finish().map_err(Into::into)
}

struct Matrix<T> {
    data: AlignedBuffer<T>,
    m: usize,
    n: usize,
}

impl<T: LinearFloat> Matrix<T> {
    fn pack(a: &Tensor) -> Result<Self> {
        crate::host_kernels::init_openblas();
        let [m, n] = *a.dims() else {
            return Err(Error::InvalidArgument {
                op: "lapack",
                reason: "expected a matrix",
            });
        };
        // Internal bindings can also be invoked directly. Never truncate a
        // dimension when passing it to the LP64 interface.
        if m > LapackInt::MAX as usize || n > LapackInt::MAX as usize {
            return Err(Error::ShapeElementCountOverflow);
        }
        let data = copy_logical(a.storage()?.as_slice::<T>()?, a.layout()?)?;
        Ok(Self { m, n, data })
    }

    fn square(&self) -> Result<LapackInt> {
        if self.m != self.n {
            return Err(Error::InvalidArgument {
                op: "lapack",
                reason: "expected a square matrix",
            });
        }
        self.n
            .try_into()
            .map_err(|_| Error::ShapeElementCountOverflow)
    }
}

macro_rules! lapack {
    ($t:ty) => {
        impl Matrix<$t> {
            fn solve(mut self, b: &Tensor) -> Result<Tensor> {
                let n = self.square()? as usize;
                let cols = match b.dims() {
                    [rows] if *rows == n => 1,
                    [rows, cols] if *rows == n => *cols,
                    _ => {
                        return Err(Error::InvalidArgument {
                            op: "solve",
                            reason: "incompatible right-hand side",
                        });
                    }
                };
                let mut rhs = copy_logical(b.storage()?.as_slice::<$t>()?, b.layout()?)?;
                <$t>::solve(n, cols, self.data.as_mut_slice(), rhs.as_mut_slice())?;
                finish(rhs, b.shape().clone())
            }
            fn inv(mut self) -> Result<Tensor> {
                let n = self.square()? as usize;
                <$t>::inverse(n, self.data.as_mut_slice())?;
                finish(self.data, [n, n])
            }
            fn det(mut self) -> Result<Tensor> {
                let n = self.square()? as usize;
                let value = <$t>::determinant(n, self.data.as_mut_slice())?;
                finish(AlignedBuffer::from_slice(&[value])?, ())
            }
            fn cholesky(mut self) -> Result<Tensor> {
                self.square()?;
                <$t>::potrf(self.n, self.data.as_mut_slice())?;
                finish(self.data, [self.n, self.n])
            }
            fn factors(mut self) -> Result<(Tensor, Tensor, Tensor)> {
                let (m, n) = (self.m, self.n);
                let k = m.min(n);
                let mut p = zeros(m.checked_mul(m).ok_or(Error::ShapeElementCountOverflow)?)?;
                let mut l = zeros(m * k)?;
                let mut u = zeros(k * n)?;
                <$t>::getrf(
                    m,
                    n,
                    self.data.as_mut_slice(),
                    p.as_mut_slice(),
                    l.as_mut_slice(),
                    u.as_mut_slice(),
                )?;
                Ok((finish(p, [m, m])?, finish(l, [m, k])?, finish(u, [k, n])?))
            }
            fn eigh(mut self) -> Result<(Tensor, Tensor)> {
                self.square()?;
                let mut w = zeros(self.n)?;
                <$t>::syev(self.n, self.data.as_mut_slice(), w.as_mut_slice())?;
                Ok((finish(w, [self.n])?, finish(self.data, [self.n, self.n])?))
            }
            fn qr(mut self) -> Result<(Tensor, Tensor)> {
                let (m, n) = (self.m, self.n);
                let k = m.min(n);
                let mut r = zeros(k * n)?;
                <$t>::geqrf(m, n, self.data.as_mut_slice(), r.as_mut_slice())?;
                let q = if k == n || k == 0 {
                    self.data
                } else {
                    AlignedBuffer::from_slice(&self.data[..m * k])?
                };
                Ok((finish(q, [m, k])?, finish(r, [k, n])?))
            }
            fn svd(mut self) -> Result<(Tensor, Tensor, Tensor)> {
                let (m, n) = (self.m, self.n);
                let k = m.min(n);
                let mut u = zeros(m * k)?;
                let mut s = zeros(k)?;
                let mut vt = zeros(k * n)?;
                <$t>::gesvd(
                    m,
                    n,
                    self.data.as_mut_slice(),
                    u.as_mut_slice(),
                    s.as_mut_slice(),
                    vt.as_mut_slice(),
                )?;
                Ok((finish(u, [m, k])?, finish(s, [k])?, finish(vt, [k, n])?))
            }
        }
    };
}
lapack!(f32);
lapack!(f64);
