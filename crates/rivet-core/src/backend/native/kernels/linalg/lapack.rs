//! LAPACKE overwrites its operands. Pack logical values once, then publish
//! the overwritten aligned allocations as tensor results whenever possible.
use super::{LinearFloat, adapter::finish};
use crate::backend::native::{AlignedBuffer, AlignedBufferBuilder, storage::copy_logical};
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

cpu_kernels! { KERNELS;
    F32_F64 => [
        Solve: Output(|[a, b], OpParams::None| real!(a, solve, b)),
        Inv: Output(|[a], OpParams::None| real!(a, inv)),
        Det: Output(|[a], OpParams::None| real!(a, det)),
        Cholesky: Output(|[a], OpParams::None| real!(a, cholesky)),
        Qr: Output(|[a], OpParams::None| real!(a, qr)),
        Svd: Output(|[a], OpParams::None| real!(a, svd)),
        Eigh: Output(|[a], OpParams::None| real!(a, eigh)),
    ],
}

fn check(routine: &'static str, info: LapackInt) -> Result<()> {
    if info == 0 {
        Ok(())
    } else {
        Err(Error::Lapack { routine, info })
    }
}

fn pivot(routine: &'static str, info: LapackInt) -> Result<()> {
    if info > 0 {
        Err(Error::SingularPivot {
            index: info as usize - 1,
        })
    } else {
        check(routine, info)
    }
}

fn zeros<T: Copy + Default>(len: usize) -> Result<AlignedBuffer<T>> {
    let mut buf = AlignedBufferBuilder::new(len)?;
    buf.extend_repeated(T::default(), len)?;
    buf.finish()
}

struct Matrix<T> {
    data: AlignedBuffer<T>,
    m: usize,
    n: usize,
}

impl<T: LinearFloat> Matrix<T> {
    fn pack(a: &Tensor) -> Result<Self> {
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
    ($t:ty,$gesv:ident,$getrf:ident,$getri:ident,$potrf:ident,$geqrf:ident,$orgqr:ident,$gesvd:ident,$syev:ident) => {
        impl Matrix<$t> {
            fn solve(mut self, b: &Tensor) -> Result<Tensor> {
                let n = self.square()?;
                let cols = match b.dims() {
                    [rows] if *rows == self.n => 1,
                    [rows, cols] if *rows == self.n => *cols,
                    _ => {
                        return Err(Error::InvalidArgument {
                            op: "solve",
                            reason: "incompatible right-hand side",
                        });
                    }
                };
                let nrhs =
                    LapackInt::try_from(cols).map_err(|_| Error::ShapeElementCountOverflow)?;
                let mut rhs = copy_logical(b.storage()?.as_slice::<$t>()?, b.layout()?)?;
                if n > 0 && nrhs > 0 {
                    let mut ipiv = zeros::<LapackInt>(self.n)?;
                    // SAFETY: A is n by n, B is n by nrhs and pivots has n entries.
                    // All three buffers are distinct, owned and contiguous.
                    let info = unsafe {
                        $gesv(
                            LAPACK_ROW_MAJOR,
                            n,
                            nrhs,
                            self.data.as_mut_slice().as_mut_ptr(),
                            n,
                            ipiv.as_mut_slice().as_mut_ptr(),
                            rhs.as_mut_slice().as_mut_ptr(),
                            nrhs,
                        )
                    };
                    pivot(stringify!($gesv), info)?;
                }
                finish(rhs, b.shape().clone())
            }

            fn lu(&mut self) -> Result<AlignedBuffer<LapackInt>> {
                let n = self.square()?;
                let mut ipiv = zeros::<LapackInt>(self.n)?;
                if n > 0 {
                    // SAFETY: the packed square matrix has stride n and ipiv has n entries.
                    let info = unsafe {
                        $getrf(
                            LAPACK_ROW_MAJOR,
                            n,
                            n,
                            self.data.as_mut_slice().as_mut_ptr(),
                            n,
                            ipiv.as_mut_slice().as_mut_ptr(),
                        )
                    };
                    pivot(stringify!($getrf), info)?;
                }
                Ok(ipiv)
            }

            fn inv(mut self) -> Result<Tensor> {
                let ipiv = self.lu()?;
                let n = self.square()?;
                if n > 0 {
                    // SAFETY: getrf produced matching n by n LU factors and n pivots.
                    let info = unsafe {
                        $getri(
                            LAPACK_ROW_MAJOR,
                            n,
                            self.data.as_mut_slice().as_mut_ptr(),
                            n,
                            ipiv.as_ptr(),
                        )
                    };
                    pivot(stringify!($getri), info)?;
                }
                finish(self.data, [self.n, self.n])
            }

            fn det(mut self) -> Result<Tensor> {
                let pivots = match self.lu() {
                    Err(Error::SingularPivot { .. }) => {
                        return finish(AlignedBuffer::from_slice(&[0 as $t])?, ());
                    }
                    other => other?,
                };
                let mut value = 1.0;
                for (i, &p) in pivots.iter().enumerate() {
                    if p as usize != i + 1 {
                        value = -value;
                    }
                    value *= self.data[i * self.n + i];
                }
                finish(AlignedBuffer::from_slice(&[value])?, ())
            }

            fn cholesky(mut self) -> Result<Tensor> {
                let n = self.square()?;
                if n > 0 {
                    // SAFETY: data owns the entire n by n matrix with row stride n.
                    let info = unsafe {
                        $potrf(
                            LAPACK_ROW_MAJOR,
                            b'L' as _,
                            n,
                            self.data.as_mut_slice().as_mut_ptr(),
                            n,
                        )
                    };
                    if info > 0 {
                        return Err(Error::NotPositiveDefinite {
                            minor: info as usize,
                        });
                    }
                    check(stringify!($potrf), info)?;
                    for (i, row) in self
                        .data
                        .as_mut_slice()
                        .chunks_exact_mut(self.n)
                        .enumerate()
                    {
                        row[i + 1..].fill(0.);
                    }
                }
                finish(self.data, [self.n, self.n])
            }

            fn eigh(mut self) -> Result<(Tensor, Tensor)> {
                let n = self.square()?;
                let mut w = zeros(self.n)?;
                if n > 0 {
                    // SAFETY: the matrix has n rows of n values, w has n entries.
                    check(stringify!($syev), unsafe {
                        $syev(
                            LAPACK_ROW_MAJOR,
                            b'V' as _,
                            b'L' as _,
                            n,
                            self.data.as_mut_slice().as_mut_ptr(),
                            n,
                            w.as_mut_slice().as_mut_ptr(),
                        )
                    })?;
                }
                Ok((finish(w, [self.n])?, finish(self.data, [self.n, self.n])?))
            }

            fn qr(mut self) -> Result<(Tensor, Tensor)> {
                let (m, n) = (self.m, self.n);
                let k = m.min(n);
                let mut r = zeros(k * n)?;
                if k > 0 {
                    let mut tau = zeros(k)?;
                    let a = self.data.as_mut_slice();
                    // SAFETY: inference checked LP64 dimensions. A has m rows of
                    // n elements, tau holds k reflectors and R has k rows.
                    check(stringify!($geqrf), unsafe {
                        $geqrf(
                            LAPACK_ROW_MAJOR,
                            m as _,
                            n as _,
                            a.as_mut_ptr(),
                            n as _,
                            tau.as_mut_slice().as_mut_ptr(),
                        )
                    })?;
                    for i in 0..k {
                        let upper = i * n + i..(i + 1) * n;
                        r.as_mut_slice()[upper.clone()].copy_from_slice(&a[upper]);
                    }
                    // SAFETY: orgqr uses the first k columns and the original
                    // row stride n. The reflector array is unchanged.
                    check(stringify!($orgqr), unsafe {
                        $orgqr(
                            LAPACK_ROW_MAJOR,
                            m as _,
                            k as _,
                            k as _,
                            a.as_mut_ptr(),
                            n as _,
                            tau.as_ptr(),
                        )
                    })?;
                }
                let q = if k == n || k == 0 {
                    self.data
                } else {
                    let mut q = AlignedBufferBuilder::new(m * k)?;
                    for row in self.data.chunks_exact(n) {
                        q.extend_from_slice(&row[..k])?;
                    }
                    q.finish()?
                };
                Ok((finish(q, [m, k])?, finish(r, [k, n])?))
            }

            fn svd(mut self) -> Result<(Tensor, Tensor, Tensor)> {
                let (m, n) = (self.m, self.n);
                let k = m.min(n);
                let mut u = zeros(m * k)?;
                let mut s = zeros(k)?;
                let mut vt = zeros(k * n)?;
                if k > 0 {
                    let mut superb = zeros(k)?;
                    // SAFETY: reduced SVD writes m by k U, k singular values,
                    // k by n Vt and at most k-1 superdiagonal values. Each
                    // allocation is distinct and uses its row width as stride.
                    check(stringify!($gesvd), unsafe {
                        $gesvd(
                            LAPACK_ROW_MAJOR,
                            b'S' as _,
                            b'S' as _,
                            m as _,
                            n as _,
                            self.data.as_mut_slice().as_mut_ptr(),
                            n as _,
                            s.as_mut_slice().as_mut_ptr(),
                            u.as_mut_slice().as_mut_ptr(),
                            k as _,
                            vt.as_mut_slice().as_mut_ptr(),
                            n as _,
                            superb.as_mut_slice().as_mut_ptr(),
                        )
                    })?;
                }
                Ok((finish(u, [m, k])?, finish(s, [k])?, finish(vt, [k, n])?))
            }
        }
    };
}
lapack!(
    f32,
    LAPACKE_sgesv,
    LAPACKE_sgetrf,
    LAPACKE_sgetri,
    LAPACKE_spotrf,
    LAPACKE_sgeqrf,
    LAPACKE_sorgqr,
    LAPACKE_sgesvd,
    LAPACKE_ssyev
);
lapack!(
    f64,
    LAPACKE_dgesv,
    LAPACKE_dgetrf,
    LAPACKE_dgetri,
    LAPACKE_dpotrf,
    LAPACKE_dgeqrf,
    LAPACKE_dorgqr,
    LAPACKE_dgesvd,
    LAPACKE_dsyev
);
