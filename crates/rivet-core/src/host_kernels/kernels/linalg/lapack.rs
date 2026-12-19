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

fn dimensions<T>(m: usize, n: usize, a: &[T]) -> Result<()> {
    crate::host_kernels::init_openblas();
    if m > LapackInt::MAX as usize
        || n > LapackInt::MAX as usize
        || m.checked_mul(n) != Some(a.len())
    {
        return Err(Error::ShapeElementCountOverflow);
    }
    Ok(())
}

/// Dense row-major routines shared by the host kernels and PJRT CPU handlers.
pub(crate) trait Factor: Sized {
    fn potrf(n: usize, a: &mut [Self]) -> Result<()>;
    fn syev(n: usize, a: &mut [Self], w: &mut [Self]) -> Result<()>;
    fn getrf(
        m: usize,
        n: usize,
        a: &mut [Self],
        p: &mut [Self],
        l: &mut [Self],
        u: &mut [Self],
    ) -> Result<()>;
    fn geqrf(m: usize, n: usize, a: &mut [Self], r: &mut [Self]) -> Result<()>;
    fn gesvd(
        m: usize,
        n: usize,
        a: &mut [Self],
        u: &mut [Self],
        s: &mut [Self],
        vt: &mut [Self],
    ) -> Result<()>;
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

        impl Factor for $t {
            fn potrf(n: usize, a: &mut [Self]) -> Result<()> {
                dimensions(n, n, a)?;
                if n == 0 {
                    return Ok(());
                }
                // SAFETY: a is an owned writable n by n row-major matrix.
                let info =
                    unsafe { $potrf(LAPACK_ROW_MAJOR, b'L' as _, n as _, a.as_mut_ptr(), n as _) };
                if info > 0 {
                    return Err(Error::NotPositiveDefinite {
                        minor: info as usize,
                    });
                }
                check(stringify!($potrf), info)?;
                for (i, row) in a.chunks_exact_mut(n).enumerate() {
                    row[i + 1..].fill(0.);
                }
                Ok(())
            }
            fn syev(n: usize, a: &mut [Self], w: &mut [Self]) -> Result<()> {
                dimensions(n, n, a)?;
                assert_eq!(w.len(), n);
                if n == 0 {
                    return Ok(());
                }
                // SAFETY: the square matrix and eigenvalue vector have checked lengths.
                check(stringify!($syev), unsafe {
                    $syev(
                        LAPACK_ROW_MAJOR,
                        b'V' as _,
                        b'L' as _,
                        n as _,
                        a.as_mut_ptr(),
                        n as _,
                        w.as_mut_ptr(),
                    )
                })
            }
            fn getrf(
                m: usize,
                n: usize,
                a: &mut [Self],
                p: &mut [Self],
                l: &mut [Self],
                u: &mut [Self],
            ) -> Result<()> {
                dimensions(m, n, a)?;
                let k = m.min(n);
                dimensions(m, m, p)?;
                assert_eq!((l.len(), u.len()), (m * k, k * n));
                let mut piv = zeros::<LapackInt>(k)?;
                if k > 0 {
                    // SAFETY: a contains m rows of width n and piv has k entries.
                    let info = unsafe {
                        $getrf(
                            LAPACK_ROW_MAJOR,
                            m as _,
                            n as _,
                            a.as_mut_ptr(),
                            n as _,
                            piv.as_mut_slice().as_mut_ptr(),
                        )
                    };
                    // A zero pivot still gives a valid factorization of a singular matrix.
                    if info < 0 {
                        check(stringify!($getrf), info)?;
                    }
                }
                let mut perm: Vec<_> = (0..m).collect();
                for (i, &j) in piv.iter().enumerate() {
                    perm.swap(i, j as usize - 1);
                }
                p.fill(0.);
                for (i, &j) in perm.iter().enumerate() {
                    p[j * m + i] = 1.;
                    for col in 0..k {
                        l[i * k + col] = if i > col {
                            a[i * n + col]
                        } else if i == col {
                            1.
                        } else {
                            0.
                        };
                    }
                }
                for i in 0..k {
                    u[i * n..i * n + i].fill(0.);
                    u[i * n + i..(i + 1) * n].copy_from_slice(&a[i * n + i..(i + 1) * n]);
                }
                Ok(())
            }
            fn geqrf(m: usize, n: usize, a: &mut [Self], r: &mut [Self]) -> Result<()> {
                dimensions(m, n, a)?;
                let k = m.min(n);
                assert_eq!(r.len(), k * n);
                if k == 0 {
                    return Ok(());
                }
                let mut tau = zeros(k)?;
                // SAFETY: a contains m rows of width n and tau holds k reflectors.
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
                    r[i * n..i * n + i].fill(0.);
                    r[i * n + i..(i + 1) * n].copy_from_slice(&a[i * n + i..(i + 1) * n]);
                }
                // SAFETY: orgqr reads the first k columns with the original stride n.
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
                if k < n {
                    for i in 1..m {
                        a.copy_within(i * n..i * n + k, i * k);
                    }
                }
                Ok(())
            }
            fn gesvd(
                m: usize,
                n: usize,
                a: &mut [Self],
                u: &mut [Self],
                s: &mut [Self],
                vt: &mut [Self],
            ) -> Result<()> {
                dimensions(m, n, a)?;
                let k = m.min(n);
                assert_eq!((u.len(), s.len(), vt.len()), (m * k, k, k * n));
                if k == 0 {
                    return Ok(());
                }
                let mut superb = zeros(k)?;
                // SAFETY: checked reduced outputs and k entries of scratch storage.
                check(stringify!($gesvd), unsafe {
                    $gesvd(
                        LAPACK_ROW_MAJOR,
                        b'S' as _,
                        b'S' as _,
                        m as _,
                        n as _,
                        a.as_mut_ptr(),
                        n as _,
                        s.as_mut_ptr(),
                        u.as_mut_ptr(),
                        k as _,
                        vt.as_mut_ptr(),
                        n as _,
                        superb.as_mut_slice().as_mut_ptr(),
                    )
                })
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
