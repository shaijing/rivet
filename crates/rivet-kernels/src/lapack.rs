//! Checked row-major LAPACK on caller-owned slices.

use rivet_blas_sys::lapacke::*;

#[derive(Debug)]
pub enum Error {
    Host(rivet_host::Error),
    Lapack { routine: &'static str, info: i32 },
    NotPositiveDefinite { minor: usize },
    SingularPivot { index: usize },
    ShapeElementCountOverflow,
}
type Result<T> = std::result::Result<T, Error>;
fn zeros<T: Copy + Default>(n: usize) -> Result<crate::Workspace<T>> {
    crate::Workspace::filled(n, T::default()).map_err(Error::Host)
}
/// Initialize the shared OpenBLAS runtime before any Rivet BLAS/LAPACK call.
/// Keep parallelism in the caller (Rayon, PJRT or data workers).
#[inline]
pub fn init_openblas() {
    use rivet_blas_sys::cblas::openblas::*;
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        // SAFETY: all Rivet entry points share this initialization barrier.
        // The thread limit is positive and never changed by Rivet afterwards.
        unsafe {
            if openblas_get_parallel() != OPENBLAS_SEQUENTIAL {
                openblas_set_num_threads(1);
            }
        }
    });
}

/// Linked OpenBLAS threading model and configured thread count.
pub fn openblas_info() -> (&'static str, usize) {
    use rivet_blas_sys::cblas::openblas::*;
    init_openblas();
    // SAFETY: configuration is complete and these queries take no pointers.
    let (model, count) = unsafe { (openblas_get_parallel(), openblas_get_num_threads()) };
    let name = match model {
        OPENBLAS_SEQUENTIAL => "serial",
        OPENBLAS_THREAD => "pthread",
        OPENBLAS_OPENMP => "openmp",
        _ => "unknown",
    };
    (name, count as usize)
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

fn dimensions<T>(m: usize, n: usize, a: &[T]) -> Result<()> {
    init_openblas();
    if m > LapackInt::MAX as usize
        || n > LapackInt::MAX as usize
        || m.checked_mul(n) != Some(a.len())
    {
        return Err(Error::ShapeElementCountOverflow);
    }
    Ok(())
}

/// Factorizations that need a writable matrix separate from their results.
/// For tall QR and symmetric eigendecomposition, use the output as the
/// writable matrix directly with `Factor::geqrf` or `Factor::syev`.
pub enum Factors<'a, T> {
    Qr {
        q: &'a mut [T],
        r: &'a mut [T],
    },
    Lu {
        p: &'a mut [T],
        l: &'a mut [T],
        u: &'a mut [T],
    },
    Svd {
        u: &'a mut [T],
        s: &'a mut [T],
        vt: &'a mut [T],
    },
}

impl<T: Factor + rivet_host::BufferElement> Factors<'_, T> {
    pub fn compute(
        self,
        input: rivet_host::BufferRef<'_, T>,
        workspace: &mut crate::Workspace<T>,
    ) -> Result<()> {
        let &[m, n] = input.shape() else {
            return Err(Error::ShapeElementCountOverflow);
        };
        dimensions(m, n, input.as_slice())?;
        let work = workspace
            .copy_from_slice(input.as_slice())
            .map_err(Error::Host)?;
        match self {
            Self::Qr { q, r } => {
                dimensions(m, m.min(n), q)?;
                T::geqrf(m, n, work, r)?;
                q.copy_from_slice(&work[..q.len()]);
                Ok(())
            }
            Self::Lu { p, l, u } => T::getrf(m, n, work, p, l, u),
            Self::Svd { u, s, vt } => T::gesvd(m, n, work, u, s, vt),
        }
    }
}

/// Dense row-major routines shared by the host kernels and PJRT CPU handlers.
pub trait Factor: Sized {
    fn solve(n: usize, cols: usize, a: &mut [Self], rhs: &mut [Self]) -> Result<()>;
    fn inverse(n: usize, a: &mut [Self]) -> Result<()>;
    fn determinant(n: usize, a: &mut [Self]) -> Result<Self>;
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
        impl Factor for $t {
            fn solve(n: usize, cols: usize, a: &mut [Self], rhs: &mut [Self]) -> Result<()> {
                dimensions(n, n, a)?;
                dimensions(n, cols, rhs)?;
                if n == 0 || cols == 0 {
                    return Ok(());
                }
                let mut piv = zeros::<LapackInt>(n)?;
                // SAFETY: checked LP64 dimensions, disjoint dense buffers and n pivots.
                pivot(stringify!($gesv), unsafe {
                    $gesv(
                        LAPACK_ROW_MAJOR,
                        n as _,
                        cols as _,
                        a.as_mut_ptr(),
                        n as _,
                        piv.as_mut_ptr(),
                        rhs.as_mut_ptr(),
                        cols as _,
                    )
                })
            }
            fn inverse(n: usize, a: &mut [Self]) -> Result<()> {
                dimensions(n, n, a)?;
                if n == 0 {
                    return Ok(());
                }
                let mut piv = zeros::<LapackInt>(n)?;
                // SAFETY: the checked square matrix and n pivots remain live for both calls.
                unsafe {
                    pivot(
                        stringify!($getrf),
                        $getrf(
                            LAPACK_ROW_MAJOR,
                            n as _,
                            n as _,
                            a.as_mut_ptr(),
                            n as _,
                            piv.as_mut_ptr(),
                        ),
                    )?;
                    pivot(
                        stringify!($getri),
                        $getri(
                            LAPACK_ROW_MAJOR,
                            n as _,
                            a.as_mut_ptr(),
                            n as _,
                            piv.as_ptr(),
                        ),
                    )
                }
            }
            fn determinant(n: usize, a: &mut [Self]) -> Result<Self> {
                dimensions(n, n, a)?;
                if n == 0 {
                    return Ok(1.);
                }
                let mut piv = zeros::<LapackInt>(n)?;
                // SAFETY: checked square matrix and n pivots.
                let info = unsafe {
                    $getrf(
                        LAPACK_ROW_MAJOR,
                        n as _,
                        n as _,
                        a.as_mut_ptr(),
                        n as _,
                        piv.as_mut_ptr(),
                    )
                };
                if info > 0 {
                    return Ok(0.);
                }
                check(stringify!($getrf), info)?;
                let mut value = 1.;
                for (i, &p) in piv.iter().enumerate() {
                    if p as usize != i + 1 {
                        value = -value
                    }
                    value *= a[i * n + i]
                }
                Ok(value)
            }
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
                dimensions(n, 1, w)?;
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
                dimensions(m, k, l)?;
                dimensions(k, n, u)?;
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
                dimensions(k, n, r)?;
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
                dimensions(m, k, u)?;
                dimensions(k, 1, s)?;
                dimensions(k, n, vt)?;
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
