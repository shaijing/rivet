//! Weak scalar arguments are a tracing property. Promotion becomes an
//! explicit Cast in the program and needs no runtime metadata.

use std::cell::{Cell, RefCell};

use crate::{DType, Result, Tensor, TensorId};

thread_local! {
    static DEPTH: Cell<usize> = const { Cell::new(0) };
    static WEAK: RefCell<Vec<TensorId>> = const { RefCell::new(Vec::new()) };
}

struct Scope(usize);
impl Drop for Scope {
    fn drop(&mut self) {
        WEAK.with_borrow_mut(|ids| ids.truncate(self.0));
        DEPTH.set(DEPTH.get() - 1);
    }
}

impl Tensor {
    #[doc(hidden)]
    pub fn with_weak_scalars<'a, T>(
        values: impl Iterator<Item = &'a Self>,
        f: impl FnOnce() -> T,
    ) -> T {
        DEPTH.set(DEPTH.get() + 1);
        let _scope = Scope(WEAK.with_borrow(Vec::len));
        for x in values {
            if x.rank() == 0 {
                WEAK.with_borrow_mut(|ids| ids.push(x.id()));
            }
        }
        f()
    }
    #[doc(hidden)]
    pub fn is_weak_scalar(&self) -> bool {
        self.rank() == 0 && WEAK.with_borrow(|ids| ids.contains(&self.id()))
    }

    /// Restore a cached inner JIT's weak result in its enclosing trace.
    #[doc(hidden)]
    pub fn restore_weak_scalar(&self) {
        if DEPTH.get() != 0 && self.rank() == 0 && !self.is_weak_scalar() {
            WEAK.with_borrow_mut(|ids| ids.push(self.id()));
        }
    }

    /// Widen a weak integer before combining it with a floating literal.
    #[doc(hidden)]
    pub fn promote_weak_float(&self) -> Result<Self> {
        if self.dtype().is_float() || !self.is_weak_scalar() {
            return Ok(self.clone());
        }
        let y = self.to_dtype(DType::F64)?;
        WEAK.with_borrow_mut(|ids| ids.push(y.id()));
        Ok(y)
    }

    /// A unary numeric expression of a weak scalar remains weak. Preserve
    /// the marker through literal arithmetic but never through a user cast.
    pub(crate) fn inherit_weak(&self, input: &Self) {
        if self.rank() == 0 && self.dtype() == input.dtype() && input.is_weak_scalar() {
            WEAK.with_borrow_mut(|ids| ids.push(self.id()));
        }
    }

    pub(super) fn weak_binary(
        &self,
        rhs: &Self,
        op: impl FnOnce(&Self, &Self) -> Result<Self>,
    ) -> Result<Self> {
        let weak_a = self.is_weak_scalar();
        let weak_b = rhs.is_weak_scalar();
        if !weak_a && !weak_b {
            return op(self, rhs);
        }
        let (weak, strong) = if weak_a {
            (self.dtype(), rhs.dtype())
        } else {
            (rhs.dtype(), self.dtype())
        };
        // Weak integers follow an explicit dtype. A weak float must not
        // silently truncate when the other operand is integral.
        let dtype = if weak_a && weak_b {
            if weak.is_float() || strong.is_float() {
                DType::F64
            } else if weak == DType::I64 || strong == DType::I64 {
                DType::I64
            } else {
                DType::U8
            }
        } else if weak.is_float() && !strong.is_float() {
            weak
        } else {
            strong
        };
        let cast = |x: &Self| {
            if x.dtype() == dtype {
                Ok(x.clone())
            } else {
                x.to_dtype(dtype)
            }
        };
        let y = op(&cast(self)?, &cast(rhs)?)?;
        if weak_a && weak_b && y.rank() == 0 {
            WEAK.with_borrow_mut(|ids| ids.push(y.id()));
        }
        Ok(y)
    }
}
