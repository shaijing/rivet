//! Comparisons return a U8 mask, including for broadcast and scalar operands.
use super::storage::Kernel;
use super::storage::{CudaStorage, scalar_value};
use crate::{BackendOp, CmpOp, DType, Error, Layout, Result, WithDType, backend::BackendStorage};

impl CudaStorage {
    pub(crate) fn equal_nan(&self, layout: &Layout, rhs: &Self, other: &Layout) -> Result<Self> {
        self.eval_mask(layout, Some((rhs, other)), "cmp_equal_nan", 0., 0.)
    }
    fn eval_mask(
        &self,
        l: &Layout,
        rhs: Option<(&Self, &Layout)>,
        op: &'static str,
        alpha: f64,
        beta: f64,
    ) -> Result<Self> {
        self.launch(
            l,
            DType::U8,
            l.checked_elem_count()?,
            Kernel::Eval {
                rhs,
                op,
                alpha,
                beta,
            },
        )
    }
    pub(crate) fn select(
        &self,
        l: &Layout,
        rhs: &Self,
        right: &Layout,
        mask: &Self,
        condition: &Layout,
    ) -> Result<Self> {
        if mask.dtype() != DType::U8
            || rhs.dtype() != self.dtype()
            || l.dims() != right.dims()
            || l.dims() != condition.dims()
        {
            return Err(Error::UnsupportedBackendOperation { op: "where_cond" });
        }
        self.launch(
            l,
            self.dtype(),
            l.checked_elem_count()?,
            Kernel::Select {
                rhs,
                right,
                mask,
                condition,
            },
        )
    }

    pub(crate) fn cmp(
        &self,
        lhs_layout: &Layout,
        rhs: &Self,
        rhs_layout: &Layout,
        op: CmpOp,
    ) -> Result<Self> {
        let kernel = BackendOp::from(op).name();
        self.eval_mask(lhs_layout, Some((rhs, rhs_layout)), kernel, 0., 0.)
    }

    pub(crate) fn cmp_scalar<T: WithDType>(
        &self,
        layout: &Layout,
        value: T,
        op: CmpOp,
    ) -> Result<Self> {
        let kernel = match op {
            CmpOp::Eq => "eq_scalar",
            CmpOp::Ne => "ne_scalar",
            CmpOp::Lt => "lt_scalar",
            CmpOp::Le => "le_scalar",
            CmpOp::Gt => "gt_scalar",
            CmpOp::Ge => "ge_scalar",
        };
        self.eval_mask(layout, None, kernel, scalar_value(value)?, 0.)
    }
}
