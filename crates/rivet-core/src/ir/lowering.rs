//! Static lowering registrations. The same selection is used by export,
//! eager compilation, registry inspection and PJRT registration.

use crate::ir::hlo::LoweringCall;
use crate::{DType, LoweringContext, LoweringTarget, Primitive, PrimitiveId, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoweringStrategy {
    StableHlo,
    Decomposition,
    VendorFfi,
}

impl LoweringStrategy {
    pub const fn name(self) -> &'static str {
        match self {
            Self::StableHlo => "stablehlo",
            Self::Decomposition => "decomposition",
            Self::VendorFfi => "vendor_ffi",
        }
    }
}

/// Typed contract for a direct IR primitive. The registry also stores the
/// monomorphized entry point so a frozen plan can lower by operation ID.
pub trait LoweringRule: PrimitiveId {
    const RULE: LoweringPolicy;
    const VENDOR_FFI: Option<crate::VendorFfiRegistration> = None;

    fn lower(call: LoweringCall<'_, '_>) -> Result<()> {
        match Self::VENDOR_FFI {
            Some(ffi) => call.vendor_ffi(ffi),
            None => call.single(),
        }
    }
}

/// A static lowering policy. Individual registrations specify supported
/// dtypes and the callback symbols available for each target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoweringPolicy {
    StableHlo,
    Decomposition,
    VendorFfi,
}

impl LoweringPolicy {
    pub const fn name(self) -> &'static str {
        match self {
            Self::StableHlo => "stablehlo",
            Self::Decomposition => "decomposition",
            Self::VendorFfi => "vendor_ffi",
        }
    }

    /// Check the policy for a target. Use [Primitive::lowering_strategy]
    /// to also check the operation's FFI symbols and dtype declarations.
    pub fn strategy(
        self,
        ctx: LoweringContext,
        _dtype: DType,
        _eager: bool,
    ) -> Option<LoweringStrategy> {
        use crate::LoweringTarget::*;
        use LoweringStrategy as S;
        match self {
            Self::VendorFfi => (ctx.target != Portable).then_some(S::VendorFfi),
            Self::StableHlo => Some(S::StableHlo),
            Self::Decomposition => Some(S::Decomposition),
        }
    }
}

/// Fully resolved IR route. FFI symbols are selected before IR emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoweringPlan {
    StableHlo,
    Decomposition,
    VendorFfi(&'static str),
}
impl LoweringPlan {
    pub const fn strategy(self) -> LoweringStrategy {
        match self {
            Self::StableHlo => LoweringStrategy::StableHlo,
            Self::Decomposition => LoweringStrategy::Decomposition,
            Self::VendorFfi(_) => LoweringStrategy::VendorFfi,
        }
    }
    pub const fn ffi_target(self) -> Option<&'static str> {
        match self {
            Self::VendorFfi(name) => Some(name),
            _ => None,
        }
    }
}

/// Dtype groups for single-primitive compilation on both PJRT platforms.
#[allow(non_upper_case_globals)]
pub(crate) mod dtypes {
    use crate::DType::{self, *};
    pub const all: &[DType] = &[U8, U32, I16, I32, I64, BF16, F16, F32, F64];
    pub const float: &[DType] = &[BF16, F16, F32, F64];
    pub const rng_state: &[DType] = &[I64];
    pub const integer: &[DType] = &[U8, U32, I16, I32, I64];
    pub const signed: &[DType] = &[I16, I32, I64, BF16, F16, F32, F64];
    pub const mask: &[DType] = &[U8];
    pub const linalg: &[DType] = &[F32, F64];
}

#[derive(Debug, Clone, Copy)]
pub struct LoweringRegistration {
    pub rule: LoweringPolicy,
    pub shared_dtypes: &'static [DType],
    pub vendor_ffi: Option<crate::VendorFfiRegistration>,
    pub(crate) lower: fn(LoweringCall<'_, '_>) -> Result<()>,
    pub(crate) cpu_dtypes: &'static [DType],
}
impl LoweringRegistration {
    pub(crate) const fn of<Op: LoweringRule>(
        cpu_dtypes: Option<&'static [DType]>,
        shared_dtypes: &'static [DType],
    ) -> Self {
        assert!(
            matches!(Op::RULE, LoweringPolicy::VendorFfi) == Op::VENDOR_FFI.is_some(),
            "vendor lowering must declare its targets"
        );
        let cpu_dtypes = match cpu_dtypes {
            Some(types) => types,
            None => shared_dtypes,
        };
        if let Some(ffi) = Op::VENDOR_FFI {
            assert!(
                !cpu_dtypes.is_empty(),
                "CPU FFI requires a dtype declaration"
            );
            assert!(
                ffi.cuda_target.is_some() != shared_dtypes.is_empty(),
                "CUDA symbols and shared FFI dtype declarations must agree"
            );
        }
        Self {
            vendor_ffi: Op::VENDOR_FFI,
            rule: Op::RULE,
            lower: Op::lower,
            shared_dtypes,
            cpu_dtypes,
        }
    }

    pub(crate) fn plan(
        &self,
        ctx: LoweringContext,
        dtype: DType,
        eager: bool,
    ) -> Option<LoweringPlan> {
        Some(match self.rule.strategy(ctx, dtype, eager)? {
            LoweringStrategy::StableHlo => LoweringPlan::StableHlo,
            LoweringStrategy::Decomposition => LoweringPlan::Decomposition,
            LoweringStrategy::VendorFfi => {
                let types = match ctx.target {
                    LoweringTarget::Cpu => self.cpu_dtypes,
                    LoweringTarget::Cuda => self.shared_dtypes,
                    LoweringTarget::Portable => return None,
                };
                if !types.contains(&dtype) {
                    return None;
                }
                LoweringPlan::VendorFfi(self.vendor_ffi?.target(ctx.target)?)
            }
        })
    }

    pub(crate) fn compiles(self, device: crate::Device, kind: crate::OpKind) -> bool {
        match device {
            crate::Device::Host => false,
            crate::Device::Cuda(_) => cfg!(feature = "cuda-13") && !self.shared_dtypes.is_empty(),
            crate::Device::Cpu => {
                !self.shared_dtypes.is_empty()
                    || !self.cpu_dtypes.is_empty()
                        && !matches!(kind, crate::OpKind::View | crate::OpKind::Transfer)
            }
        }
    }
}

impl Primitive {
    /// Resolve the IR strategy and exact callback, if any, in one step.
    pub fn lowering_plan(
        &self,
        ctx: LoweringContext,
        dtype: DType,
        eager: bool,
    ) -> Option<LoweringPlan> {
        self.lowering?.plan(ctx, dtype, eager)
    }

    /// Returns None for non-direct primitives and unavailable target policies.
    pub fn lowering_strategy(
        &self,
        ctx: LoweringContext,
        dtype: DType,
        eager: bool,
    ) -> Option<LoweringStrategy> {
        self.lowering_plan(ctx, dtype, eager)
            .map(LoweringPlan::strategy)
    }
}
