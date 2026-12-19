//! Static lowering registrations. The same selection is used by export,
//! eager compilation, registry inspection and the host FFI receiver.
use super::hlo::LoweringCall;
use crate::{DType, LoweringContext, LoweringTarget, Primitive, PrimitiveId, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoweringStrategy {
    StableHlo,
    Decomposition,
    VendorFfi,
    HostFfi,
}

impl LoweringStrategy {
    pub const fn name(self) -> &'static str {
        match self {
            Self::StableHlo => "stablehlo",
            Self::Decomposition => "decomposition",
            Self::VendorFfi => "vendor_ffi",
            Self::HostFfi => "host_ffi",
        }
    }
}

/// Typed contract for a direct IR primitive. The registry also stores the
/// monomorphized entry point so a frozen plan can lower by operation ID.
pub trait LoweringRule: PrimitiveId {
    const RULE: LoweringPolicy;

    fn lower(call: LoweringCall<'_, '_>) -> Result<()> {
        call.emit(Self::RULE, LoweringCall::single)
    }
}

/// A static policy for choosing a strategy given the first input's dtype.
/// Dtype and shape validation for individual operations still applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoweringPolicy {
    StableHlo,
    Decomposition,
    HostFfi,
    VendorFfi,
    VendorOrStableHlo,
    /// Integer semantics require a host callback. Floats use standard HLO.
    IntegerHost,
    /// Integer semantics require a host callback. Floats decompose.
    IntegerHostDecomposition,
    /// Also use the host implementation for strict CPU eager arithmetic.
    Precise,
}

impl LoweringPolicy {
    pub const fn name(self) -> &'static str {
        match self {
            Self::StableHlo => "stablehlo",
            Self::Decomposition => "decomposition",
            Self::HostFfi => "host_ffi",
            Self::VendorFfi => "vendor_ffi",
            Self::VendorOrStableHlo => "vendor_or_stablehlo",
            Self::IntegerHost => "integer_host",
            Self::IntegerHostDecomposition => "integer_host_decomposition",
            Self::Precise => "precise",
        }
    }

    pub fn strategy(
        self,
        ctx: LoweringContext,
        dtype: DType,
        eager: bool,
    ) -> Option<LoweringStrategy> {
        use LoweringStrategy as S;
        use LoweringTarget::*;
        let cpu = ctx.target == Cpu;
        match self {
            Self::HostFfi => cpu.then_some(S::HostFfi),
            Self::VendorFfi | Self::VendorOrStableHlo
                if !matches!(dtype, DType::F32 | DType::F64) =>
            {
                None
            }
            Self::VendorOrStableHlo if ctx.target == Portable => Some(S::StableHlo),
            Self::VendorFfi | Self::VendorOrStableHlo => {
                (ctx.target != Portable).then_some(S::VendorFfi)
            }
            Self::IntegerHost | Self::IntegerHostDecomposition | Self::Precise
                if dtype.is_int() =>
            {
                cpu.then_some(S::HostFfi)
            }
            Self::Precise if cpu && eager => Some(S::HostFfi),
            Self::StableHlo | Self::IntegerHost => Some(S::StableHlo),
            Self::Decomposition | Self::IntegerHostDecomposition | Self::Precise => {
                Some(S::Decomposition)
            }
        }
    }

    pub(crate) const fn extends_cpu(self) -> bool {
        matches!(
            self,
            Self::HostFfi | Self::IntegerHost | Self::IntegerHostDecomposition | Self::Precise
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LoweringRegistration {
    pub rule: LoweringPolicy,
    pub(crate) lower: fn(LoweringCall<'_, '_>) -> Result<()>,
    pub(crate) cpu_extension: bool,
}
impl LoweringRegistration {
    pub(crate) const fn of<Op: LoweringRule>(cpu_extension: bool) -> Self {
        Self {
            rule: Op::RULE,
            lower: Op::lower,
            cpu_extension: cpu_extension || Op::RULE.extends_cpu(),
        }
    }
}

impl Primitive {
    /// Returns None for non-direct primitives and unavailable target policies.
    pub fn lowering_strategy(
        &self,
        ctx: LoweringContext,
        dtype: DType,
        eager: bool,
    ) -> Option<LoweringStrategy> {
        self.lowering?.rule.strategy(ctx, dtype, eager)
    }

    pub(crate) fn uses_host_ffi(&self, dtype: DType, eager: bool) -> bool {
        self.lowering_strategy(
            LoweringContext {
                target: LoweringTarget::Cpu,
            },
            dtype,
            eager,
        ) == Some(LoweringStrategy::HostFfi)
    }
}
