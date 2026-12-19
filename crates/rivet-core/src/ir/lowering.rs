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
    /// CPU and CUDA symbols for a vendor implementation.
    const VENDOR_TARGETS: Option<(&'static str, &'static str)> = None;

    fn lower(call: LoweringCall<'_, '_>) -> Result<()> {
        call.single()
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

    const fn needs_host_ffi(self) -> bool {
        matches!(
            self,
            Self::HostFfi | Self::IntegerHost | Self::IntegerHostDecomposition | Self::Precise
        )
    }
}

/// Fully resolved IR route. FFI symbols are selected before IR emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoweringPlan {
    StableHlo,
    Decomposition,
    VendorFfi(&'static str),
    HostFfi(&'static str),
}
impl LoweringPlan {
    pub const fn strategy(self) -> LoweringStrategy {
        match self {
            Self::StableHlo => LoweringStrategy::StableHlo,
            Self::Decomposition => LoweringStrategy::Decomposition,
            Self::HostFfi(_) => LoweringStrategy::HostFfi,
            Self::VendorFfi(_) => LoweringStrategy::VendorFfi,
        }
    }
    pub const fn ffi_target(self) -> Option<&'static str> {
        match self {
            Self::HostFfi(name) | Self::VendorFfi(name) => Some(name),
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
    pub const integer: &[DType] = &[U8, U32, I16, I32, I64];
    pub const signed: &[DType] = &[I16, I32, I64, BF16, F16, F32, F64];
    pub const mask: &[DType] = &[U8];
    pub const linalg: &[DType] = &[F32, F64];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CpuMode {
    Shared,
    Extended,
    // Joins, metadata slices and einsum have specialized eager implementations.
    Host,
}

#[derive(Debug, Clone, Copy)]
pub struct LoweringRegistration {
    pub rule: LoweringPolicy,
    pub shared_dtypes: &'static [DType],
    pub host_ffi: Option<crate::HostFfiRegistration>,
    pub(crate) lower: fn(LoweringCall<'_, '_>) -> Result<()>,
    vendor_targets: Option<(&'static str, &'static str)>,
    cpu: CpuMode,
}
impl LoweringRegistration {
    pub(crate) const fn of<Op: LoweringRule + crate::backend::xla::HostOp>(
        cpu: CpuMode,
        shared_dtypes: &'static [DType],
    ) -> Self {
        assert!(
            matches!(
                Op::RULE,
                LoweringPolicy::VendorFfi | LoweringPolicy::VendorOrStableHlo
            ) == Op::VENDOR_TARGETS.is_some(),
            "vendor lowering must declare its targets"
        );
        assert!(
            Op::RULE.needs_host_ffi() == Op::ADAPTER.is_some(),
            "only host lowerings must declare a kernel"
        );
        Self {
            vendor_targets: Op::VENDOR_TARGETS,
            rule: Op::RULE,
            lower: Op::lower,
            shared_dtypes,
            cpu,
            host_ffi: if Op::RULE.needs_host_ffi() {
                Some(crate::HostFfiRegistration::of::<Op>())
            } else {
                None
            },
        }
    }

    pub(crate) fn extends_cpu(self) -> bool {
        self.cpu != CpuMode::Shared || self.host_ffi.is_some()
    }

    pub(crate) fn host_eager(self) -> bool {
        self.cpu == CpuMode::Host
    }

    pub(crate) fn compiles(self, device: crate::Device, kind: crate::OpKind) -> bool {
        match device {
            crate::Device::Cuda(_) => cfg!(feature = "cuda-13") && !self.shared_dtypes.is_empty(),
            crate::Device::Cpu => {
                !self.host_eager()
                    && (!self.shared_dtypes.is_empty()
                        || self.extends_cpu()
                            && !matches!(kind, crate::OpKind::View | crate::OpKind::Transfer))
            }
        }
    }
}

pub(crate) const fn vendor_target(id: crate::OpId, target: LoweringTarget) -> Option<&'static str> {
    let Some(reg) = id.primitive().lowering else {
        return None;
    };
    let Some((cpu, cuda)) = reg.vendor_targets else {
        return None;
    };
    match target {
        LoweringTarget::Cpu => Some(cpu),
        LoweringTarget::Cuda => Some(cuda),
        LoweringTarget::Portable => None,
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
        let reg = self.lowering?;
        Some(match reg.rule.strategy(ctx, dtype, eager)? {
            LoweringStrategy::StableHlo => LoweringPlan::StableHlo,
            LoweringStrategy::Decomposition => LoweringPlan::Decomposition,
            LoweringStrategy::HostFfi => LoweringPlan::HostFfi(reg.host_ffi?.target),
            LoweringStrategy::VendorFfi => {
                LoweringPlan::VendorFfi(vendor_target(self.id, ctx.target)?)
            }
        })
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
