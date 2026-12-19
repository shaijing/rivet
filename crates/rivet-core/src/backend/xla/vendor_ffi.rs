//! Typed PJRT custom calls. Each operation binds a CPU handler and can
//! also bind a CUDA handler. Portable StableHLO has no callback targets.

use rivet_pjrt::{PjrtClient, ffi::*};

use crate::backend::xla::buffer::{Input, Output, Slot, dtype};
use crate::{Device, LoweringTarget, OpId, ir};

pub(crate) type Adapter =
    fn(OpId, &crate::OpParams, &[Input<'_>], &mut [Output<'_>]) -> crate::Result<()>;

pub(crate) trait VendorOp {
    const OP: OpId;
    const CPU: &'static str;
    const CUDA: Option<&'static str> = None;
    const ADAPTER: Option<(&'static str, Adapter)> = None;
}

type Register = fn(&PjrtClient) -> rivet_pjrt::Result<()>;

#[derive(Clone, Copy, Debug)]
pub struct VendorFfiRegistration {
    pub id: OpId,
    pub cpu_target: &'static str,
    pub cuda_target: Option<&'static str>,
    /// Name of the slice adapter for a parameterized row-major call.
    pub kernel: Option<&'static str>,
    register_cpu: Register,
    #[cfg(feature = "cuda-13")]
    register_cuda: Option<Register>,
}

impl VendorFfiRegistration {
    pub(crate) const fn of<Op: VendorOp>() -> Self {
        Self {
            id: Op::OP,
            cpu_target: Op::CPU,
            cuda_target: Op::CUDA,
            kernel: match Op::ADAPTER {
                Some((name, _)) => Some(name),
                None => None,
            },
            register_cpu: PjrtClient::register_cpu_handler::<Handler<Op>>,
            #[cfg(feature = "cuda-13")]
            register_cuda: if Op::CUDA.is_some() {
                Some(PjrtClient::register_cuda_handler::<Handler<Op>>)
            } else {
                None
            },
        }
    }

    pub const fn target(&self, target: LoweringTarget) -> Option<&'static str> {
        match target {
            LoweringTarget::Cpu => Some(self.cpu_target),
            LoweringTarget::Cuda => self.cuda_target,
            LoweringTarget::Portable => None,
        }
    }

    /// Static symbols are available for export even on CPU-only builds.
    pub fn all() -> impl Iterator<Item = Self> {
        crate::PRIMITIVES
            .iter()
            .filter_map(|def| def.lowering?.vendor_ffi)
    }
}

pub(super) fn register(client: &PjrtClient) -> rivet_pjrt::Result<()> {
    for entry in VendorFfiRegistration::all() {
        match client.device() {
            rivet_pjrt::PjrtDevice::Cpu => (entry.register_cpu)(client)?,
            #[cfg(feature = "cuda-13")]
            rivet_pjrt::PjrtDevice::Cuda(_) => {
                if let Some(register) = entry.register_cuda {
                    register(client)?;
                }
            }
            #[cfg(not(feature = "cuda-13"))]
            rivet_pjrt::PjrtDevice::Cuda(_) => unreachable!("CUDA plugin is disabled"),
        }
    }
    Ok(())
}

// The symbol statically binds both the operation and its implementation.
// Attributes supplied by a module cannot redirect a callback.
struct Handler<Op>(std::marker::PhantomData<Op>);

impl<Op: VendorOp> CpuHandler for Handler<Op> {
    const NAME: &'static str = Op::CPU;
    fn execute(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
        match Op::ADAPTER {
            Some((_, adapter)) => execute(Op::OP, adapter, frame),
            None => super::lapack::run(Op::OP, frame),
        }
    }
}

#[cfg(feature = "cuda-13")]
impl<Op: VendorOp> CudaHandler for Handler<Op> {
    const NAME: &'static str = Op::CUDA.expect("missing CUDA target");
    fn execute(frame: &FfiCallFrame<'_>, stream: FfiStream) -> Result<(), FfiError> {
        super::cuda::factor::run(Op::OP, frame, stream)
    }
}

fn invalid(e: impl std::fmt::Display) -> FfiError {
    FfiError::invalid_argument(e.to_string())
}

fn execute(id: OpId, adapter: Adapter, frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
    if !id.primitive().schema.inputs.accepts(frame.input_count()) || frame.input_count() == 0 {
        return Err(invalid("invalid host input arity"));
    }
    if frame.attribute_count() != 1 || frame.attribute_name(0)? != "params" {
        return Err(invalid("invalid host attributes"));
    }
    let attr = frame.attribute(0)?;
    let params = ir::unpack(
        attr.string()
            .ok_or_else(|| invalid("missing host parameters"))?,
    )
    .map_err(invalid)?;
    let inputs = (0..frame.input_count())
        .map(|i| {
            let FfiInput::Buffer { buffer } = frame.input(i)?;
            Ok(buffer)
        })
        .collect::<Result<Vec<_>, FfiError>>()?;
    if !Device::Cpu.supports(id, dtype(&inputs[0])?) {
        return Err(invalid("unsupported CPU custom call dtype"));
    }
    let outputs = (0..frame.output_count())
        .map(|i| {
            let FfiOutput::Buffer { buffer } = frame.output(i)?;
            Ok(buffer)
        })
        .collect::<Result<Vec<_>, FfiError>>()?;
    let ins = inputs
        .iter()
        .map(Slot::new)
        .collect::<Result<Vec<_>, _>>()?;
    let mut outs = outputs
        .iter()
        .map(Slot::new)
        .collect::<Result<Vec<_>, _>>()?;
    let specs = ins
        .iter()
        .map(|b| crate::TensorSpec::new(b.shape().to_vec(), b.kind(), Device::Cpu))
        .collect::<Vec<_>>();
    let expected = id.infer(&specs, &params.infer_options()).map_err(invalid)?;
    if expected.tensors.len() != frame.output_count() {
        return Err(invalid("invalid host output arity"));
    }
    for (slot, spec) in outs.iter().zip(&expected.tensors) {
        if slot.shape().len() != spec.shape.len()
            || spec
                .shape
                .iter()
                .zip(slot.shape())
                .any(|(n, &d)| n.is_some_and(|n| n != d))
        {
            return Err(invalid("host result shape mismatch"));
        }
        if slot.kind() != spec.dtype {
            return Err(invalid("host result dtype mismatch"));
        }
    }
    for (i, b) in outs.iter().enumerate() {
        let r = b.range();
        for other in ins.iter().chain(&outs[..i]) {
            let s = other.range();
            if !r.is_empty() && !s.is_empty() && r.start < s.end && s.start < r.end {
                return Err(invalid("overlapping host buffers"));
            }
        }
    }
    // SAFETY: all CPU inputs are initialized. Every checked output
    // range is disjoint from all inputs and all other outputs.
    let x = ins
        .iter()
        .map(|b| unsafe { b.read() })
        .collect::<Result<Vec<_>, _>>()?;
    let mut y = outs
        .iter_mut()
        .map(|b| {
            // SAFETY: the range validation above includes earlier result slots.
            unsafe { b.write() }
        })
        .collect::<Result<Vec<_>, _>>()?;
    debug_assert!(
        x.iter()
            .zip(&specs)
            .all(|(input, spec)| input.shape() == spec.dims())
    );
    debug_assert!(
        y.iter()
            .zip(&expected.tensors)
            .all(|(output, spec)| output.shape().len() == spec.shape.len())
    );
    adapter(id, &params, &x, &mut y).map_err(super::diagnostic::report)
}

#[cfg(test)]
mod tests {
    use crate::backend::xla::vendor_ffi::*;
    use crate::{LoweringRule, OpParams, PrimitiveId};

    // Exercise the optional adapter ABI without adding a production lowering.
    struct TestAdd;
    impl PrimitiveId for TestAdd {
        fn id(&self) -> OpId {
            OpId::Add
        }
    }
    impl LoweringRule for TestAdd {
        const RULE: crate::LoweringPolicy = crate::LoweringPolicy::VendorFfi;
        crate::tensor::ops::define_ops!(@bind_lowering Add test_slice_add [add] []);
    }

    fn add(
        _: OpId,
        params: &OpParams,
        inputs: &[Input<'_>],
        outputs: &mut [Output<'_>],
    ) -> crate::Result<()> {
        let _ = params;
        let ([Input::I32(a), Input::I32(b)], [Output::I32(dst)]) = (inputs, outputs) else {
            return Err(crate::ir::invalid(
                "expected two i32 inputs and one i32 output",
            ));
        };
        for ((x, y), dst) in a
            .as_slice()
            .iter()
            .zip(b.as_slice())
            .zip(dst.as_mut_slice())
        {
            *dst = x.wrapping_add(*y);
        }
        Ok(())
    }

    #[test]
    fn parameterized_cpu_adapter_runs_through_pjrt() -> Result<(), Box<dyn std::error::Error>> {
        use crate::{DType, LoweringContext, LoweringPlan, LoweringRegistration};
        let rule = LoweringRegistration::of::<TestAdd>(Some(&[DType::I32]), &[]);
        let registration = rule.vendor_ffi.expect("slice binding");
        let cpu = LoweringContext::for_location(Device::Cpu)?;
        assert_eq!(
            rule.plan(cpu, DType::I32, true),
            Some(LoweringPlan::VendorFfi(registration.cpu_target))
        );
        assert_eq!(rule.plan(cpu, DType::F32, false), None);
        assert_eq!(registration.target(LoweringTarget::Cuda), None);
        assert_eq!(registration.target(LoweringTarget::Portable), None);
        let client = super::super::cpu_client()?;
        (registration.register_cpu)(&client)?;
        let module = format!(
            r#"module {{
            func.func @main(%a: tensor<2xi32>, %b: tensor<2xi32>) -> tensor<2xi32> {{
                %c = stablehlo.custom_call @{}(%a, %b) {{
                    api_version = 4 : i32, backend_config = {{params = "{}"}},
                    operand_layouts = [dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>],
                    result_layouts = [dense<0> : tensor<1xindex>]
                }} : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi32>
                return %c : tensor<2xi32>
            }}
        }}"#,
            registration.cpu_target,
            ir::pack(&OpParams::None)?
        );
        let program = client.compile_stablehlo(&module)?;
        let inputs = [[2i32, -1], [3, 4]]
            .iter()
            .zip(program.inputs())
            .map(|(data, spec)| client.put_bytes(bytemuck::cast_slice(data), spec.clone()))
            .collect::<rivet_pjrt::Result<Vec<_>>>()?;
        let result = program.run_buffers(&inputs)?;
        assert_eq!(
            result[0].to_bytes()?,
            bytemuck::cast_slice::<i32, u8>(&[5, 3])
        );
        Ok(())
    }
}
