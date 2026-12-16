use super::super::CpuDevice;
use super::*;
use crate::tensor::ops::special;

#[test]
fn structured_binding_checks_params_and_requires_shape_only_when_used() -> crate::Result<()> {
    use crate::{Device, Error, OpOutput, OpParams, OutputSpec, Tensor};
    let x = Tensor::ones((2, 2), F32, &Device::Cpu)?;
    let indices = Tensor::zeros(2, I64, &Device::Cpu)?;
    let empty = OutputSpec {
        output: OpOutput::Tensor,
        tensors: vec![],
        iterator_len: None,
    };
    let select = <CpuDevice as crate::tensor::ops::typed::Kernel<special::IndexSelect>>::run;
    assert!(matches!(
        select((&[&x, &indices], &OpParams::None, &empty)),
        Err(Error::InvalidArgument {
            op: "index_select",
            reason: "invalid kernel parameters"
        })
    ));
    assert!(matches!(
        select((&[&x, &indices], &OpParams::Dim(0), &empty)),
        Err(Error::InvalidArgument {
            op: "index_select",
            reason: "expected a concrete output"
        })
    ));
    <CpuDevice as crate::tensor::ops::typed::Kernel<special::IsNan>>::run((
        &[&x],
        &OpParams::None,
        &empty,
    ))?;
    Ok(())
}

#[test]
fn factories_and_mutations_check_access_before_execution() -> crate::Result<()> {
    use crate::{Device, Error, ExclusiveOperand, ExclusiveTensor, OpParams, Tensor};

    let x = Tensor::ones(2, F32, &Device::Cpu)?;
    assert!(matches!(
        special::factory::<special::OnesLike>(&Device::Cpu, &[], &OpParams::None),
        Err(Error::InvalidArgument {
            op: "ones_like",
            ..
        })
    ));
    let mut rng = crate::Generator::new(13);
    assert!(matches!(
        special::random::<special::RandLike>(&Device::Cpu, &[&x], &OpParams::Dim(1), &mut rng),
        Err(Error::InvalidArgument {
            op: "rand_like",
            ..
        })
    ));
    let mut target = ExclusiveTensor::copy_from_tensor(&x)?;
    assert!(matches!(
        target.apply(OpId::Swap, ExclusiveOperand::Read(&[&x]), &OpParams::None),
        Err(Error::InvalidArgument { op: "swap", .. })
    ));
    Ok(())
}

#[test]
fn join_and_index_reject_missing_operands() {
    use crate::{Error, OpOutput, OpParams, OutputSpec, Tensor};
    assert!(matches!(Tensor::cat(&[], 0), Err(Error::EmptyTensorList)));
    let scatter = <CpuDevice as crate::tensor::ops::typed::Kernel<special::Scatter>>::run;
    let empty = OutputSpec {
        output: OpOutput::Tensor,
        tensors: vec![],
        iterator_len: None,
    };
    assert!(matches!(
        scatter((&[], &OpParams::Dim(0), &empty)),
        Err(Error::InvalidArgument {
            op: "scatter",
            reason: "invalid kernel parameters"
        })
    ));
}

#[test]
fn storage_bindings_validate_operands_and_parameters() -> crate::Result<()> {
    use crate::{Device, Error, OpParams, Tensor};

    let x = Tensor::ones((2, 2), F32, &Device::Cpu)?;
    for (op, xs) in [
        (OpId::Softmax, vec![&x, &x]),
        (OpId::MaskedSoftmax, vec![&x]),
    ] {
        assert!(matches!(
            Tensor::apply(op, &xs, &OpParams::Dim(0)),
            Err(Error::InvalidArgument {
                reason: "wrong number of tensor operands",
                ..
            })
        ));
    }
    assert!(matches!(
        Tensor::apply(OpId::Add, &[&x, &x], &OpParams::Dim(0)),
        Err(Error::InvalidArgument { op: "add", .. })
    ));
    Ok(())
}

#[test]
fn axis_binding_rejects_point_arguments() -> crate::Result<()> {
    use crate::{Device, Error, OpParams, Tensor};
    let def = CPU_KERNELS[OpId::Cumsum as usize].unwrap();
    assert_eq!(def.signature, crate::KernelSignature::Axis);
    assert!(def.function_bound);
    let x = Tensor::ones(2, F32, &Device::Cpu)?;
    assert!(matches!(
        Tensor::apply(OpId::Cumsum, &[&x], &OpParams::None),
        Err(Error::InvalidArgument { op: "cumsum", .. })
    ));
    Ok(())
}

#[test]
fn static_contracts_publish_capabilities() {
    for group in kernels::FAMILIES.iter() {
        for entry in *group {
            let id = entry.id;
            let def = CPU_KERNELS[id as usize];
            assert_eq!(def.map(|k| k.signature), entry.signature, "{id}");
            assert_eq!(supported_dtypes(id), entry.dtypes, "{id}");
        }
    }
}

#[test]
fn frontend_signatures_match_published_definitions() {
    for &id in OpId::ALL {
        let kernel = CPU_KERNELS[id as usize];
        assert_eq!(
            kernel.is_some(),
            id.definition().uses_kernel_dispatch(),
            "{id}"
        );
        if let Some(def) = kernel {
            assert!(id.definition().accepts_signature(def.signature), "{id}");
            assert_eq!(def.id, id);
            for &dtype in ALL {
                assert_eq!(
                    crate::Device::Cpu.supports(id, dtype),
                    def.supports(dtype),
                    "{id}"
                );
            }
        }
    }
}
