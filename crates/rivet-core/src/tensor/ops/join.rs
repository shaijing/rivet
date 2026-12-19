use crate::tensor::ops::Eager;
use crate::{Error, Result, Tensor};
use crate::{bind, primitives};

crate::tensor::ops::define_ops! { Join;
    276: Cat => Tensor::cat, Kernel, Variadic(1) -> Tensor [dim] => join host(all) jvp(Linear) batch(View) ir(Axis "rivet.cat") lowering(StableHlo shared(all));
    277: Stack => Tensor::stack, Kernel, Variadic(1) -> Tensor [dim] => join host(all) jvp(Linear) batch(View) ir(Axis "rivet.stack") lowering(Decomposition shared(all));
}

impl Tensor {
    pub fn cat(tensors: &[&Self], dim: usize) -> Result<Self> {
        check_axis(tensors, dim, false)?;
        bind(primitives::Cat, tensors, dim)
    }

    pub fn stack(tensors: &[&Self], dim: usize) -> Result<Self> {
        check_axis(tensors, dim, true)?;
        bind(primitives::Stack, tensors, dim)
    }
}

fn check_axis(tensors: &[&Tensor], dim: usize, stack: bool) -> Result<()> {
    let rank = tensors.first().ok_or(Error::EmptyTensorList)?.rank() + usize::from(stack);
    if dim >= rank {
        return Err(Error::InvalidConcatDim { dim, rank });
    }
    Ok(())
}

impl Eager<&[&Tensor], usize> for primitives::Cat {
    type Output = Tensor;
    fn eager(self, inputs: &[&Tensor], axis: usize) -> Result<Tensor> {
        pack_host(crate::OpId::Cat, inputs, axis)
    }
}

impl Eager<&[&Tensor], usize> for primitives::Stack {
    type Output = Tensor;
    fn eager(self, inputs: &[&Tensor], axis: usize) -> Result<Tensor> {
        pack_host(crate::OpId::Stack, inputs, axis)
    }
}

// Pack one slab per input for each outer coordinate. A contiguous slab can
// be copied in bulk, including the common leading-axis batch case.
fn pack_host(id: crate::OpId, inputs: &[&Tensor], dim: usize) -> Result<Tensor> {
    let (shape, axis) = super::infer::join_plan(
        id,
        dim as isize,
        inputs.iter().map(|x| (x.dims(), x.dtype(), x.device())),
    )?;
    let first = inputs[0];
    if !first.device().is_host() {
        return Err(Error::UnsupportedBackendOperation { op: id.name() });
    }
    // A leading-axis join consumes each input once, in full. Avoid a
    // per-input slab plan and offset iterators for this common batch path.
    if axis == 0 {
        return numeric_type!(first.dtype(), |T| {
            Tensor::from_exact_writer(shape, first.device(), |out: &mut crate::ExactOutput<T>| {
                for input in inputs {
                    let layout = input.layout()?;
                    let data = input.storage()?.as_slice::<T>()?;
                    if let Some((start, end)) = layout.contiguous_offsets() {
                        out.extend_from_slice(
                            data.get(start..end).ok_or(Error::StorageOutOfBounds)?,
                        )?;
                    } else {
                        crate::host::StridedBufferRef::new(data, layout)?
                            .append_to(&mut out.builder)?;
                    }
                }
                Ok(())
            })
        });
    }
    let outer = crate::host::checked_element_count(&shape.dims()[..axis])?;
    numeric_type!(first.dtype(), |T| {
        let mut slabs = inputs
            .iter()
            .map(|t| {
                let l = t.layout()?;
                let data = t.storage()?.as_slice::<T>()?;
                let suffix =
                    crate::host::StridedLayoutRef::new(&l.dims()[axis..], &l.stride()[axis..], 0)?;
                Ok((
                    data,
                    crate::host::StridedIndex::new(
                        &l.dims()[..axis],
                        &l.stride()[..axis],
                        l.start_offset(),
                    ),
                    suffix,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::from_exact_writer(
            shape,
            &crate::Device::Host,
            |out: &mut crate::ExactOutput<T>| {
                if inputs.iter().all(|t| t.elem_count() == 0) {
                    return Ok(());
                }
                for _ in 0..outer {
                    for (data, offsets, layout) in &mut slabs {
                        if layout.checked_elem_count()? == 0 {
                            continue;
                        }
                        let start = offsets.next().ok_or(Error::StorageOutOfBounds)?;
                        let layout = crate::host::StridedLayoutRef::new(
                            layout.dims(),
                            layout.stride(),
                            start,
                        )?;
                        let view = crate::host::StridedBufferRef::new(data, layout)?;
                        view.append_to(&mut out.builder)?;
                    }
                }
                Ok(())
            },
        )
    })
}
