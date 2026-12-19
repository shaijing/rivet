use rivet_core::{DType, Device, Error, Result, Tensor, TensorIndex};

fn views() -> Result<Vec<Tensor>> {
    let data = Tensor::arange(-60i32, 60, &Device::Cpu)?.reshape([4, 5, 6])?;
    let crop = data.narrow(0, 1, 2)?.narrow(1, 1, 3)?.narrow(2, 1, 4)?;
    Ok(vec![
        crop.force_contiguous()?,
        data.narrow(0, 1, 2)?.narrow(1, 1, 3)?.narrow(2, 0, 4)?,
        data.reshape([5, 4, 3, 2])?.get(2)?.permute(&[2, 1, 0])?,
        crop.narrow(1, 1, 1)?.broadcast_as([2, 3, 4])?,
        crop.narrow(2, 2, 1)?.broadcast_as([2, 3, 4])?,
        crop.get(0)?.get(0)?.get(0)?.broadcast_as([2, 3, 4])?,
        data.reshape([2, 3, 20])?.slice(&[
            TensorIndex::Ellipsis,
            TensorIndex::Slice {
                start: Some(1),
                stop: Some(17),
                step: 4,
            },
        ])?,
        Tensor::arange(0i32, 12, &Device::Cpu)?
            .reshape([2, 6])?
            .unfold(1, 4, 1)?,
    ])
}

#[test]
fn copy_select_and_join_respect_run_boundaries() -> Result<()> {
    let inputs = views()?;
    let ids = Tensor::from_slice(&[0i64, 1, 0, 1, 0, 0], [3, 2], &Device::Cpu)?.get_on_dim(1, 1)?;
    for (x, y) in inputs.iter().zip(inputs.iter().cycle().skip(1)) {
        let xv = x.to_vec::<i32>()?;
        let yv = y.to_vec::<i32>()?;
        assert_eq!(x.force_contiguous()?.to_vec::<i32>()?, xv);
        for axis in 0..=x.rank() {
            let width: usize = x.dims()[axis..].iter().product();
            let expected: Vec<_> = xv
                .chunks(width)
                .zip(yv.chunks(width))
                .flat_map(|(a, b)| a.iter().chain(b).copied())
                .collect();
            let stack = Tensor::stack(&[x, y], axis)?;
            assert!(stack.is_contiguous());
            assert_eq!(stack.to_vec::<i32>()?, expected);
            if axis == x.rank() {
                continue;
            }
            let empty = x.narrow(axis, x.dim(axis)?, 0)?;
            let cat = Tensor::cat(&[x, &empty, y], axis)?;
            assert_eq!(cat.to_vec::<i32>()?, expected);
            let inner = width / x.dim(axis)?;
            let selected: Vec<_> = xv
                .chunks(width)
                .flat_map(|row| {
                    [1, 1, 0]
                        .into_iter()
                        .flat_map(move |i| row[i * inner..(i + 1) * inner].iter().copied())
                })
                .collect();
            assert_eq!(x.index_select(&ids, axis)?.to_vec::<i32>()?, selected);
        }
    }
    Ok(())
}

#[test]
fn independently_strided_operands_keep_logical_order() -> Result<()> {
    let inputs = views()?;
    for x in &inputs {
        let a = x.to_vec::<i32>()?;
        assert_eq!(
            x.neg()?.to_vec::<i32>()?,
            a.iter().map(|v| -v).collect::<Vec<_>>()
        );
        assert_eq!(
            x.gt_scalar(0i32)?.to_vec::<u8>()?,
            a.iter().map(|&v| u8::from(v > 0)).collect::<Vec<_>>()
        );
        assert_eq!(
            x.add_scalar(5i32)?.to_vec::<i32>()?,
            a.iter().map(|v| v + 5).collect::<Vec<_>>()
        );
        for y in &inputs {
            let b = y.to_vec::<i32>()?;
            let pairs = || a.iter().copied().zip(b.iter().copied());
            assert_eq!(
                x.sub(y)?.to_vec::<i32>()?,
                pairs().map(|(x, y)| x - y).collect::<Vec<_>>()
            );
            assert_eq!(
                x.lt(y)?.to_vec::<u8>()?,
                pairs().map(|(x, y)| u8::from(x < y)).collect::<Vec<_>>()
            );
            for mask in [
                Tensor::from_slice(&[1u8, 0, 2], [1, 3, 1], &Device::Cpu)?,
                Tensor::from_slice(&[0u8, 1, 0, 1, 0, 1, 1, 0], [4, 2], &Device::Cpu)?
                    .t()?
                    .unsqueeze(1)?,
            ] {
                let flags = mask.broadcast_as(x.shape())?.to_vec::<u8>()?;
                let expected: Vec<_> = pairs()
                    .zip(flags)
                    .map(|((x, y), c)| if c != 0 { x } else { y })
                    .collect();
                assert_eq!(mask.where_cond(x, y)?.to_vec::<i32>()?, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn empty_inputs_and_partial_errors_are_safe() -> Result<()> {
    let cpu = &Device::Cpu;
    let empty = Tensor::zeros([0, usize::MAX, 2], DType::I32, cpu)?.permute(&[1, 2, 0])?;
    assert_eq!(empty.add(&empty)?.elem_count(), 0);
    assert_eq!(empty.neg()?.elem_count(), 0);
    assert_eq!(empty.lt(&empty)?.elem_count(), 0);
    assert_eq!(Tensor::stack(&[&empty, &empty], 3)?.elem_count(), 0);
    let values = Tensor::ones([3, 4], DType::I32, cpu)?;
    let rhs = Tensor::from_slice(&[2i32, 1, 0], [3, 1], cpu)?;
    assert!(matches!(
        values.broadcast_div(&rhs),
        Err(Error::DivisionByZero { .. })
    ));
    let zero = Tensor::zeros([1, 0], DType::I32, cpu)?;
    let ids = Tensor::from_slice(&[0i32], 1, cpu)?;
    assert!(matches!(
        zero.index_select(&ids, 1),
        Err(Error::InvalidIndex { .. })
    ));
    Ok(())
}

#[test]
fn host_buffer_shares_full_storage_and_packs_views() -> Result<()> {
    use rivet_core::{HostBuffer, host::AlignedBuffer};
    let data = AlignedBuffer::from_slice(&[1i64, 2, 3, i64::MAX])?;
    let ptr = data.base_ptr();
    let host = HostBuffer::from(rivet_core::host::HostBuffer::from(data));
    let tensor = host.to_tensor((2, 2))?;
    assert_eq!(tensor.storage_base_ptr(), ptr);
    assert!(host.to_tensor(3).is_err());
    let retained = tensor.host_buffer()?;
    drop(host);
    assert!(retained.to_tensor(4)?.same_storage(&tensor));
    let read = retained.as_buffer_ref::<i64>(&[2, 2])?;
    assert_eq!(read.as_slice(), &[1, 2, 3, i64::MAX]);
    assert!(retained.as_buffer_ref::<i32>(&[4]).is_err());
    assert!(retained.as_buffer_ref::<i64>(&[3]).is_err());
    for view in views()? {
        let buffer = view.host_buffer()?;
        let packed = buffer.to_tensor(view.shape())?;
        assert_eq!(buffer.storage().len(), view.elem_count());
        assert_eq!(packed.to_vec::<i32>()?, view.to_vec::<i32>()?);
        assert!(packed.is_contiguous());
    }
    let tail = tensor.narrow(0, 1, 1)?.host_buffer()?;
    assert_eq!(tail.storage().nbytes(), 16);
    assert_eq!(tail.to_tensor(2)?.to_vec::<i64>()?, [3, i64::MAX]);
    assert!(!tail.to_tensor(2)?.same_storage(&tensor));
    Ok(())
}
