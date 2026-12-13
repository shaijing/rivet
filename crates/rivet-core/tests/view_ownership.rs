use rivet_core::{Device, Result, Tensor, TensorIndex::Slice};

#[test]
fn small_slices_retain_the_source_until_the_last_alias_is_released() -> Result<()> {
    let source = Tensor::arange(0i32, 1000, &Device::Cpu)?;
    let weak = source.weak_storage();
    let tiny = source.slice(&[Slice {
        start: Some(8),
        stop: Some(12),
        step: 2,
    }])?;
    let source = source
        .try_into_exclusive()
        .expect_err("the slice still borrows storage");
    drop(source);
    assert!(weak.upgrade().is_some());
    assert_eq!(tiny.storage_bytes(), 4000);
    assert_eq!(tiny.logical_bytes(), 8);
    assert!(tiny.to_dtype(tiny.dtype())?.same_storage(&tiny));
    assert!(tiny.to_device(&Device::Cpu)?.same_storage(&tiny));
    let copy = tiny.copy()?;
    assert!(!copy.same_storage(&tiny));
    assert_eq!(copy.layout(), tiny.layout());
    assert_eq!(copy.storage_bytes(), tiny.storage_bytes());
    let compact = tiny.contiguous()?;
    assert_eq!(compact.storage_bytes(), 8);
    assert!(compact.contiguous()?.same_storage(&compact));
    assert!(!compact.force_contiguous()?.same_storage(&compact));
    let exclusive = tiny.try_into_exclusive().expect("the last alias is gone");
    drop(exclusive);
    assert!(weak.upgrade().is_none());
    assert_eq!(copy.to_vec::<i32>()?, [8, 10]);
    assert_eq!(compact.to_vec::<i32>()?, [8, 10]);
    Ok(())
}
