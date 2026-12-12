//! A call owns the entire buffer from checkout until normal return or unwind.
use crate::{Result, Tensor};
use std::{cell::Cell, mem::DropGuard};

thread_local! {
    static SPARE:Cell<Vec<Option<Tensor>>> = const { Cell::new(Vec::new()) };
}

pub(super) fn with_slots<R>(
    count: usize,
    run: impl FnOnce(&mut [Option<Tensor>]) -> Result<R>,
) -> Result<R> {
    // Limit retained empty capacity to 512 KiB per worker on 64-bit hosts.
    // Large sporadic traces release the allocation on exit.
    const MAX_CACHED: usize = 65536;
    let slots = if count <= MAX_CACHED {
        SPARE.try_with(Cell::take).unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut slots = DropGuard::new(slots, |mut v| {
        v.clear();
        if v.capacity() <= MAX_CACHED {
            let _ = SPARE.try_with(|cell| cell.set(v));
        }
    });
    slots.resize_with(count, || None);
    run(&mut slots)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Error};

    #[test]
    fn clear_all_slots_on_error_and_unwind_before_reuse() -> Result<()> {
        for panic in [false, true] {
            let x = Tensor::full(3f32, (), &Device::Cpu)?;
            let weak = x.weak_storage();
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                with_slots(64, |slots| -> Result<()> {
                    slots[63] = Some(x);
                    if panic {
                        panic!("interrupted reverse traversal");
                    }
                    Err(Error::StorageOutOfBounds)
                })
            }));
            if panic {
                assert!(outcome.is_err());
            } else {
                assert!(matches!(outcome, Ok(Err(Error::StorageOutOfBounds))));
            }
            assert!(weak.upgrade().is_none());
            let buffer = SPARE.take();
            assert!(buffer.is_empty() && buffer.capacity() >= 64);
            let address = buffer.as_ptr();
            SPARE.set(buffer);
            with_slots(32, |slots| {
                assert_eq!(slots.as_ptr(), address);
                assert!(slots.iter().all(Option::is_none));
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn nested_checkout_is_isolated_and_huge_buffers_are_released() -> Result<()> {
        with_slots(8, |outer| {
            outer[1] = Some(Tensor::full(1f32, (), &Device::Cpu)?);
            with_slots(8, |inner| {
                assert_ne!(outer.as_ptr(), inner.as_ptr());
                assert!(inner[1].is_none());
                Ok(())
            })?;
            assert!(outer[1].is_some());
            Ok(())
        })?;
        with_slots(100_000, |_| Ok(()))?;
        assert!(SPARE.take().capacity() < 100_000);
        Ok(())
    }
}
