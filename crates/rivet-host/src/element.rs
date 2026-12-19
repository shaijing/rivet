#[cfg(test)]
mod tests {
    use crate::BufferElement;

    #[test]
    fn exact_output_bulk_write_uses_final_aligned_storage() {
        let storage = <u8 as BufferElement>::into_buffer_writer(5, |output| {
            output.extend_from_slice(&[1, 2])?;
            output.extend_from_slice(&[3, 4, 5])
        })
        .unwrap();

        assert_eq!(storage.as_slice::<u8>().unwrap(), [1, 2, 3, 4, 5]);
        assert_eq!(
            storage.base_ptr() as usize % crate::HOST_STORAGE_ALIGNMENT,
            0
        );
    }

    #[test]
    fn exact_output_bulk_write_rejects_overflow() {
        let error = <u8 as BufferElement>::into_buffer_writer(2, |output| {
            output.extend_from_slice(&[1, 2, 3])
        })
        .unwrap_err();

        assert!(matches!(error, crate::Error::StorageOutOfBounds));
    }
}
