use cuda_device::device;

// Matches the host Launch argument byte for byte.
#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub struct View {
    pub(super) offset: u64,
    pub(super) rank: u64,
    pub(super) dims: [u64; 32],
    pub(super) strides: [u64; 32],
}

#[device]
pub(super) unsafe fn position(view: &View, mut i: u64) -> usize {
    if view.rank == 0 {
        return (view.offset + i) as usize;
    }
    let mut offset = view.offset;
    let mut axis = view.rank as usize;
    while axis != 0 {
        axis -= 1;
        // SAFETY: Rivet validates the rank, dimensions and storage extent.
        unsafe {
            let dim = *view.dims.get_unchecked(axis);
            offset += (i % dim) * *view.strides.get_unchecked(axis);
            i /= dim;
        }
    }
    offset as usize
}

#[device]
unsafe extern "C" {
    pub(crate) fn __nv_expm1(x: f64) -> f64;
    pub(crate) fn __nv_log(x: f64) -> f64;
    pub(crate) fn __nv_exp(x: f64) -> f64;
    pub(crate) fn __nv_log1p(x: f64) -> f64;
}
