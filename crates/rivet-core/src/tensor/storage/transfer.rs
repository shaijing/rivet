use std::sync::Arc;

use crate::{Device, LayoutRef, Result, Storage};

impl Storage {
    pub(crate) fn to_device(&self, layout: LayoutRef<'_>, device: &Device) -> Result<Self> {
        layout.validate_for_storage(self.len())?;
        match (self, *device) {
            (Self::Host(host), Device::Host) => Ok(Self::from_host(host.copy_logical(layout)?)),
            (Self::Host(host), Device::Cpu) => {
                // PJRT borrows the entire allocation. Tensor owns the logical
                // layout, including any offset, broadcast or permutation.
                let flat = [host.len()];
                let physical = if layout.contiguous_offsets() == Some((0, host.len())) {
                    layout.dims()
                } else {
                    &flat
                };
                Self::import_cpu(Arc::clone(host), physical)
            }
            (Self::Host(host), dst) => Self::upload(dst, host, layout),
            (_, Device::Host) => self.download(layout),
            (_, dst) if self.device() == dst => self.copy_view(layout, self.dtype()),
            (_, dst) => self
                .download(layout)?
                .to_device(crate::Layout::contiguous(layout.dims()).as_ref(), &dst),
        }
    }
}
