use crate::{Device, LayoutRef, PjrtStorage, Result, host_kernels::CopyLogical};
impl PjrtStorage {
    pub(crate) fn to_device(&self, layout: LayoutRef<'_>, device: &Device) -> Result<Self> {
        match (self.device(), *device) {
            (Device::Cpu, Device::Cpu) => Ok(Self::from_host(self.host()?.copy_logical(layout)?)),
            (_, Device::Cpu) => self.download(layout),
            (Device::Cpu, dst) => Self::upload(dst, self.host()?, layout),
            (src, dst) if src == dst => self.copy_view(layout, self.dtype()),
            (_, dst) => Self::upload(
                dst,
                self.download(layout)?.host()?,
                crate::Layout::contiguous(layout.dims()).as_ref(),
            ),
        }
    }
}
