use super::Tensor;
use crate::{Error, Result, Storage, cuda_backend::CudaSgdOptions};

impl Tensor {
    /// Apply a fused SGD update to detached CUDA tensors.
    #[doc(hidden)]
    pub fn cuda_sgd_update(
        &self,
        gradient: &Self,
        previous: Option<&Self>,
        options: CudaSgdOptions,
    ) -> Result<(Self, Option<Self>)> {
        check_untracked!("cuda_sgd_update", self, gradient);
        let (Storage::Cuda(parameter), Storage::Cuda(grad)) = (self.storage(), gradient.storage())
        else {
            return Err(Error::DeviceMismatch);
        };
        let previous = previous
            .map(|previous| {
                check_untracked!("cuda_sgd_update", previous);
                match previous.storage() {
                    Storage::Cuda(buffer) => Ok((buffer, previous.layout())),
                    Storage::Cpu(_) => Err(Error::DeviceMismatch),
                }
            })
            .transpose()?;
        let (parameter, momentum) =
            parameter.sgd_update(self.layout(), (grad, gradient.layout()), previous, options)?;
        let wrap =
            |storage| Self::from_exact_owned_storage(Storage::Cuda(storage), self.shape().clone());
        Ok((wrap(parameter)?, momentum.map(wrap).transpose()?))
    }
}
