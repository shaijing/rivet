use crate::{DType, Error, Result, Shape, Storage, Tensor};

crate::tensor::ops::define_ops! { Matmul;
    Matmul => Tensor::matmul, Float, Kernel, Fixed(2) -> Tensor [];
    Norm => Tensor::norm, Float, Kernel, Fixed(1) -> Tensor [];
    Dot => Tensor::dot, Float, Kernel, Fixed(2) -> Tensor [];
    Mv => Tensor::mv, Float, Composite, Fixed(2) -> Tensor [];
    BroadcastMatmul => Tensor::broadcast_matmul, Float, Composite, Fixed(2) -> Tensor [];
}

impl Tensor {
    /// Computes the dot product of two same-shaped floating-point vectors.
    pub fn dot(&self, rhs: &Self) -> Result<Self> {
        if self.rank() != 1 || rhs.rank() != 1 || self.shape() != rhs.shape() {
            return Err(Error::ShapeMismatchBinary {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatch);
        }
        let storage = Storage::dot(self.storage(), self.layout(), rhs.storage(), rhs.layout())?;
        Self::from_exact_owned_storage(storage, Shape::from(()))
    }

    /// Computes the Frobenius/L2 norm of all elements.
    pub fn norm(&self) -> Result<Self> {
        let storage = self.storage();
        let storage = Storage::norm(storage, self.layout())?;
        Self::from_exact_owned_storage(storage, Shape::from(()))
    }

    /// Computes a rank-2 matrix product using the CPU GEMM backend.
    ///
    /// Supports F32/F64 inputs including transposed and strided views, with
    /// native kernels for supported layouts. The output is always a fresh
    /// row-major contiguous tensor.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatch);
        }
        if self.rank() != 2 || rhs.rank() != 2 || self.dims()[1] != rhs.dims()[0] {
            return Err(Error::MatmulShapeMismatch {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }

        if self.storage().matmul_requires_f32(self.dims()[1]) {
            if self.dims()[0] == 0 || rhs.dims()[1] == 0 || self.dims()[1] == 0 {
                return Self::zeros([self.dims()[0], rhs.dims()[1]], self.dtype(), self.device());
            }
            return self
                .to_dtype(DType::F32)?
                .matmul(&rhs.to_dtype(DType::F32)?)?
                .to_dtype(self.dtype());
        }
        let output_shape = Shape::from([self.dims()[0], rhs.dims()[1]]);
        let storage = Storage::matmul(self.storage(), self.layout(), rhs.storage(), rhs.layout())?;
        Self::from_exact_owned_storage(storage, output_shape)
    }

    /// Performs strict matrix-vector multiplication: `[m, n] * [n] = [m]`.
    pub fn mv(&self, rhs: &Self) -> Result<Self> {
        if self.rank() != 2 || rhs.rank() != 1 || self.dims()[1] != rhs.dims()[0] {
            return Err(Error::MatmulShapeMismatch {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }
        self.matmul(&rhs.unsqueeze(1)?)?.squeeze(1)
    }

    /// Performs matrix multiplication after broadcasting leading batch
    /// dimensions. Matrix dimensions remain strict: `[... , m, k]` times
    /// `[... , k, n]` produces `[broadcast(...), m, n]`.
    pub fn broadcast_matmul(&self, rhs: &Self) -> Result<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(Error::DTypeMismatch {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
            });
        }
        if !self.device().same_device(rhs.device()) {
            return Err(Error::DeviceMismatch);
        }
        if self.rank() < 2 || rhs.rank() < 2 {
            return Err(Error::MatmulShapeMismatch {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }

        let lhs_dims = self.dims();
        let rhs_dims = rhs.dims();
        let lhs_matrix = [lhs_dims[lhs_dims.len() - 2], lhs_dims[lhs_dims.len() - 1]];
        let rhs_matrix = [rhs_dims[rhs_dims.len() - 2], rhs_dims[rhs_dims.len() - 1]];
        if lhs_matrix[1] != rhs_matrix[0] {
            return Err(Error::MatmulShapeMismatch {
                lhs: self.dims().to_vec(),
                rhs: rhs.dims().to_vec(),
            });
        }
        let lhs_batch = Shape::from(lhs_dims[..lhs_dims.len() - 2].to_vec());
        let rhs_batch = Shape::from(rhs_dims[..rhs_dims.len() - 2].to_vec());
        let batch = lhs_batch.broadcast_shape_binary_op(&rhs_batch)?;
        if self.storage().matmul_requires_f32(lhs_matrix[1]) {
            if batch.dims().contains(&0) || lhs_matrix.contains(&0) || rhs_matrix[1] == 0 {
                let mut dims = batch.dims().to_vec();
                dims.extend_from_slice(&[lhs_matrix[0], rhs_matrix[1]]);
                return Self::zeros(dims, self.dtype(), self.device());
            }
            return self
                .to_dtype(DType::F32)?
                .broadcast_matmul(&rhs.to_dtype(DType::F32)?)?
                .to_dtype(self.dtype());
        }
        // CPU kernels accept strided inputs, including partially broadcast
        // batches. Only construct views for operands that actually expand.
        let expand = |input: &Self, matrix: [usize; 2]| {
            if input.dims()[..input.rank() - 2] == *batch.dims() {
                return Ok(input.clone());
            }
            let mut dims = Vec::with_capacity(batch.rank() + 2);
            dims.extend_from_slice(batch.dims());
            dims.extend_from_slice(&matrix);
            input.broadcast_as(dims)
        };
        let lhs = expand(self, lhs_matrix)?;
        let rhs = expand(rhs, rhs_matrix)?;
        let empty = batch.dims().contains(&0);
        let mut output_dims = batch.into_dims();
        output_dims.extend_from_slice(&[lhs_matrix[0], rhs_matrix[1]]);
        if empty {
            return Self::zeros(output_dims, self.dtype(), self.device());
        }
        crate::tensor::storage::linalg::broadcast_matmul(&lhs, &rhs, Shape::from(output_dims))
    }
}
