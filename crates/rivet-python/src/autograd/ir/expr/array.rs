use super::*;
use rivet_core::{PadMode, PaddingSide};

#[pymethods]
impl PyExpr {
    fn view(&self, shape: Vec<i128>) -> PyResult<Self> {
        Self::wrap(self.inner.view_infer(&shape))
    }

    fn view_infer(&self, shape: Vec<i128>) -> PyResult<Self> {
        Self::wrap(self.inner.view_infer(&shape))
    }

    fn expand(&self, shape: Vec<usize>) -> PyResult<Self> {
        Self::wrap(self.inner.expand(shape))
    }

    fn broadcast_left(&self, prefix: Vec<usize>) -> PyResult<Self> {
        Self::wrap(self.inner.broadcast_left(prefix))
    }

    #[pyo3(signature=(start_dim=None,end_dim=None))]
    fn flatten(&self, start_dim: Option<isize>, end_dim: Option<isize>) -> PyResult<Self> {
        if self.ndim() == 0 {
            return Self::wrap(self.inner.flatten_all());
        }
        Self::wrap(self.inner.flatten(
            self.axis(start_dim.unwrap_or(0))?,
            self.axis(end_dim.unwrap_or(-1))?,
        ))
    }

    fn flatten_all(&self) -> PyResult<Self> {
        Self::wrap(self.inner.flatten_all())
    }

    fn flatten_from(&self, start_dim: isize) -> PyResult<Self> {
        Self::wrap(self.inner.flatten_from(self.axis(start_dim)?))
    }

    fn flatten_to(&self, end_dim: isize) -> PyResult<Self> {
        Self::wrap(self.inner.flatten_to(self.axis(end_dim)?))
    }

    #[pyo3(signature=(dim=None))]
    fn squeeze(&self, dim: Option<isize>) -> PyResult<Self> {
        match dim {
            Some(d) => Self::wrap(self.inner.squeeze(self.axis(d)?)),
            None => Self::wrap(self.inner.squeeze_all()),
        }
    }

    fn squeeze_all(&self) -> PyResult<Self> {
        Self::wrap(self.inner.squeeze_all())
    }

    fn unsqueeze(&self, dim: isize) -> PyResult<Self> {
        Self::wrap(self.inner.unsqueeze_dims(&[dim]))
    }

    fn squeeze_dims(&self, dims: Vec<isize>) -> PyResult<Self> {
        Self::wrap(self.inner.squeeze_dims(&dims))
    }

    fn unsqueeze_dims(&self, dims: Vec<isize>) -> PyResult<Self> {
        Self::wrap(self.inner.unsqueeze_dims(&dims))
    }

    fn swap_dims(&self, a: isize, b: isize) -> PyResult<Self> {
        Self::wrap(self.inner.swap_dims(self.axis(a)?, self.axis(b)?))
    }

    fn movedim(&self, source: isize, destination: isize) -> PyResult<Self> {
        Self::wrap(self.inner.movedim(source, destination))
    }

    fn movedims(&self, source: Vec<isize>, destination: Vec<isize>) -> PyResult<Self> {
        Self::wrap(self.inner.movedims(&source, &destination))
    }

    fn repeat(&self, repeats: Vec<usize>) -> PyResult<Self> {
        Self::wrap(self.inner.repeat(repeats))
    }

    fn repeat_dim(&self, dim: isize, times: usize) -> PyResult<Self> {
        Self::wrap(self.inner.repeat_dim(self.axis(dim)?, times))
    }

    fn repeat_interleave(&self, repeats: usize, dim: isize) -> PyResult<Self> {
        Self::wrap(self.inner.repeat_interleave(repeats, self.axis(dim)?))
    }

    fn repeat_interleave_counts(&self, counts: &PyTensor, dim: isize) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .repeat_interleave_counts(&counts.inner, self.axis(dim)?),
        )
    }

    fn flip(&self, dims: Vec<isize>) -> PyResult<Self> {
        Self::wrap(
            self.inner.flip(
                &dims
                    .iter()
                    .map(|&d| self.axis(d))
                    .collect::<PyResult<Vec<_>>>()?,
            ),
        )
    }

    fn roll(&self, shift: i32, dim: isize) -> PyResult<Self> {
        Self::wrap(self.inner.roll(shift, self.axis(dim)?))
    }

    fn roll_dims(&self, shifts: Vec<i32>, dims: Vec<isize>) -> PyResult<Self> {
        Self::wrap(self.inner.roll_dims(&shifts, &dims))
    }

    fn narrow(&self, dim: isize, start: usize, length: usize) -> PyResult<Self> {
        Self::wrap(self.inner.narrow(self.axis(dim)?, start, length))
    }

    fn get(&self, index: usize) -> PyResult<Self> {
        Self::wrap(self.inner.get(index))
    }

    fn get_on_dim(&self, dim: isize, index: usize) -> PyResult<Self> {
        Self::wrap(self.inner.get_on_dim(self.axis(dim)?, index))
    }

    fn unfold(&self, dim: isize, size: usize, step: usize) -> PyResult<Self> {
        Self::wrap(self.inner.unfold(self.axis(dim)?, size, step))
    }

    fn slice(&self, key: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::wrap(self.inner.slice(&crate::tensor::advanced::basic_key(key)?))
    }

    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.advanced_index(key)
    }

    #[pyo3(signature=(size,dim=0))]
    fn split(&self, size: usize, dim: isize) -> PyResult<Vec<Self>> {
        self.inner
            .split(size, self.axis(dim)?)
            .map(|xs| xs.into_iter().map(|inner| Self { inner }).collect())
            .map_err(invalid)
    }

    #[pyo3(signature=(chunks,dim=0))]
    fn chunk(&self, chunks: usize, dim: isize) -> PyResult<Vec<Self>> {
        self.inner
            .chunk(chunks, self.axis(dim)?)
            .map(|xs| xs.into_iter().map(|inner| Self { inner }).collect())
            .map_err(invalid)
    }

    #[pyo3(signature=(sizes,dim=0))]
    fn split_with_sizes(&self, sizes: Vec<usize>, dim: isize) -> PyResult<Vec<Self>> {
        self.inner
            .split_with_sizes(&sizes, self.axis(dim)?)
            .map(|xs| xs.into_iter().map(|inner| Self { inner }).collect())
            .map_err(invalid)
    }

    #[pyo3(signature=(dim=0))]
    fn iter_dim(&self, dim: isize) -> PyResult<Vec<Self>> {
        self.inner
            .iter_dim(self.axis(dim)?)
            .map(|xs| xs.into_iter().map(|inner| Self { inner }).collect())
            .map_err(invalid)
    }

    #[pyo3(signature=(offset=0,dim1=-2,dim2=-1))]
    fn diagonal(&self, offset: isize, dim1: isize, dim2: isize) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .diagonal(offset, self.axis(dim1)?, self.axis(dim2)?),
        )
    }

    #[pyo3(signature=(offset=0))]
    fn diag(&self, offset: isize) -> PyResult<Self> {
        Self::wrap(self.inner.diag(offset))
    }

    #[pyo3(signature=(offset=0,dim1=-2,dim2=-1))]
    fn trace(&self, offset: isize, dim1: isize, dim2: isize) -> PyResult<Self> {
        Self::wrap(self.inner.trace(offset, self.axis(dim1)?, self.axis(dim2)?))
    }

    #[staticmethod]
    #[pyo3(signature=(tensors,dim=0))]
    fn cat(tensors: Vec<PyRef<'_, PyExpr>>, dim: usize) -> PyResult<Self> {
        Self::wrap(Expr::cat(
            &tensors.iter().map(|a| &a.inner).collect::<Vec<_>>(),
            dim,
        ))
    }

    #[staticmethod]
    #[pyo3(signature=(tensors,dim=0))]
    fn stack(tensors: Vec<PyRef<'_, PyExpr>>, dim: usize) -> PyResult<Self> {
        Self::wrap(Expr::stack(
            &tensors.iter().map(|a| &a.inner).collect::<Vec<_>>(),
            dim,
        ))
    }

    fn pad_constant(&self, padding: Vec<(usize, usize)>, value: f64) -> PyResult<Self> {
        Self::wrap(self.inner.pad_constant(&padding, value))
    }

    #[pyo3(signature=(padding,mode="constant",value=None))]
    fn pad(&self, padding: Vec<(usize, usize)>, mode: &str, value: Option<f64>) -> PyResult<Self> {
        if mode == "constant" {
            return Self::wrap(self.inner.pad_constant(&padding, value.unwrap_or(0.)));
        }
        let mode = match (mode, value) {
            ("zero", None) => PadMode::Zero,
            ("edge", None) => PadMode::Edge,
            ("reflect", None) => PadMode::Reflect,
            ("circular", None) => PadMode::Circular,
            _ => return Err(PyValueError::new_err("invalid padding mode or value")),
        };
        Self::wrap(self.inner.pad(&padding, mode))
    }

    fn pad_with_zeros(&self, dim: isize, left: usize, right: usize) -> PyResult<Self> {
        Self::wrap(self.inner.pad_with_zeros(self.axis(dim)?, left, right))
    }

    fn pad_with_same(&self, dim: isize, left: usize, right: usize) -> PyResult<Self> {
        Self::wrap(self.inner.pad_with_same(self.axis(dim)?, left, right))
    }

    #[staticmethod]
    fn stack_padded(
        tensors: Vec<PyRef<'_, PyExpr>>,
        sample_shape: Vec<usize>,
        fill: f64,
    ) -> PyResult<Self> {
        Self::wrap(Expr::stack_padded(
            &tensors.iter().map(|a| &a.inner).collect::<Vec<_>>(),
            &sample_shape,
            fill,
        ))
    }

    #[staticmethod]
    #[pyo3(signature=(tensors,padding_value=0.,side="right"))]
    fn pad_sequence(
        tensors: Vec<PyRef<'_, PyExpr>>,
        padding_value: f64,
        side: &str,
    ) -> PyResult<(Self, Self)> {
        Expr::pad_sequence(
            &tensors.iter().map(|x| &x.inner).collect::<Vec<_>>(),
            padding_value,
            match side {
                "left" => PaddingSide::Left,
                "right" => PaddingSide::Right,
                _ => return Err(PyValueError::new_err("expected left or right padding")),
            },
        )
        .map(|(x, y)| (Self { inner: x }, Self { inner: y }))
        .map_err(invalid)
    }

    fn advanced_index(&self, index: &Bound<'_, PyAny>) -> PyResult<Self> {
        crate::tensor::advanced::with_indices(index, |keys| {
            Self::wrap(self.inner.advanced_index(keys))
        })
    }

    fn copy(&self) -> PyResult<Self> {
        Self::wrap(self.inner.copy())
    }

    fn contiguous(&self) -> PyResult<Self> {
        Self::wrap(self.inner.contiguous())
    }

    fn force_contiguous(&self) -> PyResult<Self> {
        Self::wrap(self.inner.force_contiguous())
    }

    fn copy_to(&self, device: &str) -> PyResult<Self> {
        Self::wrap(self.inner.copy_to(&device_from_name(device)?))
    }

    fn to_device(&self, device: &str) -> PyResult<Self> {
        Self::wrap(self.inner.to_device(&device_from_name(device)?))
    }

    #[staticmethod]
    fn copy_many_to(tensors: Vec<PyRef<'_, PyExpr>>, device: &str) -> PyResult<Vec<Self>> {
        Expr::copy_many_to(
            &tensors.iter().map(|x| &x.inner).collect::<Vec<_>>(),
            &device_from_name(device)?,
        )
        .map(|xs| xs.into_iter().map(|inner| Self { inner }).collect())
        .map_err(invalid)
    }
}
