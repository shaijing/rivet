use rivet_core::GridIndexing;

use crate::tensor::*;

pub(super) fn indexing(name: &str) -> PyResult<GridIndexing> {
    match name {
        "ij" => Ok(GridIndexing::IJ),
        "xy" => Ok(GridIndexing::XY),
        _ => Err(PyValueError::new_err("indexing must be 'ij' or 'xy'")),
    }
}

#[pymethods]
impl PyTensor {
    fn full_like(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        with_scalar!(self.inner.dtype(), value, |v| py
            .detach(|| self.inner.full_like(v)))
        .map(Self::from)
        .map_err(input_error)
    }

    #[staticmethod]
    #[pyo3(signature=(rows, cols=None, *, diagonal=0, dtype="float32",device="cpu"))]
    fn eye(
        py: Python<'_>,
        rows: usize,
        cols: Option<usize>,
        diagonal: isize,
        dtype: &str,
        device: &str,
    ) -> PyResult<Self> {
        let device = device_from_name(device)?;
        let dtype = dtype_from_name(dtype)?;
        py.detach(|| Tensor::eye(rows, cols.unwrap_or(rows), diagonal, dtype, &device))
            .map(Self::from)
            .map_err(input_error)
    }

    #[staticmethod]
    #[pyo3(signature=(start,end,steps,*,endpoint=true,dtype="float32",device="cpu"))]
    fn linspace(
        py: Python<'_>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        steps: usize,
        endpoint: bool,
        dtype: &str,
        device: &str,
    ) -> PyResult<Self> {
        let device = device_from_name(device)?;
        with_scalar!(dtype_from_name(dtype)?, start, end, |a, b| py
            .detach(|| Tensor::linspace(a, b, steps, endpoint, &device)))
        .map(Self::from)
        .map_err(input_error)
    }

    #[staticmethod]
    #[pyo3(signature=(start,end,steps,*,base=10.,endpoint=true,dtype="float32",device="cpu"))]
    fn logspace(
        py: Python<'_>,
        start: f64,
        end: f64,
        steps: usize,
        base: f64,
        endpoint: bool,
        dtype: &str,
        device: &str,
    ) -> PyResult<Self> {
        let device = device_from_name(device)?;
        let dtype = dtype_from_name(dtype)?;
        py.detach(|| Tensor::logspace(start, end, steps, base, endpoint, dtype, &device))
            .map(Self::from)
            .map_err(input_error)
    }

    #[staticmethod]
    #[pyo3(signature=(tensors, *, indexing="ij"))]
    fn meshgrid(tensors: Vec<PyRef<'_, Self>>, indexing: &str) -> PyResult<Vec<Self>> {
        let inputs = tensors.iter().map(|x| &x.inner).collect::<Vec<_>>();
        Tensor::meshgrid(&inputs, self::indexing(indexing)?)
            .map(|v| v.into_iter().map(Self::from).collect())
            .map_err(input_error)
    }

    #[staticmethod]
    #[pyo3(signature=(tensors, *, indexing="ij"))]
    fn cartesian_grid(
        py: Python<'_>,
        tensors: Vec<PyRef<'_, Self>>,
        indexing: &str,
    ) -> PyResult<Self> {
        let inputs = tensors.iter().map(|x| &x.inner).collect::<Vec<_>>();
        let mode = self::indexing(indexing)?;
        py.detach(|| Tensor::cartesian_grid(&inputs, mode))
            .map(Self::from)
            .map_err(input_error)
    }
}
