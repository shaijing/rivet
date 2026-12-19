use crate::tensor::*;

/// A private contiguous copy for exclusive updates. into_tensor consumes it.
#[pyclass(name = "ExclusiveTensor", module = "rivet")]
pub(crate) struct PyExclusiveTensor(Option<rivet_core::ExclusiveTensor>);

fn consumed() -> PyErr {
    PyValueError::new_err("exclusive tensor was already consumed")
}

impl PyExclusiveTensor {
    fn inner_mut(&mut self) -> PyResult<&mut rivet_core::ExclusiveTensor> {
        self.0.as_mut().ok_or_else(consumed)
    }

    fn inner(&self) -> PyResult<&rivet_core::ExclusiveTensor> {
        self.0.as_ref().ok_or_else(consumed)
    }
}

#[pymethods]
impl PyExclusiveTensor {
    fn spec<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        super::inference::spec_dict(py, self.inner()?.spec())
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner()?.dims().iter().copied())
    }

    #[getter]
    fn dtype(&self) -> PyResult<&'static str> {
        Ok(self.inner()?.dtype().name())
    }

    #[getter]
    fn device(&self) -> PyResult<String> {
        Ok(device_name(self.inner()?.device()))
    }

    #[getter]
    fn storage_layout(&self) -> PyResult<&'static str> {
        Ok(self.inner()?.storage_layout().name())
    }

    #[getter]
    fn strides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner()?.stride().iter().copied())
    }

    #[getter]
    fn storage_offset(&self) -> PyResult<usize> {
        Ok(self.inner()?.layout().start_offset())
    }

    fn storage_bounds(&self) -> PyResult<Option<(usize, usize)>> {
        Ok(self.inner()?.layout().storage_bounds())
    }

    fn is_contiguous(&self) -> PyResult<bool> {
        Ok(self.inner()?.layout().is_contiguous())
    }

    fn validate_for_storage(&self, storage_len: usize) -> PyResult<()> {
        self.inner()?
            .layout()
            .validate_for_storage(storage_len)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    #[new]
    fn new(py: Python<'_>, source: &PyTensor) -> PyResult<Self> {
        py.detach(|| rivet_core::ExclusiveTensor::copy_from_tensor(&source.inner))
            .map(|x| Self(Some(x)))
            .map_err(input_error)
    }
    fn into_tensor(&mut self) -> PyResult<PyTensor> {
        Ok(self
            .0
            .take()
            .ok_or_else(consumed)?
            .into_tensor()
            .map_err(input_error)?
            .into())
    }
}

macro_rules! updates {
    ($($name:ident($($x:ident),*; $($arg:ident: $ty:ty = $default:literal),+) => ($($value:expr),+);)+) => {
        #[pymethods]
        impl PyExclusiveTensor {
            $(
                #[pyo3(signature = ($($x,)* *, $($arg=$default),+))]
                fn $name(&mut self, py: Python<'_>, $($x: &PyTensor,)* $($arg: $ty),+) -> PyResult<()> {
                    let dest = self.inner_mut()?;
                    py.detach(|| dest.$name($($value),+)).map_err(input_error)
                }
            )+
        }
    };
}

updates! {
    scale(; alpha: f64 = 1.0) => (alpha);
    axpy(x; alpha: f64 = 1.0) => (alpha, &x.inner);
    axpby(x; alpha: f64 = 1.0, beta: f64 = 1.0) => (alpha, &x.inner, beta);
    addmm(x, y; alpha: f64 = 1.0, beta: f64 = 1.0) => (&x.inner, &y.inner, alpha, beta);
    addmv(x, y; alpha: f64 = 1.0, beta: f64 = 1.0) => (&x.inner, &y.inner, alpha, beta);
    addr(x, y; alpha: f64 = 1.0, beta: f64 = 1.0) => (&x.inner, &y.inner, alpha, beta);
    baddbmm(x, y; alpha: f64 = 1.0, beta: f64 = 1.0) => (&x.inner, &y.inner, alpha, beta);
    addbmm(x, y; alpha: f64 = 1.0, beta: f64 = 1.0) => (&x.inner, &y.inner, alpha, beta);
    batch_addmv(x, y; alpha: f64 = 1.0, beta: f64 = 1.0, transpose: bool = false) => (&x.inner, &y.inner, alpha, beta, transpose);
    gram(x; transpose: bool = false) => (&x.inner, transpose);
    gram_update(x; transpose: bool = false, alpha: f64 = 1.0, beta: f64 = 1.0, upper: bool = false) => (&x.inner, transpose, alpha, beta, upper);
    symmetric_rank1_update(x; alpha: f64 = 1.0, beta: f64 = 1.0, upper: bool = false) => (&x.inner, alpha, beta, upper);
    symmetric_rank2_update(x, y; alpha: f64 = 1.0, beta: f64 = 1.0, upper: bool = false) => (&x.inner, &y.inner, alpha, beta, upper);
    symmetric_rank2k_update(x, y; transpose: bool = false, alpha: f64 = 1.0, beta: f64 = 1.0, upper: bool = false) => (&x.inner, &y.inner, transpose, alpha, beta, upper);
}

#[pymethods]
impl PyExclusiveTensor {
    fn copy_from(&mut self, py: Python<'_>, x: &PyTensor) -> PyResult<()> {
        let dest = self.inner_mut()?;
        py.detach(|| dest.copy_from(&x.inner)).map_err(input_error)
    }

    fn swap(&mut self, py: Python<'_>, peer: &mut Self) -> PyResult<()> {
        let (dest, peer) = (self.inner_mut()?, peer.inner_mut()?);
        py.detach(|| dest.swap(peer)).map_err(input_error)
    }

    fn rotate(&mut self, py: Python<'_>, peer: &mut Self, c: f64, s: f64) -> PyResult<()> {
        let (dest, peer) = (self.inner_mut()?, peer.inner_mut()?);
        py.detach(|| dest.rotate(peer, c, s)).map_err(input_error)
    }

    #[pyo3(signature = (matrix, *, upper=false, unit_diagonal=false, transpose=false, side="left"))]
    fn batch_triangular_solve(
        &mut self,
        py: Python<'_>,
        matrix: &PyTensor,
        upper: bool,
        unit_diagonal: bool,
        transpose: bool,
        side: &str,
    ) -> PyResult<()> {
        let options = rivet_core::TriangularOptions {
            upper,
            unit_diagonal,
            transpose,
            side: super::parameters::side(side)?,
        };
        let dest = self.inner_mut()?;
        py.detach(|| dest.batch_triangular_solve(&matrix.inner, options))
            .map_err(input_error)
    }

    #[pyo3(signature = (matrix, *, upper=false, unit_diagonal=false, transpose=false, side="left"))]
    fn batch_triangular_solve_vector(
        &mut self,
        py: Python<'_>,
        matrix: &PyTensor,
        upper: bool,
        unit_diagonal: bool,
        transpose: bool,
        side: &str,
    ) -> PyResult<()> {
        let options = rivet_core::TriangularOptions {
            upper,
            unit_diagonal,
            transpose,
            side: super::parameters::side(side)?,
        };
        let dest = self.inner_mut()?;
        py.detach(|| dest.batch_triangular_solve_vector(&matrix.inner, options))
            .map_err(input_error)
    }
}
