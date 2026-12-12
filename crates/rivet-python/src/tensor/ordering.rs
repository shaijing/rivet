use super::*;

fn pair((values, indices): (Tensor, Tensor)) -> (PyTensor, PyTensor) {
    (values.into(), indices.into())
}

#[derive(FromPyObject)]
enum Axes {
    Axis(isize),
    List(Vec<isize>),
}

impl Axes {
    fn all(rank: usize) -> Self {
        Self::List((0..rank as isize).collect())
    }

    fn dims(&self) -> &[isize] {
        match self {
            Self::Axis(axis) => std::slice::from_ref(axis),
            Self::List(axes) => axes,
        }
    }
}

#[pymethods]
impl PyTensor {
    #[pyo3(signature=(dim=-1, descending=false))]
    fn argsort(&self, py: Python<'_>, dim: isize, descending: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.argsort(dim, descending))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, descending=false))]
    fn sort(&self, py: Python<'_>, dim: isize, descending: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.sort(dim, descending))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, descending=false))]
    fn sort_with_indices(
        &self,
        py: Python<'_>,
        dim: isize,
        descending: bool,
    ) -> PyResult<(Self, Self)> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.sort_with_indices(dim, descending))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(k, dim=-1, largest=true, sorted=true))]
    fn topk(
        &self,
        py: Python<'_>,
        k: usize,
        dim: isize,
        largest: bool,
        sorted: bool,
    ) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.topk(k, dim, largest, sorted))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(k, dim=-1, largest=true, sorted=true))]
    fn topk_with_indices(
        &self,
        py: Python<'_>,
        k: usize,
        dim: isize,
        largest: bool,
        sorted: bool,
    ) -> PyResult<(Self, Self)> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.topk_with_indices(k, dim, largest, sorted))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(k, dim=-1, largest=true, sorted=true))]
    fn argtopk(
        &self,
        py: Python<'_>,
        k: usize,
        dim: isize,
        largest: bool,
        sorted: bool,
    ) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.argtopk(k, dim, largest, sorted))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn min_with_indices(
        &self,
        py: Python<'_>,
        dim: isize,
        keepdim: bool,
    ) -> PyResult<(Self, Self)> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.min_with_indices(dim, keepdim))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn max_with_indices(
        &self,
        py: Python<'_>,
        dim: isize,
        keepdim: bool,
    ) -> PyResult<(Self, Self)> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.max_with_indices(dim, keepdim))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=Some(Axes::Axis(-1)), keepdim=false), text_signature="($self, dim=-1, keepdim=False)")]
    fn median(&self, py: Python<'_>, dim: Option<Axes>, keepdim: bool) -> PyResult<Self> {
        let axes = dim.unwrap_or_else(|| Axes::all(self.inner.rank()));
        py.detach(|| self.inner.median_dims(axes.dims(), keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(dim=Some(Axes::Axis(-1)), keepdim=false), text_signature="($self, dim=-1, keepdim=False)")]
    fn median_with_indices(
        &self,
        py: Python<'_>,
        dim: Option<Axes>,
        keepdim: bool,
    ) -> PyResult<(Self, Self)> {
        let axes = dim.unwrap_or_else(|| Axes::all(self.inner.rank()));
        py.detach(|| self.inner.median_with_indices_dims(axes.dims(), keepdim))
            .map(pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(q, dim=Some(Axes::Axis(-1)), keepdim=false), text_signature="($self, q, dim=-1, keepdim=False)")]
    fn quantile(&self, py: Python<'_>, q: f64, dim: Option<Axes>, keepdim: bool) -> PyResult<Self> {
        let axes = dim.unwrap_or_else(|| Axes::all(self.inner.rank()));
        py.detach(|| self.inner.quantile_dims(q, axes.dims(), keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(p, dim=Some(Axes::Axis(-1)), keepdim=false), text_signature="($self, p, dim=-1, keepdim=False)")]
    fn percentile(
        &self,
        py: Python<'_>,
        p: f64,
        dim: Option<Axes>,
        keepdim: bool,
    ) -> PyResult<Self> {
        let axes = dim.unwrap_or_else(|| Axes::all(self.inner.rank()));
        py.detach(|| self.inner.percentile_dims(p, axes.dims(), keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Ignore NaNs and split derivatives equally among minima. All-NaN
    /// lanes return NaN with zero derivative. Empty lanes raise an error.
    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn nan_min(&self, py: Python<'_>, dim: isize, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.nan_min(dim, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Ignore NaNs and split derivatives equally among maxima. All-NaN
    /// lanes return NaN with zero derivative. Empty lanes raise an error.
    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn nan_max(&self, py: Python<'_>, dim: isize, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.nan_max(dim, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Sum non-NaN inputs. Empty and all-NaN lanes return zero with zero derivative.
    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn nan_sum(&self, py: Python<'_>, dim: isize, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.nan_sum(dim, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    /// Average non-NaN inputs. Empty and all-NaN floating lanes return NaN
    /// with zero derivative.
    #[pyo3(signature=(dim=-1, keepdim=false))]
    fn nan_mean(&self, py: Python<'_>, dim: isize, keepdim: bool) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.nan_mean(dim, keepdim))
            .map(Self::from)
            .map_err(input_error)
    }
}
