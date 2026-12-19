use pyo3::IntoPyObjectExt;

use rivet_core::PaddingSide;

use crate::tensor::*;

pub(super) fn side(name: &str) -> PyResult<PaddingSide> {
    match name {
        "left" => Ok(PaddingSide::Left),
        "right" => Ok(PaddingSide::Right),
        _ => Err(PyValueError::new_err(
            "padding_side must be 'left' or 'right'",
        )),
    }
}

#[pymethods]
impl PyTensor {
    #[staticmethod]
    #[pyo3(signature=(tensors,padding_value=None,*,padding_side="right",return_lengths=false))]
    fn pad_sequence(
        py: Python<'_>,
        tensors: Vec<PyRef<'_, Self>>,
        padding_value: Option<&Bound<'_, PyAny>>,
        padding_side: &str,
        return_lengths: bool,
    ) -> PyResult<Py<PyAny>> {
        let padding = side(padding_side)?;
        let inputs = tensors.iter().map(|x| &x.inner).collect::<Vec<_>>();
        let first = inputs
            .first()
            .ok_or_else(|| PyValueError::new_err("cannot pad an empty tensor list"))?;
        let zero = 0i32.into_bound_py_any(py)?;
        let fill = padding_value.unwrap_or(&zero);
        let (batch, lengths) = with_scalar!(first.dtype(), fill, |v| py
            .detach(|| Tensor::pad_sequence(&inputs, v, padding)))
        .map_err(input_error)?;
        if return_lengths {
            (Self::from(batch), Self::from(lengths)).into_py_any(py)
        } else {
            Self::from(batch).into_py_any(py)
        }
    }

    #[pyo3(signature=(max_len=None, *, padding_side="right"))]
    fn lengths_to_mask(
        &self,
        py: Python<'_>,
        max_len: Option<usize>,
        padding_side: &str,
    ) -> PyResult<Self> {
        let padding = side(padding_side)?;
        py.detach(|| self.inner.lengths_to_mask(max_len, padding))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(mask,dim=None,*,keepdim=false))]
    fn masked_sum(
        &self,
        py: Python<'_>,
        mask: &Self,
        dim: Option<&Bound<'_, PyAny>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        let axes = dim
            .map(|d| reductions::reduction_axes(&self.inner, Some(d)))
            .transpose()?;
        py.detach(|| self.inner.masked_sum(&mask.inner, axes.as_deref(), keepdim))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(mask,dim=None,*,keepdim=false))]
    fn masked_mean(
        &self,
        py: Python<'_>,
        mask: &Self,
        dim: Option<&Bound<'_, PyAny>>,
        keepdim: bool,
    ) -> PyResult<Self> {
        let axes = dim
            .map(|d| reductions::reduction_axes(&self.inner, Some(d)))
            .transpose()?;
        py.detach(|| {
            self.inner
                .masked_mean(&mask.inner, axes.as_deref(), keepdim)
        })
        .map(Self::from)
        .map_err(input_error)
    }
}
