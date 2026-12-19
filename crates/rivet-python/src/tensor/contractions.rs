use crate::tensor::*;

fn axes(arg: &Bound<'_, PyAny>) -> PyResult<Vec<isize>> {
    arg.extract::<isize>()
        .map(|x| vec![x])
        .or_else(|_| arg.extract())
}

fn features(input: &Tensor, arg: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<usize>> {
    match arg {
        None => Ok(input.dims().last().copied().into_iter().collect()),
        Some(arg) => arg
            .extract::<usize>()
            .map(|x| vec![x])
            .or_else(|_| arg.extract()),
    }
}

#[pymethods]
impl PyTensor {
    #[pyo3(signature=(other,axes=None))]
    fn tensordot(
        &self,
        py: Python<'_>,
        other: &Self,
        axes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if let Some(arg) = axes
            && arg.extract::<isize>().is_err()
        {
            let pair = arg.extract::<Vec<Bound<'_, PyAny>>>()?;
            let [left, right] = pair.as_slice() else {
                return Err(PyValueError::new_err(
                    "expected an axis count or a pair of axis lists",
                ));
            };
            let left = self::axes(left)?;
            let right = self::axes(right)?;
            py.detach(|| self.inner.tensordot(&other.inner, &left, &right))
        } else {
            let count = axes
                .map(|arg| arg.extract::<usize>())
                .transpose()?
                .unwrap_or(2);
            py.detach(|| self.inner.tensordot_axes(&other.inner, count))
        }
        .map(Self::from)
        .map_err(input_error)
    }

    #[staticmethod]
    fn einsum(py: Python<'_>, equation: &str, operands: Vec<PyRef<'_, Self>>) -> PyResult<Self> {
        let refs = operands.iter().map(|x| &x.inner).collect::<Vec<_>>();
        py.detach(|| Tensor::einsum(equation, &refs))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(normalized_shape=None,weight=None,bias=None,eps=1e-5))]
    fn layer_norm(
        &self,
        py: Python<'_>,
        normalized_shape: Option<&Bound<'_, PyAny>>,
        weight: Option<&Self>,
        bias: Option<&Self>,
        eps: f64,
    ) -> PyResult<Self> {
        let shape = features(&self.inner, normalized_shape)?;
        py.detach(|| {
            self.inner.layer_norm(
                &shape,
                weight.map(|x| &x.inner),
                bias.map(|x| &x.inner),
                eps,
            )
        })
        .map(Self::from)
        .map_err(input_error)
    }

    #[pyo3(signature=(normalized_shape=None,weight=None,eps=1e-5))]
    fn rms_norm(
        &self,
        py: Python<'_>,
        normalized_shape: Option<&Bound<'_, PyAny>>,
        weight: Option<&Self>,
        eps: f64,
    ) -> PyResult<Self> {
        let shape = features(&self.inner, normalized_shape)?;
        py.detach(|| self.inner.rms_norm(&shape, weight.map(|x| &x.inner), eps))
            .map(Self::from)
            .map_err(input_error)
    }
}
