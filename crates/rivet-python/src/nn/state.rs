use rivet_nn::StateDict;

pub(super) fn python_state(
    state: StateDict,
) -> std::collections::BTreeMap<String, crate::tensor::PyTensor> {
    state
        .into_iter()
        .map(|(name, tensor)| (name, tensor.into()))
        .collect()
}

macro_rules! bind_state {
    ($layer:ty) => {
        #[pymethods]
        impl $layer {
            #[getter]
            fn training(&self) -> bool {
                self.0.training()
            }

            #[pyo3(signature = (mode=true))]
            fn train(mut slf: PyRefMut<'_, Self>, mode: bool) -> PyRefMut<'_, Self> {
                slf.0.train(mode);
                slf
            }

            fn eval(mut slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
                slf.0.eval();
                slf
            }

            fn named_parameters(
                &self,
            ) -> std::collections::BTreeMap<String, crate::tensor::PyTensor> {
                $crate::nn::state::python_state(self.0.named_parameters())
            }

            fn named_buffers(&self) -> std::collections::BTreeMap<String, crate::tensor::PyTensor> {
                $crate::nn::state::python_state(self.0.named_buffers())
            }

            fn state_dict(&self) -> std::collections::BTreeMap<String, crate::tensor::PyTensor> {
                $crate::nn::state::python_state(self.0.state_dict())
            }

            #[pyo3(signature = (state, strict=true))]
            fn load_state_dict(
                &mut self,
                py: Python<'_>,
                state: std::collections::BTreeMap<String, Py<crate::tensor::PyTensor>>,
                strict: bool,
            ) -> PyResult<(Vec<String>, Vec<String>)> {
                let state = state
                    .into_iter()
                    .map(|(name, value)| (name, value.borrow(py).inner.clone()))
                    .collect();
                let keys = self
                    .0
                    .load_state_dict(&state, strict)
                    .map_err(|err| match err {
                        rivet_nn::LoadStateError::Tensor(err) => $crate::error::to_py_err(err),
                        err => pyo3::exceptions::PyValueError::new_err(err.to_string()),
                    })?;
                Ok((keys.missing_keys, keys.unexpected_keys))
            }
        }
    };
}

pub(super) use bind_state;
