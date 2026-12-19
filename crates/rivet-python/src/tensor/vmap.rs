use pyo3::{exceptions::PyTypeError, prelude::*, types::PyTuple};

use rivet_core::{VmapAxes, VmapOptions, vmap_with_options};

use crate::tensor::ad::{Callback, unpack};

#[derive(FromPyObject)]
enum Axes {
    One(Option<isize>),
    Each(Vec<Option<isize>>),
}

impl From<Axes> for VmapAxes {
    fn from(axes: Axes) -> Self {
        match axes {
            Axes::One(axis) => Self::All(axis),
            Axes::Each(axes) => Self::Each(axes),
        }
    }
}

#[pyclass(module = "rivet", frozen)]
struct Vmap {
    f: Py<PyAny>,
    options: VmapOptions,
}

#[pymethods]
impl Vmap {
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        visit.call(&self.f)
    }

    #[pyo3(signature=(*inputs))]
    fn __call__(&self, inputs: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let py = inputs.py();
        let (_, xs) = unpack(inputs.as_any())?;
        let mut cb = Callback::new(self.f.bind(py));
        let result = vmap_with_options(|args| cb.call(args), &xs, &self.options);
        let ys = cb.finish(result)?;
        cb.output.pack(py, ys)
    }
}

/// Vectorize f over positional Tensor arguments. Each axis may be a signed
/// integer or None (shared), specified once or per input/output. Supply
/// axis_size when all inputs are shared. Mapped outputs require an axis.
#[pyfunction]
#[pyo3(signature=(f, in_axes=Axes::One(Some(0)), out_axes=Axes::One(Some(0)), *, axis_size=None),
       text_signature="(f, in_axes=0, out_axes=0, *, axis_size=None)")]
fn vmap(
    f: &Bound<'_, PyAny>,
    in_axes: Axes,
    out_axes: Axes,
    axis_size: Option<usize>,
) -> PyResult<Vmap> {
    if !f.is_callable() {
        return Err(PyTypeError::new_err("vmap expects a callable"));
    }
    Ok(Vmap {
        f: f.clone().unbind(),
        options: VmapOptions {
            in_axes: in_axes.into(),
            out_axes: out_axes.into(),
            axis_size,
        },
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Vmap>()?;
    m.add_function(wrap_pyfunction!(vmap, m)?)
}
