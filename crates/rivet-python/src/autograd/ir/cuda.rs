//! CUDA calls accept only explicit device leaves. Keep the original PyTree
//! codecs without retaining the Python tracing callback.
use super::{PyProgram, Tree, failure};
use crate::cuda::{PyCudaDevice, PyCudaTensor};
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyTuple,
};
use rivet_core::{
    CudaTensor,
    autograd::{CudaLinearMap, CudaLinearizedProgram, CudaProgram},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Executable>()?;
    m.add_class::<Offer>()?;
    m.add_class::<Mesh>()?;
    m.add_class::<MeshProgram>()?;
    m.add_class::<Pair>()?;
    m.add_class::<Map>()
}
fn leaf(v: &Bound<'_, PyAny>) -> PyResult<CudaTensor> {
    Ok(v.cast::<PyCudaTensor>()?.get().inner.clone())
}
fn rebuild(
    py: Python<'_>,
    tree: &Tree,
    values: Vec<CudaTensor>,
    primal: bool,
) -> PyResult<Py<PyAny>> {
    let mut values = values.into_iter();
    let out = tree.map(py, primal, &mut || {
        let v = values
            .next()
            .ok_or_else(|| PyValueError::new_err("missing CUDA result"))?;
        Ok(Py::new(py, PyCudaTensor::from(v))?.into_any())
    })?;
    if values.len() != 0 {
        return Err(PyValueError::new_err("unexpected CUDA result"));
    }
    Ok(out)
}
#[pyclass(name = "CudaProgram", module = "rivet.autograd", frozen)]
pub(super) struct Executable {
    pub(super) inner: CudaProgram,
    pub(super) input: Tree,
    pub(super) output: Tree,
}
#[pyclass(name = "CudaLinearizedProgram", module = "rivet.autograd", frozen)]
struct Pair {
    inner: CudaLinearizedProgram,
    input: Tree,
    output: Tree,
}
#[pyclass(name = "CudaLinearMap", module = "rivet.autograd", frozen)]
struct Map {
    inner: CudaLinearMap,
    input: Tree,
    output: Tree,
    positional: bool,
}

#[pymethods]
impl PyProgram {
    fn compile_cuda(&self, py: Python<'_>, device: &PyCudaDevice) -> PyResult<Executable> {
        let inner = py
            .detach(|| self.inner.compile_cuda(&device.inner))
            .map_err(failure)?;
        Ok(Executable {
            inner,
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        })
    }
    #[pyo3(signature=(device,*,policy=None))]
    fn linearize_cuda(
        &self,
        py: Python<'_>,
        device: &PyCudaDevice,
        policy: Option<&super::residual::PyPolicy>,
    ) -> PyResult<Pair> {
        let policy = super::residual::policy(policy);
        let inner = py
            .detach(|| self.inner.linearize_cuda_with_policy(&device.inner, policy))
            .map_err(failure)?;
        Ok(Pair {
            inner,
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        })
    }
}
#[pymethods]
impl Executable {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)
    }
    #[getter]
    fn device(&self) -> PyCudaDevice {
        self.inner.device().clone().into()
    }
    #[getter]
    fn kernel_count(&self) -> usize {
        self.inner.kernel_count()
    }
    #[getter]
    fn program(&self, py: Python<'_>) -> PyProgram {
        PyProgram {
            inner: self.inner.program().clone(),
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        }
    }
    #[pyo3(signature=(*args))]
    fn __call__(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let mut values = vec![];
        self.input.arguments(args.as_any(), &mut values, leaf)?;
        let result = py.detach(|| self.inner.run(&values)).map_err(failure)?;
        rebuild(py, &self.output, result, true)
    }
}
#[pymethods]
impl Pair {
    #[getter]
    fn residual_schema(&self) -> super::residual::PySchema {
        super::residual::PySchema(self.inner.residual_schema().clone())
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)
    }
    #[pyo3(signature=(*args,remat=false))]
    fn __call__(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        remat: bool,
    ) -> PyResult<(Py<PyAny>, Map)> {
        let mut values = vec![];
        self.input.arguments(args.as_any(), &mut values, leaf)?;
        let (result, inner) = py
            .detach(|| self.inner.run(&values, remat))
            .map_err(failure)?;
        Ok((
            rebuild(py, &self.output, result, true)?,
            Map {
                inner,
                input: self.input.copy(py, false),
                output: self.output.copy(py, false),
                positional: true,
            },
        ))
    }
}
#[pymethods]
impl Map {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)
    }
    #[getter]
    fn captured_bytes(&self) -> usize {
        self.inner.captured_bytes()
    }
    #[getter]
    fn rematerializes(&self) -> bool {
        self.inner.rematerializes()
    }
    fn transpose(&self, py: Python<'_>) -> Self {
        Self {
            inner: self.inner.transpose(),
            input: self.output.copy(py, false),
            output: self.input.copy(py, false),
            positional: !self.positional,
        }
    }
    #[pyo3(signature=(*args))]
    fn __call__(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.apply(py, args)
    }
    #[pyo3(signature=(*args))]
    fn apply(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let mut values = vec![];
        if self.positional {
            self.input.seeds_with(args.as_any(), &mut values, leaf)?;
        } else {
            if args.len() != 1 {
                return Err(PyTypeError::new_err("expected one CUDA cotangent tree"));
            }
            self.input
                .seeds_with(&args.get_item(0)?, &mut values, leaf)?;
        }
        let result = py.detach(|| self.inner.apply(&values)).map_err(failure)?;
        rebuild(py, &self.output, result, false)
    }
}

use rivet_core::autograd::{CudaMesh, CudaMeshProgram};

fn ranks(items: Vec<Py<PyCudaTensor>>) -> Vec<CudaTensor> {
    items.into_iter().map(|x| x.get().inner.clone()).collect()
}
fn tensors(values: Vec<CudaTensor>) -> Vec<PyCudaTensor> {
    values.into_iter().map(Into::into).collect()
}

#[pyclass(name = "CudaMesh", module = "rivet.autograd", frozen)]
struct Mesh(CudaMesh);
#[pyclass(name = "CudaMeshProgram", module = "rivet.autograd", frozen)]
struct MeshProgram {
    inner: CudaMeshProgram,
    input: Tree,
    output: Tree,
}

#[pymethods]
impl Mesh {
    #[new]
    fn new(devices: Vec<Py<PyCudaDevice>>) -> PyResult<Self> {
        let members = devices
            .into_iter()
            .map(|d| d.get().inner.clone())
            .collect::<Vec<_>>();
        CudaMesh::new(&members).map(Self).map_err(failure)
    }
    #[getter]
    fn devices(&self) -> Vec<PyCudaDevice> {
        self.0.devices().iter().cloned().map(Into::into).collect()
    }
    fn compile(&self, py: Python<'_>, program: &PyProgram) -> PyResult<MeshProgram> {
        let inner = py
            .detach(|| self.0.compile(&program.inner))
            .map_err(failure)?;
        Ok(MeshProgram {
            inner,
            input: program.input.copy(py, true),
            output: program.output.copy(py, true),
        })
    }
    fn replicate(&self, py: Python<'_>, x: &PyCudaTensor) -> PyResult<Vec<PyCudaTensor>> {
        py.detach(|| self.0.replicate(&x.inner))
            .map(tensors)
            .map_err(failure)
    }
    #[pyo3(signature=(x,dim=0))]
    fn shard(&self, py: Python<'_>, x: &PyCudaTensor, dim: isize) -> PyResult<Vec<PyCudaTensor>> {
        py.detach(|| self.0.shard(&x.inner, dim))
            .map(tensors)
            .map_err(failure)
    }
    #[pyo3(signature=(xs,dim=0))]
    fn gather(
        &self,
        py: Python<'_>,
        xs: Vec<Py<PyCudaTensor>>,
        dim: isize,
    ) -> PyResult<PyCudaTensor> {
        let xs = ranks(xs);
        py.detach(|| self.0.gather(&xs, dim))
            .map(Into::into)
            .map_err(failure)
    }
    fn sum(&self, py: Python<'_>, xs: Vec<Py<PyCudaTensor>>) -> PyResult<PyCudaTensor> {
        let xs = ranks(xs);
        py.detach(|| self.0.sum(&xs))
            .map(Into::into)
            .map_err(failure)
    }
    fn all_reduce_sum(
        &self,
        py: Python<'_>,
        xs: Vec<Py<PyCudaTensor>>,
    ) -> PyResult<Vec<PyCudaTensor>> {
        let xs = ranks(xs);
        py.detach(|| self.0.all_reduce_sum(&xs))
            .map(tensors)
            .map_err(failure)
    }
    #[pyo3(signature=(xs,dim=0))]
    fn all_gather(
        &self,
        py: Python<'_>,
        xs: Vec<Py<PyCudaTensor>>,
        dim: isize,
    ) -> PyResult<Vec<PyCudaTensor>> {
        let xs = ranks(xs);
        py.detach(|| self.0.all_gather(&xs, dim))
            .map(tensors)
            .map_err(failure)
    }
    #[pyo3(signature=(xs,dim=0))]
    fn reduce_scatter_sum(
        &self,
        py: Python<'_>,
        xs: Vec<Py<PyCudaTensor>>,
        dim: isize,
    ) -> PyResult<Vec<PyCudaTensor>> {
        let xs = ranks(xs);
        py.detach(|| self.0.reduce_scatter_sum(&xs, dim))
            .map(tensors)
            .map_err(failure)
    }
}

#[pymethods]
impl MeshProgram {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)
    }
    fn __call__(&self, py: Python<'_>, args: Vec<Py<PyTuple>>) -> PyResult<Vec<Py<PyAny>>> {
        let mut inputs = vec![];
        for rank in args {
            let mut values = vec![];
            self.input
                .arguments(rank.bind(py).as_any(), &mut values, leaf)?;
            inputs.push(values);
        }
        let outputs = py.detach(|| self.inner.run(&inputs)).map_err(failure)?;
        outputs
            .into_iter()
            .map(|xs| rebuild(py, &self.output, xs, true))
            .collect()
    }
}

#[pyclass(name = "CudaDonationBuffer", module = "rivet.autograd", frozen)]
struct Offer(std::sync::Mutex<Option<CudaTensor>>);

#[pymethods]
impl Offer {
    #[new]
    fn new(x: &PyCudaTensor) -> Self {
        Self(std::sync::Mutex::new(Some(x.inner.clone())))
    }
    #[getter]
    fn consumed(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).is_none()
    }
}

enum Argument {
    Offered(Py<Offer>),
    Input(CudaTensor),
}

#[pymethods]
impl Executable {
    #[pyo3(signature=(*args))]
    fn run_donated(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<(Py<PyAny>, bool)> {
        let mut args_list = vec![];
        self.input.arguments(args.as_any(), &mut args_list, |x| {
            if let Ok(t) = x.cast::<Offer>() {
                Ok(Argument::Offered(t.clone().unbind()))
            } else {
                Ok(Argument::Input(leaf(x)?))
            }
        })?;
        let mut values = vec![];
        let mut donor = None;
        for arg in args_list {
            match arg {
                Argument::Input(v) => values.push(v),
                Argument::Offered(t) if donor.is_none() => donor = Some((values.len(), t)),
                _ => return Err(PyValueError::new_err("expected exactly one CUDA donation")),
            }
        }
        let (index, offer) =
            donor.ok_or_else(|| PyValueError::new_err("expected exactly one CUDA donation"))?;
        let x = offer
            .get()
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or_else(|| PyValueError::new_err("CUDA donation was consumed"))?;
        values.insert(index, x);
        let (outputs, reused) = py
            .detach(|| self.inner.run_donated(values, index))
            .map_err(failure)?;
        Ok((rebuild(py, &self.output, outputs, true)?, reused))
    }
}
