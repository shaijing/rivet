//! The Rust cache contains only executables. Reattach each caller's tree
//! signature after lookup, even when another trace built the specialization.
use super::{Tree, failure, frozen::PyFrozenProgram, jit::PyCompiledProgram};
#[cfg(feature = "nvidia-cuda")]
use crate::cuda::PyCudaDevice;
use pyo3::{exceptions::PyValueError, prelude::*};
use rivet_core::ir::{
    BackendExecutable, BackendRegistry, BackendTarget, CompilerBackend, FrozenProgram,
};
use std::sync::Arc;

fn target(device: Option<&Bound<'_, PyAny>>) -> PyResult<BackendTarget> {
    let Some(device) = device else {
        return Ok(BackendTarget::Cpu);
    };
    #[cfg(feature = "nvidia-cuda")]
    {
        Ok(BackendTarget::Cuda(
            device.cast::<PyCudaDevice>()?.get().inner.clone(),
        ))
    }
    #[cfg(not(feature = "nvidia-cuda"))]
    {
        let _ = device;
        Err(PyValueError::new_err("CUDA feature disabled"))
    }
}

#[pymethods]
impl PyFrozenProgram {
    fn pliron_ir(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.inner.pliron_ir()).map_err(failure)
    }
    #[getter]
    fn fingerprint(&self) -> PyResult<u64> {
        self.inner.fingerprint().map_err(failure)
    }
    fn compile(&self, py: Python<'_>) -> PyResult<PyCompiledProgram> {
        Ok(PyCompiledProgram {
            inner: py.detach(|| self.inner.compile()).map_err(failure)?,
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        })
    }
    #[cfg(feature = "nvidia-cuda")]
    fn compile_cuda(
        &self,
        py: Python<'_>,
        device: &PyCudaDevice,
    ) -> PyResult<super::cuda::Executable> {
        Ok(super::cuda::Executable {
            inner: py
                .detach(|| self.inner.compile_cuda(&device.inner))
                .map_err(failure)?,
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        })
    }
}

struct Plugin {
    version: u64,
    compiler: Py<PyAny>,
}
impl Plugin {
    fn call(
        &self,
        method: &str,
        p: &FrozenProgram,
        target: &BackendTarget,
    ) -> rivet_core::Result<Option<BackendExecutable>> {
        Python::attach(|py| -> PyResult<_> {
            let device = match target {
                BackendTarget::Cpu => py.None(),
                #[cfg(feature = "nvidia-cuda")]
                BackendTarget::Cuda(d) => Py::new(py, PyCudaDevice::from(d.clone()))?.into_any(),
            };
            let flat = |n| Tree::Tuple((0..n).map(|_| Tree::Tensor).collect());
            let frozen = PyFrozenProgram {
                inner: p.clone(),
                input: flat(p.inputs().len()),
                output: flat(p.output_specs().len()),
            };
            let result = self
                .compiler
                .bind(py)
                .call_method1(method, (frozen, device))?;
            if method == "check" {
                if !result.is_none() {
                    return Err(PyValueError::new_err(
                        "backend check must return None or raise",
                    ));
                }
                return Ok(None);
            }
            if let Ok(q) = result.cast::<PyFrozenProgram>() {
                return Ok(Some(BackendExecutable::Interpreter(q.get().inner.clone())));
            }
            if let Ok(q) = result.cast::<PyCompiledProgram>() {
                return Ok(Some(BackendExecutable::Native(q.get().inner.clone())));
            }
            #[cfg(feature = "nvidia-cuda")]
            if let Ok(q) = result.cast::<super::cuda::Executable>() {
                return Ok(Some(BackendExecutable::Cuda(q.get().inner.clone())));
            }
            Err(PyValueError::new_err(
                "backend must return a Rivet executable",
            ))
        })
        .map_err(|e| rivet_core::Error::Compilation(e.to_string()))
    }
}
impl CompilerBackend for Plugin {
    fn version(&self) -> u64 {
        self.version
    }
    fn check(&self, p: &FrozenProgram, target: &BackendTarget) -> rivet_core::Result<()> {
        self.call("check", p, target).map(|_| ())
    }
    fn compile(
        &self,
        p: &FrozenProgram,
        target: &BackendTarget,
    ) -> rivet_core::Result<BackendExecutable> {
        self.call("compile", p, target)?
            .ok_or_else(|| rivet_core::Error::Compilation("missing executable".into()))
    }
}

#[pyclass(name = "BackendRegistry", module = "rivet.autograd")]
pub(super) struct Registry(pub(super) BackendRegistry, Vec<Arc<Plugin>>);
#[pymethods]
impl Registry {
    #[new]
    #[pyo3(signature=(capacity=32))]
    fn new(capacity: usize) -> Self {
        Self(BackendRegistry::new(capacity), vec![])
    }
    fn register(
        &mut self,
        py: Python<'_>,
        name: &str,
        compiler: Py<PyAny>,
        version: u64,
    ) -> PyResult<()> {
        for method in ["check", "compile"] {
            if !compiler.bind(py).getattr(method)?.is_callable() {
                return Err(PyValueError::new_err("expected callable check and compile"));
            }
        }
        let plugin = Arc::new(Plugin { compiler, version });
        self.0.register(name, plugin.clone()).map_err(failure)?;
        self.1.push(plugin);
        Ok(())
    }
    fn __traverse__(
        &self,
        visit: pyo3::class::PyVisit<'_>,
    ) -> Result<(), pyo3::class::PyTraverseError> {
        for plugin in &self.1 {
            visit.call(&plugin.compiler)?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.0 = BackendRegistry::default();
        self.1.clear();
    }
    #[pyo3(signature=(program,device=None))]
    fn capabilities(
        &self,
        py: Python<'_>,
        program: &PyFrozenProgram,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<std::collections::BTreeMap<String, Option<String>>> {
        let target = target(device)?;
        Ok(py.detach(|| self.0.capabilities(&program.inner, &target)))
    }
    fn register_alias(&mut self, name: &str, source: &str) -> PyResult<()> {
        self.0.register_alias(name, source).map_err(failure)
    }
    #[getter]
    fn names(&self) -> Vec<String> {
        self.0.names()
    }
    #[getter]
    fn cache_size(&self) -> usize {
        self.0.cache_size()
    }
    fn clear_cache(&self, py: Python<'_>) {
        py.detach(|| self.0.clear_cache())
    }
    #[pyo3(signature=(name,program,device=None))]
    fn check(
        &self,
        py: Python<'_>,
        name: &str,
        program: &PyFrozenProgram,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let target = target(device)?;
        py.detach(|| self.0.check(name, &program.inner, &target))
            .map_err(failure)
    }
    #[pyo3(signature=(name,program,device=None))]
    fn compile(
        &self,
        py: Python<'_>,
        name: &str,
        program: &PyFrozenProgram,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let target = target(device)?;
        let exe = py
            .detach(|| self.0.compile(name, &program.inner, &target))
            .map_err(failure)?;
        let input = program.input.copy(py, true);
        let output = program.output.copy(py, true);
        Ok(match exe {
            BackendExecutable::Native(inner) => Py::new(
                py,
                PyCompiledProgram {
                    inner,
                    input,
                    output,
                },
            )?
            .into_any(),
            BackendExecutable::Interpreter(inner) => Py::new(
                py,
                PyFrozenProgram {
                    inner,
                    input,
                    output,
                },
            )?
            .into_any(),
            #[cfg(feature = "nvidia-cuda")]
            BackendExecutable::Cuda(inner) => Py::new(
                py,
                super::cuda::Executable {
                    inner,
                    input,
                    output,
                },
            )?
            .into_any(),
        })
    }
}

#[pymethods]
impl Registry {
    fn register_lowering(
        &mut self,
        py: Python<'_>,
        name: &str,
        definition: &super::registry::PyDefinition,
        program: &super::PyProgram,
    ) -> PyResult<()> {
        py.detach(|| {
            self.0
                .register_lowering(name, &definition.inner, &program.inner)
        })
        .map_err(failure)
    }
    fn lower(
        &self,
        py: Python<'_>,
        name: &str,
        definition: &super::registry::PyDefinition,
    ) -> PyResult<PyFrozenProgram> {
        let inner = py
            .detach(|| self.0.lower(name, &definition.inner))
            .map_err(failure)?;
        let tree = definition.program.get();
        Ok(PyFrozenProgram {
            inner,
            input: tree.input.copy(py, true),
            output: tree.output.copy(py, true),
        })
    }
    #[pyo3(signature=(name,definition,device=None))]
    fn compile_primitive(
        &self,
        py: Python<'_>,
        name: &str,
        definition: &super::registry::PyDefinition,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.compile(py, name, &self.lower(py, name, definition)?, device)
    }
}
