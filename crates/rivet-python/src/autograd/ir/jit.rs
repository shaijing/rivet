//! Signature specialization and native calls for structured Python arguments.
//! Cached programs own their codecs and constants, never the dynamic inputs.
use super::{
    Argument, PyExpr, PyProgram, PyTensor, PyTensorSpec, Tree, argument, failure, trace_program,
};
use pyo3::{
    class::{PyTraverseError, PyVisit},
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyBytes, PyFloat, PyInt, PyString, PyTuple},
};
use rivet_core::{
    Tensor,
    autograd::{CompiledProgram, TensorSpec},
};
use std::{
    collections::HashMap,
    mem::DropGuard,
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread::{self, ThreadId},
};

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDonationBuffer>()?;
    m.add_class::<PyCompiledProgram>()?;
    m.add_class::<PyJit>()
}

#[pymethods]
impl PyProgram {
    /// Compile this validated program to native host code.
    fn compile(&self, py: Python<'_>) -> PyResult<PyCompiledProgram> {
        Ok(PyCompiledProgram {
            inner: py.detach(|| self.inner.compile()).map_err(failure)?,
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        })
    }
}

/// A single-use offer of a Tensor to CompiledProgram.run_donated.
/// Keep no other references to the original Tensor for zero-copy reuse.
/// Existing aliases remain valid and force a fresh output allocation.
#[pyclass(name = "DonationBuffer", module = "rivet.autograd", frozen)]
struct PyDonationBuffer(Mutex<Option<Tensor>>);

#[pymethods]
impl PyDonationBuffer {
    #[new]
    fn new(tensor: &PyTensor) -> Self {
        Self(Mutex::new(Some(tensor.inner.clone())))
    }
    #[getter]
    fn consumed(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).is_none()
    }
}

enum DonationArgument {
    Input(Tensor),
    Donor(Py<PyDonationBuffer>),
}

fn donation_argument(value: &Bound<'_, PyAny>) -> PyResult<DonationArgument> {
    if let Ok(donor) = value.cast::<PyDonationBuffer>() {
        Ok(DonationArgument::Donor(donor.clone().unbind()))
    } else {
        Ok(DonationArgument::Input(
            value.cast::<PyTensor>()?.get().inner.clone(),
        ))
    }
}

/// Native executable with a fixed signature and reusable derivative plans.
#[pyclass(name = "CompiledProgram", module = "rivet.autograd", frozen)]
pub(super) struct PyCompiledProgram {
    pub(super) inner: CompiledProgram,
    pub(super) input: Tree,
    pub(super) output: Tree,
}

impl PyCompiledProgram {
    fn evaluate(&self, py: Python<'_>, args: Vec<Argument>) -> PyResult<Py<PyAny>> {
        if let Some(anchor) = args.iter().find_map(|arg| match arg {
            Argument::Symbol(x) => Some(x),
            Argument::Array(_) => None,
        }) {
            // An enclosing trace needs the operations themselves. Inline the
            // optimized IR, preserving the caller's expression identities.
            let inputs = args
                .iter()
                .map(|arg| match arg {
                    Argument::Symbol(x) => Ok(x.clone()),
                    Argument::Array(t) => anchor.constant(t),
                })
                .collect::<rivet_core::Result<Vec<_>>>()
                .map_err(failure)?;
            let mut values = self
                .inner
                .program()
                .replay(&inputs)
                .map_err(failure)?
                .into_iter();
            return self.output.map(py, true, &mut || {
                Ok(Py::new(
                    py,
                    PyExpr {
                        inner: values.next().expect("one expression per output"),
                    },
                )?
                .into_any())
            });
        }
        let inputs = args
            .into_iter()
            .map(|arg| match arg {
                Argument::Array(t) => t,
                Argument::Symbol(_) => unreachable!("symbolic replay handled above"),
            })
            .collect::<Vec<_>>();
        let ys = py.detach(|| self.inner.run(&inputs)).map_err(failure)?;
        self.output.rebuild(py, &mut ys.into_iter())
    }
}

#[pymethods]
impl PyCompiledProgram {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.input.traverse(&visit)?;
        self.output.traverse(&visit)
    }

    #[pyo3(signature=(*args))]
    fn __call__(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let mut leaves = Vec::with_capacity(self.inner.program().inputs().len());
        self.input.arguments(args.as_any(), &mut leaves, argument)?;
        self.evaluate(py, leaves)
    }

    /// Supply one DonationBuffer leaf in the usual input tree. Returns
    /// (outputs, reused). A valid single offer is consumed before execution,
    /// including when input signature checks or execution fail.
    #[pyo3(signature=(*args))]
    fn run_donated(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<(Py<PyAny>, bool)> {
        let mut leaves = Vec::with_capacity(self.inner.program().inputs().len());
        self.input
            .arguments(args.as_any(), &mut leaves, donation_argument)?;
        let mut donor = None;
        let mut inputs = Vec::with_capacity(leaves.len());
        for leaf in leaves {
            match leaf {
                DonationArgument::Input(t) => inputs.push(t),
                DonationArgument::Donor(buffer) if donor.is_none() => {
                    donor = Some((inputs.len(), buffer))
                }
                DonationArgument::Donor(_) => {
                    return Err(PyValueError::new_err("expected exactly one DonationBuffer"));
                }
            }
        }
        let (slot, buffer) =
            donor.ok_or_else(|| PyValueError::new_err("expected exactly one DonationBuffer"))?;
        let value = buffer
            .get()
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("DonationBuffer already consumed"))?;
        inputs.insert(slot, value);
        let (values, reused) = py
            .detach(move || self.inner.run_donated(inputs, slot))
            .map_err(failure)?;
        Ok((self.output.rebuild(py, &mut values.into_iter())?, reused))
    }

    #[getter]
    fn program(&self, py: Python<'_>) -> PyProgram {
        PyProgram {
            inner: self.inner.program().clone(),
            input: self.input.copy(py, true),
            output: self.output.copy(py, true),
        }
    }

    #[getter]
    fn source(&self) -> &str {
        self.inner.source()
    }

    #[getter]
    fn loop_count(&self) -> usize {
        self.inner.loop_count()
    }

    #[getter]
    fn scratch_bytes(&self) -> usize {
        self.inner.scratch_bytes()
    }

    /// Return a relocatable object for this host's native ABI.
    fn export_object<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py.detach(|| self.inner.export_object()).map_err(failure)?;
        Ok(PyBytes::new(py, &bytes))
    }
}

// Equality must preserve all observable static information. In particular,
// bool, int, float and signed zeros can select different Python branches.
// Rust-owned keys require no Python comparison or hashing under a cache lock.
#[derive(PartialEq, Eq, Hash)]
enum Key {
    Tensor,
    None,
    Bool(bool),
    Integer(String),
    Primitive(rivet_core::autograd::PrimitiveId),
    Random(rivet_core::RandomKey),
    Float(u64),
    Text(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Key>),
    List(Vec<Key>),
    Dict(bool, Vec<(String, Key)>),
    Custom([usize; 3], Box<Key>, Vec<Key>),
}

impl Key {
    fn metadata(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(id) = value.cast_exact::<super::PyPrimitiveId>() {
            return Ok(Self::Primitive(id.get().0.clone()));
        }
        if let Ok(key) = value.cast_exact::<crate::random::PyRandomKey>() {
            return Ok(Self::Random(key.get().0));
        }
        if value.is_none() {
            return Ok(Self::None);
        }
        if value.is_exact_instance_of::<PyBool>() {
            return Ok(Self::Bool(value.extract()?));
        }
        if value.is_exact_instance_of::<PyInt>() {
            // Hexadecimal preserves arbitrary-precision integers without
            // invoking Python's decimal digit limit.
            return Ok(Self::Integer(
                value.call_method1("__format__", ("x",))?.extract()?,
            ));
        }
        if let Ok(v) = value.cast_exact::<PyFloat>() {
            return Ok(Self::Float(v.value().to_bits()));
        }
        if value.is_exact_instance_of::<PyString>() {
            return Ok(Self::Text(value.extract()?));
        }
        if let Ok(v) = value.cast_exact::<PyBytes>() {
            return Ok(Self::Bytes(v.as_bytes().to_vec()));
        }
        let items = value.cast_exact::<PyTuple>()?;
        Ok(Self::Tuple(
            items
                .iter()
                .map(|v| Self::metadata(&v))
                .collect::<PyResult<_>>()?,
        ))
    }

    fn tree(py: Python<'_>, tree: &Tree) -> PyResult<Self> {
        let children = |items: &[Tree]| {
            items
                .iter()
                .map(|v| Self::tree(py, v))
                .collect::<PyResult<Vec<_>>>()
        };
        Ok(match tree {
            Tree::Tensor => Self::Tensor,
            Tree::Static(v) => Self::metadata(v.bind(py))?,
            Tree::List(items) => Self::List(children(items)?),
            Tree::Tuple(items) => Self::Tuple(children(items)?),
            Tree::Dict { ordered, items } => Self::Dict(
                *ordered,
                items
                    .iter()
                    .map(|(k, v)| Ok((k.clone(), Self::tree(py, v)?)))
                    .collect::<PyResult<_>>()?,
            ),
            Tree::Custom(node) => Self::Custom(
                node.key.identity(),
                Box::new(Self::metadata(node.metadata.bind(py))?),
                children(&node.children)?,
            ),
        })
    }
}

#[derive(PartialEq, Eq, Hash)]
struct Signature {
    tree: Key,
    specs: Vec<TensorSpec>,
}

enum Entry {
    Compiling(ThreadId),
    Ready(Py<PyCompiledProgram>),
}

type Cache = HashMap<Arc<Signature>, Entry>;

/// Trace and compile one executable per argument tree, static values and
/// tensor signature. Each specialization can be used from multiple threads.
#[pyclass(name = "Jit", module = "rivet.autograd", frozen)]
struct PyJit {
    f: Py<PyAny>,
    static_argnums: Vec<usize>,
    cache: Mutex<Cache>,
    changed: Condvar,
}

fn immutable(tree: &Tree) -> bool {
    match tree {
        Tree::Static(_) => true,
        Tree::Tuple(children) => children.iter().all(immutable),
        _ => false,
    }
}

impl PyJit {
    fn lock(&self) -> MutexGuard<'_, Cache> {
        self.cache.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn resolve(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        lower: bool,
    ) -> PyResult<(Py<PyCompiledProgram>, Vec<Argument>)> {
        let mut values = Vec::new();
        let mut specs = Vec::new();
        // One flatten per invocation, including registered Python containers.
        // Reuse this exact signature to build the trace on a cache miss.
        let input = Tree::parse_with(args.as_any(), &mut specs, &mut Vec::new(), true, &mut |v| {
            if let Ok(t) = v.cast::<PyTensor>() {
                let x = &t.get().inner;
                if !lower {
                    values.push(Argument::Array(x.clone()));
                }
                return Ok(Some(TensorSpec::of(x)));
            }
            if let Ok(e) = v.cast::<PyExpr>() {
                let x = &e.get().inner;
                if !lower {
                    values.push(Argument::Symbol(x.clone()));
                }
                return Ok(Some(x.spec().clone()));
            }
            if lower && let Ok(s) = v.cast::<PyTensorSpec>() {
                return Ok(Some(s.get().inner.clone()));
            }
            Ok(None)
        })?;
        let Tree::Tuple(fields) = &input else {
            unreachable!("positional parameters")
        };
        for &index in &self.static_argnums {
            let field = fields
                .get(index)
                .ok_or_else(|| PyValueError::new_err("static_argnums position out of range"))?;
            if !immutable(field) {
                return Err(PyTypeError::new_err(
                    "static_argnums requires immutable scalar configuration or tuples without Tensor leaves",
                ));
            }
        }
        let signature = Signature {
            tree: Key::tree(py, &input)?,
            specs,
        };
        let owner = thread::current().id();
        loop {
            let mut cache = self.lock();
            match cache.get(&signature) {
                Some(Entry::Ready(compiled)) => return Ok((compiled.clone_ref(py), values)),
                Some(Entry::Compiling(id)) if *id == owner => {
                    drop(cache);
                    return Err(PyRuntimeError::new_err(
                        "recursive jit tracing of the same signature",
                    ));
                }
                Some(Entry::Compiling(_)) => {
                    drop(cache);
                    // A compiler thread needs the interpreter for callbacks
                    // and publication. Drop the wait guard before reattaching.
                    py.detach(|| {
                        let mut cache = self.lock();
                        while matches!(cache.get(&signature), Some(Entry::Compiling(_))) {
                            cache = self.changed.wait(cache).unwrap_or_else(|e| e.into_inner());
                        }
                    });
                }
                None => {
                    let key = Arc::new(signature);
                    cache.insert(key.clone(), Entry::Compiling(owner));
                    drop(cache);
                    return self
                        .compile(py, key, input)
                        .map(|compiled| (compiled, values));
                }
            }
        }
    }

    fn compile(
        &self,
        py: Python<'_>,
        key: Arc<Signature>,
        input: Tree,
    ) -> PyResult<Py<PyCompiledProgram>> {
        // Arc identity distinguishes a pending build from a newer one for
        // the same signature after clear_cache. Wake all waiters on failure,
        // including when a callback raises or Rust unwinds.
        let _cleanup = DropGuard::new((), |_| {
            let mut cache = self.lock();
            if matches!(cache.get_key_value(&key), Some((k, Entry::Compiling(_))) if Arc::ptr_eq(k, &key))
            {
                cache.remove(&key);
            }
            self.changed.notify_all();
        });
        let program = trace_program(py, self.f.bind(py), input, &key.specs)?;
        let compiled = Py::new(py, program.compile(py)?)?;
        let mut cache = self.lock();
        if matches!(cache.get_key_value(&key), Some((k, _)) if Arc::ptr_eq(k, &key)) {
            cache.insert(key.clone(), Entry::Ready(compiled.clone_ref(py)));
        }
        Ok(compiled)
    }
}

#[pymethods]
impl PyJit {
    #[new]
    #[pyo3(signature=(f, static_argnums=Vec::new()))]
    fn new(py: Python<'_>, f: Py<PyAny>, mut static_argnums: Vec<usize>) -> PyResult<Self> {
        if !f.bind(py).is_callable() {
            return Err(PyTypeError::new_err("jit requires a callable"));
        }
        static_argnums.sort_unstable();
        if static_argnums.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(PyValueError::new_err("duplicate static_argnums position"));
        }
        Ok(Self {
            f,
            static_argnums,
            cache: Mutex::new(HashMap::new()),
            changed: Condvar::new(),
        })
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.f)?;
        for entry in self.lock().values() {
            if let Entry::Ready(value) = entry {
                visit.call(value)?;
            }
        }
        Ok(())
    }

    #[pyo3(signature=(*args))]
    fn __call__(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let (compiled, values) = self.resolve(py, args, false)?;
        compiled.get().evaluate(py, values)
    }

    /// Compile for concrete arguments or abstract TensorSpec leaves.
    #[pyo3(signature=(*args))]
    fn lower(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyCompiledProgram>> {
        Ok(self.resolve(py, args, true)?.0)
    }

    #[getter]
    fn cache_size(&self) -> usize {
        self.lock()
            .values()
            .filter(|entry| matches!(entry, Entry::Ready(_)))
            .count()
    }

    fn clear_cache(&self) {
        let old = std::mem::take(&mut *self.lock());
        self.changed.notify_all();
        // Releasing Python references may run finalizers that re-enter jit.
        drop(old);
    }
}
