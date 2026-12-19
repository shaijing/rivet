use half::f16;
use numpy::{PY_ARRAY_API, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, dtype, npyffi};
use pyo3::{exceptions::PyValueError, prelude::*};

use rivet_core::{DType, Device, Tensor};

use crate::error::to_py_err;

pub(crate) fn tensor_from_numpy(value: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    tensor_from_numpy_on(value, Device::Cpu)
}
pub(crate) fn tensor_from_numpy_on(value: &Bound<'_, PyAny>, device: Device) -> PyResult<Tensor> {
    macro_rules! read {
        ($ty:ty) => {
            if let Ok(array) = value.cast::<PyArrayDyn<$ty>>() {
                let read = array.readonly();
                let view = read.as_array();
                return Tensor::from_exact_iter(view.iter().copied(), view.shape(), &device)
                    .map_err(to_py_err);
            }
        };
    }
    if value.is_instance_of::<PyArrayDyn<bool>>() {
        // Read the raw bytes, never a Rust bool reference. NumPy allows
        // noncanonical nonzero bytes in boolean arrays.
        let bytes = value
            .call_method1("view", ("uint8",))?
            .cast_into::<PyArrayDyn<u8>>()?;
        let read = bytes.readonly();
        let view = read.as_array();
        return Tensor::from_exact_iter(
            view.iter().map(|&v| u8::from(v != 0)),
            view.shape(),
            &device,
        )
        .map_err(to_py_err);
    }
    read!(u8);
    read!(u32);
    read!(i16);
    read!(i32);
    read!(f32);
    read!(i64);
    read!(f64);
    read!(half::f16);
    if value
        .getattr("dtype")
        .and_then(|dtype| dtype.getattr("name"))
        .and_then(|name| name.extract::<String>())
        .is_ok_and(|name| name == "bfloat16")
    {
        read!(half::bf16);
    }
    Err(PyValueError::new_err(
        "expected a NumPy array with a Rivet-supported numeric dtype",
    ))
}

#[pyclass]
struct TensorArrayOwner {
    _tensor: Tensor,
}

/// Export a CPU tensor as a read-only NumPy view.
///
/// The returned array borrows the tensor's allocation and keeps the tensor
/// alive through its base object. Unsupported devices or dtypes are reported
/// instead of silently allocating a copy; this is the current zero-copy
/// boundary for the Python API.
pub(crate) fn tensor_to_numpy(py: Python<'_>, tensor: Tensor) -> PyResult<Py<PyAny>> {
    tensor_array(py, tensor, false)
}

pub(crate) fn tensor_cpu_slice(py: Python<'_>, tensor: Tensor) -> PyResult<Py<PyAny>> {
    tensor_array(py, tensor, true)
}

fn tensor_array(py: Python<'_>, tensor: Tensor, physical: bool) -> PyResult<Py<PyAny>> {
    let mut view = tensor.cpu_view().map_err(to_py_err)?;
    let flat_shape;
    if physical {
        // NumPy selects its scalar type at runtime. Verify the typed PJRT
        // borrow before exposing the complete allocation as one flat view.
        use half::bf16;
        let len;
        macro_rules! length {
            ($($ty:ident: $kind:ident),+ $(,)?) => {
                len = match view.dtype {
                    $(DType::$kind => tensor.cpu_slice::<$ty>().map_err(to_py_err)?.len()),+
                };
            };
        }
        rivet_core::for_each_dtype!(@list length);
        flat_shape = [len];
        view.dims = &flat_shape;
        view.strides = &[1];
        view.byte_offset = 0;
        view.elements = len;
    }
    let invalid_layout = || PyValueError::new_err("tensor layout cannot be represented by NumPy");
    let rank = i32::try_from(view.dims.len()).map_err(|_| invalid_layout())?;
    let item_size = view.dtype.size_in_bytes();
    // NumPy checks the byte product of nonzero dimensions even for empty
    // arrays. Check before converting unsigned metadata to npy_intp.
    let mut shape = Vec::with_capacity(view.dims.len());
    let mut strides = Vec::with_capacity(view.strides.len());
    let mut bytes = item_size;
    for (&dim, &stride) in view.dims.iter().zip(view.strides) {
        bytes = bytes.checked_mul(dim.max(1)).ok_or_else(invalid_layout)?;
        if bytes > isize::MAX as usize {
            return Err(invalid_layout());
        }
        shape.push(dim as isize);
        let stride = stride.checked_mul(item_size).ok_or_else(invalid_layout)?;
        strides.push(isize::try_from(stride).map_err(|_| invalid_layout())?);
    }
    let descr = match view.dtype {
        DType::U8 => dtype::<u8>(py),
        DType::U32 => dtype::<u32>(py),
        DType::I16 => dtype::<i16>(py),
        DType::I32 => dtype::<i32>(py),
        DType::I64 => dtype::<i64>(py),
        DType::F16 => dtype::<f16>(py),
        DType::F32 => dtype::<f32>(py),
        DType::F64 => dtype::<f64>(py),
        DType::BF16 => numpy::PyArrayDescr::new(py, "bfloat16").map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "NumPy bfloat16 support is required for a zero-copy BF16 view",
            )
        })?,
    };
    if descr.itemsize() != item_size || descr.has_object() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "incompatible NumPy dtype for tensor storage",
        ));
    }
    // SAFETY: cpu_view validates every nonempty address and gives empty
    // views a zero offset, even for slices past the last storage element.
    let data = unsafe { view.base.add(view.byte_offset) };
    let owner = Py::new(py, TensorArrayOwner { _tensor: tensor })?;
    // Build the read-only array directly. An empty tensor need not have
    // backing storage for traversing its nonzero axes as an ndarray view.
    // SAFETY: NumPy copies both rank-sized metadata arrays and steals the
    // descriptor reference. The owner keeps data alive until attached below.
    let array = unsafe {
        let ptr = PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            npyffi::get_type_object(py, npyffi::NpyTypes::PyArray_Type),
            descr.into_dtype_ptr(),
            rank,
            shape.as_mut_ptr(),
            strides.as_mut_ptr(),
            data.cast_mut().cast(),
            0,
            std::ptr::null_mut(),
        );
        Bound::from_owned_ptr_or_err(py, ptr)?
    };
    // SAFETY: array is a new ndarray with no base. SetBaseObject steals
    // the owner reference, keeping Rivet storage alive for all child views.
    if unsafe { PY_ARRAY_API.PyArray_SetBaseObject(py, array.as_ptr().cast(), owner.into_ptr()) }
        < 0
    {
        return Err(PyErr::fetch(py));
    }
    Ok(array.unbind())
}

#[cfg(test)]
mod tests {
    use numpy::PyUntypedArrayMethods;

    use rivet_core::Device;

    use crate::numpy::*;

    #[test]
    fn numpy_export_keeps_permute_narrow_and_broadcast_zero_copy() {
        Python::initialize();
        Python::attach(|py| {
            let permuted = Tensor::from_vec((0u8..24).collect(), (2, 3, 4), &Device::Cpu)
                .unwrap()
                .permute(&[2, 0, 1])
                .unwrap();
            let array = tensor_to_numpy(py, permuted).unwrap();
            let array = array.bind(py).cast::<PyArrayDyn<u8>>().unwrap();
            assert_eq!(array.shape(), &[4, 2, 3]);
            assert_eq!(array.strides(), &[1, 12, 4]);
            assert_eq!(
                array
                    .readonly()
                    .as_array()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>(),
                vec![
                    0, 4, 8, 12, 16, 20, 1, 5, 9, 13, 17, 21, 2, 6, 10, 14, 18, 22, 3, 7, 11, 15,
                    19, 23
                ]
            );

            let narrow = Tensor::from_vec((0i64..20).collect(), (4, 5), &Device::Cpu)
                .unwrap()
                .narrow(1, 1, 3)
                .unwrap();
            let narrow = tensor_to_numpy(py, narrow).unwrap();
            let narrow = narrow.bind(py).cast::<PyArrayDyn<i64>>().unwrap();
            assert_eq!(narrow.strides(), &[40, 8]);
            assert_eq!(
                narrow
                    .readonly()
                    .as_array()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>(),
                vec![1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18]
            );

            let broadcast = Tensor::from_vec(vec![1f32, 2.0, 3.0], (1, 3), &Device::Cpu)
                .unwrap()
                .broadcast_as((2, 3))
                .unwrap();
            let broadcast = tensor_to_numpy(py, broadcast).unwrap();
            let broadcast = broadcast.bind(py).cast::<PyArrayDyn<f32>>().unwrap();
            assert_eq!(broadcast.strides(), &[0, 4]);
            assert_eq!(
                broadcast
                    .readonly()
                    .as_array()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>(),
                vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
            );
        });
    }

    #[test]
    fn numpy_export_handles_empty_layouts() {
        Python::initialize();
        Python::attach(|py| {
            let empty = Tensor::zeros((0, 3), DType::U8, &Device::Cpu).unwrap();
            let array = tensor_to_numpy(py, empty).unwrap();
            let array = array.bind(py).cast::<PyArrayDyn<u8>>().unwrap();
            assert_eq!(array.shape(), &[0, 3]);
            assert_eq!(array.strides(), &[3, 1]);
        });
    }

    #[test]
    fn numpy_export_supports_float16_without_copying() {
        Python::initialize();
        Python::attach(|py| {
            let tensor = Tensor::from_vec(
                vec![f16::from_f32(1.5), f16::from_f32(2.5)],
                [2],
                &Device::Cpu,
            )
            .unwrap();
            let array = tensor_to_numpy(py, tensor).unwrap();
            let array = array.bind(py).cast::<PyArrayDyn<f16>>().unwrap();
            assert_eq!(
                array
                    .readonly()
                    .as_array()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>(),
                [f16::from_f32(1.5), f16::from_f32(2.5)]
            );
            let flags = array.getattr("flags").unwrap();
            assert!(!flags.getattr("owndata").unwrap().extract::<bool>().unwrap());
            assert!(
                !flags
                    .getattr("writeable")
                    .unwrap()
                    .extract::<bool>()
                    .unwrap()
            );
        });
    }
}
