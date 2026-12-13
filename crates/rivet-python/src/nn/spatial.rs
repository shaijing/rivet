use pyo3::{exceptions::PyValueError, prelude::*};
use rivet_nn::SpatialLayout;

pub(super) fn size<const D: usize>(value: &Bound<'_, PyAny>) -> PyResult<[usize; D]> {
    if let Ok(scalar) = value.extract::<usize>() {
        return Ok([scalar; D]);
    }
    value.extract::<[usize; D]>().map_err(|_| {
        PyValueError::new_err(format!(
            "expected a nonnegative integer or a sequence of {D} nonnegative integers"
        ))
    })
}

pub(super) fn size_or<const D: usize>(
    value: Option<&Bound<'_, PyAny>>,
    default: [usize; D],
) -> PyResult<[usize; D]> {
    value.map(size).unwrap_or(Ok(default))
}

pub(super) fn layout(channels_last: bool) -> SpatialLayout {
    if channels_last {
        SpatialLayout::ChannelsLast
    } else {
        SpatialLayout::ChannelsFirst
    }
}
