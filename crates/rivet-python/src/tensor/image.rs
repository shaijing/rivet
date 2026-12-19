use rivet_vision::{
    sample::ImageAxisOrder,
    transforms::{FlipDirection, NormalizeConfig, tensor},
};

use crate::tensor::*;

fn order(layout: &str, rank: usize) -> PyResult<ImageAxisOrder> {
    match (layout.to_ascii_lowercase().as_str(), rank) {
        ("hwc", _) | ("nhwc", 4) => Ok(ImageAxisOrder::Hwc),
        ("chw", _) | ("nchw", 4) => Ok(ImageAxisOrder::Chw),
        _ => Err(PyValueError::new_err(
            "expected hwc or chw (nhwc or nchw for a batch)",
        )),
    }
}

#[pymethods]
impl PyTensor {
    /// Draw a random [height, width] crop and return the advanced RNG state.
    #[pyo3(signature=(state,size,*,padding=0,layout="hwc"))]
    fn image_random_crop(
        &self,
        py: Python<'_>,
        state: &Self,
        size: [usize; 2],
        padding: usize,
        layout: &str,
    ) -> PyResult<(Self, Self)> {
        let layout = order(layout, self.inner.rank())?;
        py.detach(|| tensor::random_crop(&self.inner, &state.inner, size, padding, layout))
            .map(sampling::pair)
            .map_err(input_error)
    }

    /// Draw a horizontal flip decision and return the advanced RNG state.
    #[pyo3(signature=(state,probability=0.5,*,layout="hwc"))]
    fn image_random_horizontal_flip(
        &self,
        py: Python<'_>,
        state: &Self,
        probability: f64,
        layout: &str,
    ) -> PyResult<(Self, Self)> {
        let layout = order(layout, self.inner.rank())?;
        py.detach(|| tensor::random_horizontal_flip(&self.inner, &state.inner, probability, layout))
            .map(sampling::pair)
            .map_err(input_error)
    }

    #[pyo3(signature=(origins, size, *, padding=0, layout="hwc"))]
    fn image_crop(
        &self,
        py: Python<'_>,
        origins: &Self,
        size: [usize; 2],
        padding: usize,
        layout: &str,
    ) -> PyResult<Self> {
        let layout = order(layout, self.inner.rank())?;
        py.detach(|| tensor::crop(&self.inner, &origins.inner, size, padding, layout))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(direction="horizontal", *, mask=None, layout="hwc"))]
    fn image_flip(
        &self,
        py: Python<'_>,
        direction: &str,
        mask: Option<&Self>,
        layout: &str,
    ) -> PyResult<Self> {
        let direction = match direction {
            "horizontal" => FlipDirection::Horizontal,
            "vertical" => FlipDirection::Vertical,
            _ => return Err(PyValueError::new_err("expected horizontal or vertical")),
        };
        let layout = order(layout, self.inner.rank())?;
        py.detach(|| tensor::flip(&self.inner, direction, mask.map(|m| &m.inner), layout))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(mean, std, *, layout="hwc"))]
    fn image_normalize(
        &self,
        py: Python<'_>,
        mean: Vec<f32>,
        std: Vec<f32>,
        layout: &str,
    ) -> PyResult<Self> {
        let layout = order(layout, self.inner.rank())?;
        let config = NormalizeConfig::new(mean, std);
        py.detach(|| tensor::normalize(&self.inner, &config, layout))
            .map(Self::from)
            .map_err(input_error)
    }

    #[pyo3(signature=(*, layout="hwc"))]
    fn image_to_tensor(&self, py: Python<'_>, layout: &str) -> PyResult<Self> {
        let layout = order(layout, self.inner.rank())?;
        py.detach(|| tensor::to_tensor(&self.inner, layout))
            .map(Self::from)
            .map_err(input_error)
    }

    fn image_layout(&self, py: Python<'_>, source: &str, target: &str) -> PyResult<Self> {
        let from = order(source, self.inner.rank())?;
        let to = order(target, self.inner.rank())?;
        py.detach(|| tensor::layout(&self.inner, from, to))
            .map(Self::from)
            .map_err(input_error)
    }
}
