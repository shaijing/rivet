use rivet_core::{
    ConvOptions, GridPadding, GridSampleOptions, Pool2dOptions, ResizeMode, ResizeOptions,
    SpatialLayout,
};

use crate::tensor::*;

#[derive(FromPyObject)]
pub(super) enum Pair {
    One(usize),
    Both([usize; 2]),
}

impl Pair {
    pub(super) fn values(self) -> [usize; 2] {
        match self {
            Self::One(v) => [v; 2],
            Self::Both(v) => v,
        }
    }
}

pub(super) fn parse_layout(name: &str, signal: bool) -> PyResult<SpatialLayout> {
    match (name, signal) {
        ("channels_first", _) | ("chw" | "nchw", false) | ("cw" | "ncw", true) => {
            Ok(SpatialLayout::ChannelsFirst)
        }
        ("channels_last", _) | ("hwc" | "nhwc", false) | ("wc" | "nwc", true) => {
            Ok(SpatialLayout::ChannelsLast)
        }
        _ => Err(PyValueError::new_err(format!(
            "invalid spatial layout {name:?}"
        ))),
    }
}

pub(super) fn parse_mode(name: &str, signal: bool) -> PyResult<ResizeMode> {
    match (name, signal) {
        ("nearest", _) => Ok(ResizeMode::Nearest),
        ("nearest-exact", _) => Ok(ResizeMode::NearestExact),
        ("linear", true) | ("bilinear", false) => Ok(ResizeMode::Linear),
        _ => Err(PyValueError::new_err(format!(
            "invalid sampling mode {name:?}"
        ))),
    }
}

fn spatial_error(error: Error) -> PyErr {
    match error {
        Error::InvalidRank { .. }
        | Error::ShapeMismatchBinary { .. }
        | Error::DTypeMismatch { .. }
        | Error::InvalidUnfold { .. }
        | Error::UnsupportedDTypeForOp { .. } => PyValueError::new_err(error.to_string()),
        _ => input_error(error),
    }
}

#[pymethods]
impl PyTensor {
    #[pyo3(signature=(kernel_size,stride=None,padding=Pair::One(0),*,count_include_pad=true,layout="nchw"))]
    #[allow(clippy::too_many_arguments)]
    fn avg_pool2d(
        &self,
        py: Python<'_>,
        kernel_size: Pair,
        stride: Option<Pair>,
        padding: Pair,
        count_include_pad: bool,
        layout: &str,
    ) -> PyResult<Self> {
        let kernel_size = kernel_size.values();
        let options = Pool2dOptions {
            kernel_size,
            stride: stride.map(Pair::values).unwrap_or(kernel_size),
            padding: padding.values(),
            layout: parse_layout(layout, false)?,
        };
        py.detach(|| self.inner.avg_pool2d(options, count_include_pad))
            .map(Self::from)
            .map_err(spatial_error)
    }
    #[pyo3(signature=(kernel_size,stride=None,padding=Pair::One(0),*,layout="nchw"))]
    fn max_pool2d(
        &self,
        py: Python<'_>,
        kernel_size: Pair,
        stride: Option<Pair>,
        padding: Pair,
        layout: &str,
    ) -> PyResult<Self> {
        let kernel_size = kernel_size.values();
        let options = Pool2dOptions {
            kernel_size,
            stride: stride.map(Pair::values).unwrap_or(kernel_size),
            padding: padding.values(),
            layout: parse_layout(layout, false)?,
        };
        py.detach(|| self.inner.max_pool2d(options))
            .map(Self::from)
            .map_err(spatial_error)
    }
    #[pyo3(signature=(output_size,*,layout="nchw"))]
    fn adaptive_avg_pool2d(
        &self,
        py: Python<'_>,
        output_size: Pair,
        layout: &str,
    ) -> PyResult<Self> {
        let layout = parse_layout(layout, false)?;
        py.detach(|| self.inner.adaptive_avg_pool2d(output_size.values(), layout))
            .map(Self::from)
            .map_err(spatial_error)
    }
    #[pyo3(signature=(output_size,*,layout="nchw"))]
    fn adaptive_max_pool2d(
        &self,
        py: Python<'_>,
        output_size: Pair,
        layout: &str,
    ) -> PyResult<Self> {
        let layout = parse_layout(layout, false)?;
        py.detach(|| self.inner.adaptive_max_pool2d(output_size.values(), layout))
            .map(Self::from)
            .map_err(spatial_error)
    }
    #[pyo3(signature=(size,*,mode="nearest",align_corners=false,antialias=false,layout="ncw"))]
    fn interpolate1d(
        &self,
        py: Python<'_>,
        size: usize,
        mode: &str,
        align_corners: bool,
        antialias: bool,
        layout: &str,
    ) -> PyResult<Self> {
        let options = ResizeOptions {
            mode: parse_mode(mode, true)?,
            align_corners,
            antialias,
            layout: parse_layout(layout, true)?,
        };
        py.detach(|| self.inner.interpolate1d(size, options))
            .map(Self::from)
            .map_err(spatial_error)
    }
    #[pyo3(signature=(size,*,mode="nearest",align_corners=false,antialias=false,layout="nchw"))]
    fn interpolate2d(
        &self,
        py: Python<'_>,
        size: Pair,
        mode: &str,
        align_corners: bool,
        antialias: bool,
        layout: &str,
    ) -> PyResult<Self> {
        let options = ResizeOptions {
            mode: parse_mode(mode, false)?,
            align_corners,
            antialias,
            layout: parse_layout(layout, false)?,
        };
        py.detach(|| self.inner.interpolate2d(size.values(), options))
            .map(Self::from)
            .map_err(spatial_error)
    }
    #[pyo3(signature=(size,*,layout="ncw"))]
    fn upsample_nearest1d(&self, py: Python<'_>, size: usize, layout: &str) -> PyResult<Self> {
        let layout = parse_layout(layout, true)?;
        py.detach(|| self.inner.upsample_nearest1d(size, layout))
            .map(Self::from)
            .map_err(spatial_error)
    }
    #[pyo3(signature=(size,*,layout="nchw"))]
    fn upsample_nearest2d(&self, py: Python<'_>, size: Pair, layout: &str) -> PyResult<Self> {
        let layout = parse_layout(layout, false)?;
        py.detach(|| self.inner.upsample_nearest2d(size.values(), layout))
            .map(Self::from)
            .map_err(spatial_error)
    }
    #[pyo3(signature=(size,*,align_corners=false,layout="nchw"))]
    fn upsample_bilinear2d(
        &self,
        py: Python<'_>,
        size: Pair,
        align_corners: bool,
        layout: &str,
    ) -> PyResult<Self> {
        let layout = parse_layout(layout, false)?;
        py.detach(|| {
            self.inner
                .upsample_bilinear2d(size.values(), align_corners, layout)
        })
        .map(Self::from)
        .map_err(spatial_error)
    }
    #[pyo3(signature=(grid,*,mode="bilinear",padding_mode="zeros",align_corners=false,layout="nchw"))]
    fn grid_sample_2d(
        &self,
        py: Python<'_>,
        grid: &PyTensor,
        mode: &str,
        padding_mode: &str,
        align_corners: bool,
        layout: &str,
    ) -> PyResult<Self> {
        let padding = match padding_mode {
            "zeros" => GridPadding::Zeros,
            "border" => GridPadding::Border,
            "reflection" => GridPadding::Reflection,
            _ => {
                return Err(PyValueError::new_err(
                    "padding_mode must be zeros, border or reflection",
                ));
            }
        };
        let options = GridSampleOptions {
            mode: parse_mode(mode, false)?,
            padding,
            align_corners,
            layout: parse_layout(layout, false)?,
        };
        py.detach(|| self.inner.grid_sample_2d(&grid.inner, options))
            .map(Self::from)
            .map_err(spatial_error)
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(weight,bias=None,*,stride=1,padding=0,dilation=1,groups=1,layout="ncw"))]
    fn conv1d(
        &self,
        py: Python<'_>,
        weight: &PyTensor,
        bias: Option<&PyTensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
        layout: &str,
    ) -> PyResult<Self> {
        let options = ConvOptions {
            stride: [stride],
            padding: [padding],
            dilation: [dilation],
            groups,
            layout: parse_layout(layout, true)?,
            ..Default::default()
        };
        py.detach(|| {
            self.inner
                .conv1d(&weight.inner, bias.map(|b| &b.inner), options)
        })
        .map(Self::from)
        .map_err(spatial_error)
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(weight,bias=None,*,stride=Pair::One(1),padding=Pair::One(0),dilation=Pair::One(1),groups=1,layout="nchw"))]
    fn conv2d(
        &self,
        py: Python<'_>,
        weight: &PyTensor,
        bias: Option<&PyTensor>,
        stride: Pair,
        padding: Pair,
        dilation: Pair,
        groups: usize,
        layout: &str,
    ) -> PyResult<Self> {
        let options = ConvOptions {
            stride: stride.values(),
            padding: padding.values(),
            dilation: dilation.values(),
            groups,
            layout: parse_layout(layout, false)?,
            ..Default::default()
        };
        py.detach(|| {
            self.inner
                .conv2d(&weight.inner, bias.map(|b| &b.inner), options)
        })
        .map(Self::from)
        .map_err(spatial_error)
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(weight,bias=None,*,stride=1,padding=0,dilation=1,output_padding=0,groups=1,layout="ncw"))]
    fn conv_transpose1d(
        &self,
        py: Python<'_>,
        weight: &PyTensor,
        bias: Option<&PyTensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
        output_padding: usize,
        groups: usize,
        layout: &str,
    ) -> PyResult<Self> {
        let options = ConvOptions {
            stride: [stride],
            padding: [padding],
            dilation: [dilation],
            output_padding: [output_padding],
            groups,
            layout: parse_layout(layout, true)?,
        };
        py.detach(|| {
            self.inner
                .conv_transpose1d(&weight.inner, bias.map(|b| &b.inner), options)
        })
        .map(Self::from)
        .map_err(spatial_error)
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(weight,bias=None,*,stride=Pair::One(1),padding=Pair::One(0),dilation=Pair::One(1),output_padding=Pair::One(0),groups=1,layout="nchw"))]
    fn conv_transpose2d(
        &self,
        py: Python<'_>,
        weight: &PyTensor,
        bias: Option<&PyTensor>,
        stride: Pair,
        padding: Pair,
        dilation: Pair,
        output_padding: Pair,
        groups: usize,
        layout: &str,
    ) -> PyResult<Self> {
        let options = ConvOptions {
            stride: stride.values(),
            padding: padding.values(),
            dilation: dilation.values(),
            output_padding: output_padding.values(),
            groups,
            layout: parse_layout(layout, false)?,
        };
        py.detach(|| {
            self.inner
                .conv_transpose2d(&weight.inner, bias.map(|b| &b.inner), options)
        })
        .map(Self::from)
        .map_err(spatial_error)
    }
    #[pyo3(signature=(dim,output_size,step))]
    fn fold(&self, py: Python<'_>, dim: isize, output_size: usize, step: usize) -> PyResult<Self> {
        let dim = axis(&self.inner, dim)?;
        py.detach(|| self.inner.fold(dim, output_size, step))
            .map(Self::from)
            .map_err(spatial_error)
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(output_size,kernel_size,*,stride=Pair::One(1),padding=Pair::One(0),dilation=Pair::One(1),layout="nchw"))]
    fn fold2d(
        &self,
        py: Python<'_>,
        output_size: Pair,
        kernel_size: Pair,
        stride: Pair,
        padding: Pair,
        dilation: Pair,
        layout: &str,
    ) -> PyResult<Self> {
        let options = ConvOptions {
            stride: stride.values(),
            padding: padding.values(),
            dilation: dilation.values(),
            layout: parse_layout(layout, false)?,
            ..Default::default()
        };
        py.detach(|| {
            self.inner
                .fold2d(output_size.values(), kernel_size.values(), options)
        })
        .map(Self::from)
        .map_err(spatial_error)
    }
}
