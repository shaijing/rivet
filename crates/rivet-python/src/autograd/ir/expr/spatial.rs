use super::*;

#[pymethods]
impl PyExpr {
    #[pyo3(signature=(kernel_size,stride=None,padding=Pair::One(0),count_include_pad=true,layout="nchw"))]
    fn avg_pool2d(
        &self,
        kernel_size: Pair,
        stride: Option<Pair>,
        padding: Pair,
        count_include_pad: bool,
        layout: &str,
    ) -> PyResult<Self> {
        let kernel_size = kernel_size.values();
        let options = rivet_core::Pool2dOptions {
            kernel_size,
            stride: stride.map(Pair::values).unwrap_or(kernel_size),
            padding: padding.values(),
            layout: parse_layout(layout, false)?,
        };
        Self::wrap(self.inner.avg_pool2d(options, count_include_pad))
    }

    #[pyo3(signature=(output_size,layout="nchw"))]
    fn adaptive_avg_pool2d(&self, output_size: Pair, layout: &str) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .adaptive_avg_pool2d(output_size.values(), parse_layout(layout, false)?),
        )
    }

    #[pyo3(signature=(kernel_size,stride=None,padding=Pair::One(0),layout="nchw"))]
    fn max_pool2d(
        &self,
        kernel_size: Pair,
        stride: Option<Pair>,
        padding: Pair,
        layout: &str,
    ) -> PyResult<Self> {
        let kernel_size = kernel_size.values();
        let options = rivet_core::Pool2dOptions {
            kernel_size,
            stride: stride.map(Pair::values).unwrap_or(kernel_size),
            padding: padding.values(),
            layout: parse_layout(layout, false)?,
        };
        Self::wrap(self.inner.max_pool2d(options))
    }

    #[pyo3(signature=(output_size,layout="nchw"))]
    fn adaptive_max_pool2d(&self, output_size: Pair, layout: &str) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .adaptive_max_pool2d(output_size.values(), parse_layout(layout, false)?),
        )
    }

    #[pyo3(signature=(size,mode="nearest",align_corners=false,antialias=false,layout="ncw"))]
    fn interpolate1d(
        &self,
        size: usize,
        mode: &str,
        align_corners: bool,
        antialias: bool,
        layout: &str,
    ) -> PyResult<Self> {
        Self::wrap(self.inner.interpolate1d(
            size,
            rivet_core::ResizeOptions {
                mode: crate::tensor::spatial::parse_mode(mode, true)?,
                align_corners,
                antialias,
                layout: parse_layout(layout, true)?,
            },
        ))
    }

    #[pyo3(signature=(size,layout="ncw"))]
    fn upsample_nearest1d(&self, size: usize, layout: &str) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .upsample_nearest1d(size, parse_layout(layout, true)?),
        )
    }

    #[pyo3(signature=(size,mode="nearest",align_corners=false,antialias=false,layout="nchw"))]
    fn interpolate2d(
        &self,
        size: Pair,
        mode: &str,
        align_corners: bool,
        antialias: bool,
        layout: &str,
    ) -> PyResult<Self> {
        Self::wrap(self.inner.interpolate2d(
            size.values(),
            rivet_core::ResizeOptions {
                mode: crate::tensor::spatial::parse_mode(mode, false)?,
                align_corners,
                antialias,
                layout: parse_layout(layout, false)?,
            },
        ))
    }

    #[pyo3(signature=(size,layout="nchw"))]
    fn upsample_nearest2d(&self, size: Pair, layout: &str) -> PyResult<Self> {
        Self::wrap(
            self.inner
                .upsample_nearest2d(size.values(), parse_layout(layout, false)?),
        )
    }

    #[pyo3(signature=(size,align_corners=false,layout="nchw"))]
    fn upsample_bilinear2d(&self, size: Pair, align_corners: bool, layout: &str) -> PyResult<Self> {
        Self::wrap(self.inner.upsample_bilinear2d(
            size.values(),
            align_corners,
            parse_layout(layout, false)?,
        ))
    }

    fn fold(&self, dim: isize, output_size: usize, step: usize) -> PyResult<Self> {
        Self::wrap(self.inner.fold(self.axis(dim)?, output_size, step))
    }

    #[pyo3(signature=(output_size,kernel_size,stride=Pair::One(1),padding=Pair::One(0),dilation=Pair::One(1),layout="nchw"))]
    #[allow(clippy::too_many_arguments)]
    fn fold2d(
        &self,
        output_size: Pair,
        kernel_size: Pair,
        stride: Pair,
        padding: Pair,
        dilation: Pair,
        layout: &str,
    ) -> PyResult<Self> {
        Self::wrap(self.inner.fold2d(
            output_size.values(),
            kernel_size.values(),
            rivet_core::ConvOptions {
                stride: stride.values(),
                padding: padding.values(),
                dilation: dilation.values(),
                layout: parse_layout(layout, false)?,
                ..Default::default()
            },
        ))
    }

    #[pyo3(signature=(weight,bias=None,stride=1,padding=0,dilation=1,groups=1,layout="ncw"))]
    #[allow(clippy::too_many_arguments)]
    fn conv1d(
        &self,
        weight: &PyExpr,
        bias: Option<&PyExpr>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
        layout: &str,
    ) -> PyResult<Self> {
        Self::wrap(self.inner.conv1d(
            &weight.inner,
            bias.map(|v| &v.inner),
            rivet_core::ConvOptions {
                stride: [stride],
                padding: [padding],
                dilation: [dilation],
                groups,
                layout: parse_layout(layout, true)?,
                ..Default::default()
            },
        ))
    }

    #[pyo3(signature=(weight,bias=None,stride=1,padding=0,dilation=1,output_padding=0,groups=1,layout="ncw"))]
    #[allow(clippy::too_many_arguments)]
    fn conv_transpose1d(
        &self,
        weight: &PyExpr,
        bias: Option<&PyExpr>,
        stride: usize,
        padding: usize,
        dilation: usize,
        output_padding: usize,
        groups: usize,
        layout: &str,
    ) -> PyResult<Self> {
        Self::wrap(self.inner.conv_transpose1d(
            &weight.inner,
            bias.map(|v| &v.inner),
            rivet_core::ConvOptions {
                stride: [stride],
                padding: [padding],
                dilation: [dilation],
                output_padding: [output_padding],
                groups,
                layout: parse_layout(layout, true)?,
            },
        ))
    }

    #[pyo3(signature=(weight,bias=None,stride=Pair::One(1),padding=Pair::One(0),dilation=Pair::One(1),output_padding=Pair::One(0),groups=1,layout="nchw"))]
    #[allow(clippy::too_many_arguments)]
    fn conv_transpose2d(
        &self,
        weight: &PyExpr,
        bias: Option<&PyExpr>,
        stride: Pair,
        padding: Pair,
        dilation: Pair,
        output_padding: Pair,
        groups: usize,
        layout: &str,
    ) -> PyResult<Self> {
        Self::wrap(self.inner.conv_transpose2d(
            &weight.inner,
            bias.map(|v| &v.inner),
            rivet_core::ConvOptions {
                stride: stride.values(),
                padding: padding.values(),
                dilation: dilation.values(),
                output_padding: output_padding.values(),
                groups,
                layout: parse_layout(layout, false)?,
            },
        ))
    }

    #[pyo3(signature=(grid,mode="bilinear",padding_mode="zeros",align_corners=false,layout="nchw"))]
    fn grid_sample_2d(
        &self,
        grid: &PyExpr,
        mode: &str,
        padding_mode: &str,
        align_corners: bool,
        layout: &str,
    ) -> PyResult<Self> {
        use rivet_core::GridPadding;
        let padding = match padding_mode {
            "zeros" => GridPadding::Zeros,
            "border" => GridPadding::Border,
            "reflection" => GridPadding::Reflection,
            _ => return Err(PyValueError::new_err("invalid grid padding")),
        };
        Self::wrap(self.inner.grid_sample_2d(
            &grid.inner,
            rivet_core::GridSampleOptions {
                mode: crate::tensor::spatial::parse_mode(mode, false)?,
                padding,
                align_corners,
                layout: parse_layout(layout, false)?,
            },
        ))
    }
}
