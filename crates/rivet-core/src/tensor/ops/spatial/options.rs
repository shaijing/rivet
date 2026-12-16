/// Layout of input and output samples. The batch dimension is optional.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SpatialLayout {
    #[default]
    ChannelsFirst,
    ChannelsLast,
}

/// Fixed pooling windows. Padding is symmetric on each axis.
#[derive(Clone, Copy, Debug)]
pub struct Pool2dOptions {
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub layout: SpatialLayout,
}

impl Pool2dOptions {
    /// Use non-overlapping windows and zero padding.
    pub fn new(kernel_size: [usize; 2]) -> Self {
        Self {
            kernel_size,
            stride: kernel_size,
            padding: [0; 2],
            layout: SpatialLayout::default(),
        }
    }
}

/// Nearest selects the lower input index. NearestExact uses pixel centers.
/// Linear uses bilinear interpolation on images.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ResizeMode {
    #[default]
    Nearest,
    NearestExact,
    Linear,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ResizeOptions {
    pub mode: ResizeMode,
    pub align_corners: bool,
    pub antialias: bool,
    pub layout: SpatialLayout,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GridPadding {
    #[default]
    Zeros,
    Border,
    Reflection,
}

#[derive(Clone, Copy, Debug)]
pub struct GridSampleOptions {
    pub mode: ResizeMode,
    pub padding: GridPadding,
    pub align_corners: bool,
    pub layout: SpatialLayout,
}

impl Default for GridSampleOptions {
    fn default() -> Self {
        Self {
            mode: ResizeMode::Linear,
            padding: GridPadding::Zeros,
            align_corners: false,
            layout: SpatialLayout::default(),
        }
    }
}

/// Convolution or image-column folding. `output_padding` extends only
/// the output of transposed convolutions, on the trailing side of each axis.
#[derive(Clone, Copy, Debug)]
pub struct ConvOptions<const D: usize> {
    pub stride: [usize; D],
    pub padding: [usize; D],
    pub dilation: [usize; D],
    pub output_padding: [usize; D],
    pub groups: usize,
    pub layout: SpatialLayout,
}

impl<const D: usize> Default for ConvOptions<D> {
    fn default() -> Self {
        Self {
            stride: [1; D],
            padding: [0; D],
            dilation: [1; D],
            output_padding: [0; D],
            groups: 1,
            layout: SpatialLayout::default(),
        }
    }
}
