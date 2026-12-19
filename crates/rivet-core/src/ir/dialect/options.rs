//! Named Pliron fields for structured primitive parameters. Bits preserve
//! scalar dtypes, NaN payloads, signed zero and full-width integer values.

use pliron::{
    attribute::AttributeDict, builtin::attributes::StringAttr, ident, identifier::Identifier,
};

use crate::ir::dialect::{Bits, decode_scalar, invalid, scalar_bits};
use crate::{
    ConvOptions, DType, Device, FftNorm, GridIndexing, GridPadding, GridSampleOptions, MatrixSide,
    OpParams, OpScalar, PadMode, PaddingSide, Pool2dOptions, ResizeMode, ResizeOptions, Result,
    SpatialLayout, StftOptions, TensorIndex,
};

type Words<'a> = std::slice::Iter<'a, u64>;

trait Field: Sized {
    fn write(&self, out: &mut Vec<u64>);
    fn read(input: &mut Words<'_>) -> Result<Self>;
}

fn word(input: &mut Words<'_>) -> Result<u64> {
    input
        .next()
        .copied()
        .ok_or_else(|| invalid("truncated parameter"))
}

macro_rules! integer {
    ($($ty:ty),+) => {$(
        impl Field for $ty {
            fn write(&self, out:&mut Vec<u64>) { out.push(*self as u64); }
            fn read(input:&mut Words<'_>) -> Result<Self> {
                let v = word(input)?;
                if v as Self as u64 != v {return Err(invalid("integer parameter out of range"));}
                Ok(v as Self)
            }
        }
    )+}
}
integer!(usize, isize, i32, i64, u32);

// The exclusive high bound for an i64 draw may be i64::MAX + 1.
impl Field for i128 {
    fn write(&self, out: &mut Vec<u64>) {
        out.extend([*self as u64, (*self >> 64) as u64]);
    }
    fn read(input: &mut Words<'_>) -> Result<Self> {
        Ok(i128::from(word(input)?) | (i128::from(word(input)?) << 64))
    }
}

impl Field for f64 {
    fn write(&self, out: &mut Vec<u64>) {
        out.push(self.to_bits());
    }
    fn read(input: &mut Words<'_>) -> Result<Self> {
        Ok(Self::from_bits(word(input)?))
    }
}

macro_rules! choices {
    ($($ty:ty => [$($v:expr),+]);+ $(;)?) => {$(
        impl Field for $ty {
            fn write(&self,out:&mut Vec<u64>) {
                out.push([$($v),+].iter().position(|x| x==self).expect("known enum variant") as u64);
            }
            fn read(input:&mut Words<'_>) -> Result<Self> {
                [$($v),+].get(usize::read(input)?).copied().ok_or_else(||invalid(concat!("invalid ",stringify!($ty))))
            }
        }
    )+}
}
choices! {
    bool => [false,true];
    DType => [DType::U8,DType::U32,DType::I16,DType::I32,DType::I64,DType::BF16,DType::F16,DType::F32,DType::F64];
    FftNorm => [FftNorm::Backward,FftNorm::Forward,FftNorm::Ortho];
    GridIndexing => [GridIndexing::IJ, GridIndexing::XY];
    GridPadding => [GridPadding::Zeros,GridPadding::Border,GridPadding::Reflection];
    MatrixSide => [MatrixSide::Left,MatrixSide::Right];
    PadMode => [PadMode::Zero,PadMode::Edge,PadMode::Reflect];
    PaddingSide => [PaddingSide::Left,PaddingSide::Right];
    ResizeMode => [ResizeMode::Nearest,ResizeMode::NearestExact,ResizeMode::Linear];
    SpatialLayout => [SpatialLayout::ChannelsFirst,SpatialLayout::ChannelsLast];
}

impl<T: Field> Field for Option<T> {
    fn write(&self, out: &mut Vec<u64>) {
        self.is_some().write(out);
        if let Some(v) = self {
            v.write(out);
        }
    }
    fn read(input: &mut Words<'_>) -> Result<Self> {
        bool::read(input)?.then(|| T::read(input)).transpose()
    }
}
impl<T: Field> Field for Vec<T> {
    fn write(&self, out: &mut Vec<u64>) {
        self.len().write(out);
        for v in self {
            v.write(out);
        }
    }
    fn read(input: &mut Words<'_>) -> Result<Self> {
        let len = usize::read(input)?;
        if len > input.len() {
            return Err(invalid("invalid parameter length"));
        }
        (0..len).map(|_| T::read(input)).collect()
    }
}
impl<T: Field> Field for (T, T) {
    fn write(&self, out: &mut Vec<u64>) {
        self.0.write(out);
        self.1.write(out);
    }
    fn read(input: &mut Words<'_>) -> Result<Self> {
        Ok((T::read(input)?, T::read(input)?))
    }
}
impl<const N: usize> Field for [usize; N] {
    fn write(&self, out: &mut Vec<u64>) {
        for v in self {
            v.write(out);
        }
    }
    fn read(input: &mut Words<'_>) -> Result<Self> {
        let mut data = [0; N];
        for v in &mut data {
            *v = usize::read(input)?;
        }
        Ok(data)
    }
}
impl Field for OpScalar {
    fn write(&self, out: &mut Vec<u64>) {
        self.dtype().write(out);
        out.push(scalar_bits(*self));
    }
    fn read(input: &mut Words<'_>) -> Result<Self> {
        Ok(decode_scalar(DType::read(input)?, word(input)?))
    }
}
impl Field for crate::TriangularOptions {
    fn write(&self, out: &mut Vec<u64>) {
        out.push(self.flags() as u64);
    }
    fn read(input: &mut Words<'_>) -> Result<Self> {
        u8::try_from(word(input)?)
            .ok()
            .and_then(Self::from_flags)
            .ok_or_else(|| invalid("invalid triangular options"))
    }
}
impl Field for Device {
    fn write(&self, out: &mut Vec<u64>) {
        match self {
            Self::Host => out.push(2),
            Self::Cpu => out.push(0),
            Self::Cuda(i) => {
                out.push(1);
                i.write(out);
            }
        }
    }
    fn read(input: &mut Words<'_>) -> Result<Self> {
        match word(input)? {
            2 => Ok(Self::Host),
            0 => Ok(Self::Cpu),
            1 => Ok(Self::Cuda(usize::read(input)?)),
            _ => Err(invalid("unknown or unavailable device")),
        }
    }
}
impl Field for TensorIndex {
    fn write(&self, out: &mut Vec<u64>) {
        match self {
            Self::Index(i) => {
                out.push(0);
                i.write(out);
            }
            Self::Slice { start, stop, step } => {
                out.push(1);
                start.write(out);
                stop.write(out);
                step.write(out);
            }
            Self::Ellipsis => out.push(2),
            Self::NewAxis => out.push(3),
        }
    }
    fn read(input: &mut Words<'_>) -> Result<Self> {
        Ok(match word(input)? {
            0 => Self::Index(isize::read(input)?),
            1 => Self::Slice {
                start: Field::read(input)?,
                stop: Field::read(input)?,
                step: Field::read(input)?,
            },
            2 => Self::Ellipsis,
            3 => Self::NewAxis,
            _ => return Err(invalid("invalid slice index")),
        })
    }
}

macro_rules! structure {
    ($ty:ty, $($field:ident),+) => {
        impl Field for $ty {
            fn write(&self,out:&mut Vec<u64>) {$(self.$field.write(out);)+}
            fn read(input:&mut Words<'_>) -> Result<Self> {Ok(Self{$($field:Field::read(input)?),+})}
        }
    }
}
structure!(Pool2dOptions, kernel_size, stride, padding, layout);
structure!(ResizeOptions, mode, align_corners, antialias, layout);
structure!(GridSampleOptions, mode, padding, align_corners, layout);
structure!(StftOptions, n_fft, hop_length, center, onesided, norm);
structure!(
    ConvOptions<1>,
    stride,
    padding,
    dilation,
    output_padding,
    groups,
    layout
);
structure!(
    ConvOptions<2>,
    stride,
    padding,
    dilation,
    output_padding,
    groups,
    layout
);

fn set(a: &mut AttributeDict, key: &'static str, v: &impl Field) {
    let mut bits = vec![];
    v.write(&mut bits);
    a.set(Identifier::new(key), Bits(bits));
}
fn get<T: Field>(a: &AttributeDict, key: &'static str) -> Result<T> {
    let b = a
        .get::<Bits>(&Identifier::new(key))
        .ok_or_else(|| invalid("missing parameter"))?;
    let mut input = b.0.iter();
    let value = T::read(&mut input)?;
    if input.len() != 0 {
        return Err(invalid("trailing parameter data"));
    }
    Ok(value)
}

// Host callbacks carry the typed options. Encoding the typed fields as
// hexadecimal words also makes exact cache keys for NaNs and signed zeros.
pub(crate) fn pack(p: &OpParams) -> Result<String> {
    use std::fmt::Write;
    let mut words = Vec::new();
    let mut text = write_fields(p, &mut words)?.to_owned();
    for v in words {
        write!(text, "_{v:x}").expect("writing to String");
    }
    Ok(text)
}

pub(crate) fn unpack(text: &str) -> Result<OpParams> {
    let mut fields = text.split('_');
    let tag = fields.next().unwrap_or_default();
    let words = fields
        .map(|v| u64::from_str_radix(v, 16).map_err(|_| invalid("invalid host parameter")))
        .collect::<Result<Vec<_>>>()?;
    let mut input = words.iter();
    let p = read_fields(tag, &mut input)?;
    if input.len() != 0 {
        return Err(invalid("trailing host parameters"));
    }
    Ok(p)
}

fn equation(input: &mut Words<'_>) -> Result<String> {
    let bytes = input
        .map(|&v| u8::try_from(v).map_err(|_| invalid("invalid equation")))
        .collect::<Result<Vec<_>>>()?;
    String::from_utf8(bytes).map_err(|_| invalid("invalid equation"))
}

macro_rules! parameters {
    ($($name:ident { $($field:ident),+ }),+ ; $($single:ident),+ $(,)?) => {
        pub(crate) fn write_fields(p: &OpParams, words: &mut Vec<u64>) -> Result<&'static str> {
            Ok(match p {
                $(OpParams::$name { $($field),+ } => {
                    $($field.write(words);)+
                    stringify!($name)
                },)+
                $(OpParams::$single(v) => { v.write(words); stringify!($single) },)+
                OpParams::None => "None",
                OpParams::Equation(s) => { words.extend(s.bytes().map(u64::from)); "Equation" }
                _ => return Err(invalid("unsupported host kernel parameters")),
            })
        }
        fn read_fields(tag: &str, input: &mut Words<'_>) -> Result<OpParams> {
            Ok(match tag {
                $(stringify!($name) => OpParams::$name { $($field: Field::read(input)?),+ },)+
                $(stringify!($single) => OpParams::$single(Field::read(input)?),)+
                "None" => OpParams::None,
                "Equation" => OpParams::Equation(equation(input)?),
                _ => return Err(invalid("unknown host kernel parameters")),
            })
        }
        pub(super) fn encode(a:&mut AttributeDict,p:&OpParams)->Result<()> {
            let kind=match p {
                $(OpParams::$name{$($field),+}=>{ $(set(a,stringify!($field),$field);)+ stringify!($name) },)+
                $(OpParams::$single(v)=>{set(a,"value",v);stringify!($single)},)+
                OpParams::Equation(s)=>{a.set(ident!("equation"),StringAttr::from(s.as_str()));"Equation"}
                _=>return Err(invalid("unsupported IR parameters")),
            };
            a.set(ident!("params"),StringAttr::from(kind));
            Ok(())
        }
        pub(super) fn decode(a:&AttributeDict,kind:&str)->Result<OpParams> {
            Ok(match kind {
                $(stringify!($name)=>OpParams::$name{$($field:get(a,stringify!($field))?),+},)+
                $(stringify!($single)=>OpParams::$single(get(a,"value")?),)+
                "Equation"=>OpParams::Equation(a.get::<StringAttr>(&ident!("equation")).ok_or_else(||invalid("missing equation"))?.as_str().into()),
                _=>return Err(invalid("unknown IR parameters")),
            })
        }
    }
}
parameters! {
    RngFloat { shape, dtype }, RngInteger { low, high, shape, dtype },
    Multinomial { samples, replacement },
    Affine { mul, add }, Stats { dims, keepdim, correction },
    PadAxis { dim, left, right }, DimsKeep { dims, keepdim }, Triangular { options },
    OneHotAs { num_classes, dim, dtype, ignore_index },
    Pad { padding, mode },
    SliceScatter { dim, start },
    NanToNum { nan, posinf, neginf },
    Close { rtol, atol, equal_nan },
    Sort { dim, descending },
    TopK { k, dim, largest, sorted },
    DimKeep { dim, keepdim },
    Quantile { q, dim, keepdim },
    Percentile { p, dim, keepdim },
    Split { size, dim },
    SplitSizes { sizes, dim },
    MoveDim { source, destination },
    MoveDims { source, destination },
    ScatterNd { add },
    Roll { shift, dim },
    RollDims { shifts, dims },
    BinCount { minlength, max_bins },
    Histogram { bins, range },
    LengthsToMask { max_len, side },
    Diagonal { offset, dim1, dim2 },
    MaxPool { options },
    AvgPool { options, count_include_pad },
    Size2d { size, layout },
    Size1d { size, layout },
    Resize1d { size, options },
    Resize2d { size, options },
    Fold { dim, output_size, step },
    Fold2d { output_size, kernel_size, options },
    VectorNorm { dim, p, keepdim },
    Normalize { dim, p, eps },
    CosineSimilarity { dim, eps },
    Correction { dim, correction },
    Tensordot { left, right },
    Bilinear { size, align_corners, layout },
    Grid { options },
    Conv1d { options },
    Conv2d { options },
    Quantize { axis },
    Dequantize { axis, dtype },
    Fft { dim, n, norm },
    Stft { options },
    Unfold { dim, size, step },
    GetOnDim { dim, index },
    Coefficients { alpha, beta },
    Upper { upper },
    RankUpdate { alpha, beta, upper },
    GramUpdate { transpose, alpha, beta, upper },
    Symmetric { upper, side },
    MatrixCopy { transpose, alpha },
    BatchAddmv { alpha, beta, transpose },
    OneHotFill { num_classes, dim, on_value, off_value, ignore_index },
    Clamp { min, max }, PadConstant { padding, value }, SliceFill { indices, value },
    StackPadded { sample_shape, fill }, PadSequence { fill, side },
    Advanced { indices, array_positions }, MaskedReduction { dims, keepdim },
    FeatureNorm { normalized_shape, eps, bias_only };
    Scalar, Dim, Dims, Offset, Count, Index, Decimals, Power, Transpose, Descending, GridIndexing, Device, Slice, Repeats
}

// Shared encoding for Pliron and serialized triangular options.
pub(super) trait TriangleFlags: Sized {
    fn flags(self) -> u8;
    fn from_flags(bits: u8) -> Option<Self>;
}
impl TriangleFlags for crate::TriangularOptions {
    fn flags(self) -> u8 {
        self.upper as u8
            | (self.unit_diagonal as u8) << 1
            | (self.transpose as u8) << 2
            | ((self.side == MatrixSide::Right) as u8) << 3
    }
    fn from_flags(bits: u8) -> Option<Self> {
        (bits < 16).then_some(Self {
            upper: bits & 1 != 0,
            unit_diagonal: bits & 2 != 0,
            transpose: bits & 4 != 0,
            side: if bits & 8 == 0 {
                MatrixSide::Left
            } else {
                MatrixSide::Right
            },
        })
    }
}
