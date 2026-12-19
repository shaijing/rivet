//! Structured fixtures for direct operations whose operands or results
//! cannot be represented by the homogeneous binary test.

use crate::backend::xla::primitive::*;
use crate::{OpScalar, SpatialLayout};

pub(super) fn verify(id: OpId, device: Device) -> Result<bool> {
    use crate::OpId::*;
    use OpParams as P;
    let x = || Tensor::from_slice(&[4f32, 1., 1., 3.], (2, 2), &device);
    let v = || Tensor::from_slice(&[1f32, 2.], 2, &device);
    let i = || Tensor::from_slice(&[1i64, 0], 2, &device);
    let grid = || Tensor::from_slice(&[1i64, 0, 0, 1], (2, 2), &device);
    let nd = || Tensor::from_slice(&[1i64, 0], (2, 1), &device);
    let mask = || Tensor::from_slice(&[0u8, 1, 2, 0], (2, 2), &device);
    let image = || x()?.reshape((1, 1, 2, 2));
    let seed = || Tensor::rng_state(42, &device);
    let fill = OpScalar::F32(0.);
    let layout = SpatialLayout::ChannelsFirst;
    let (inputs, params) = match id {
        OneHot => (vec![i()?], P::Count(2)),
        OneHotAs => (
            vec![i()?],
            P::OneHotAs {
                num_classes: 2,
                dim: 0,
                dtype: U8,
                ignore_index: None,
            },
        ),
        OneHotFill => (
            vec![i()?],
            P::OneHotFill {
                num_classes: 2,
                dim: 0,
                on_value: OpScalar::F32(1.),
                off_value: fill,
                ignore_index: None,
            },
        ),
        IndexSelect | Take | RepeatInterleaveCounts => (vec![x()?, i()?], P::Dim(0)),
        Flip => (vec![x()?], P::Dims(vec![1])),
        Pad => (
            vec![x()?],
            P::Pad {
                padding: vec![(1, 1)],
                mode: crate::PadMode::Reflect,
            },
        ),
        PadConstant => (
            vec![x()?],
            P::PadConstant {
                padding: vec![(1, 0)],
                value: fill,
            },
        ),
        PadWithSame => (
            vec![x()?],
            P::PadAxis {
                dim: 1,
                left: 1,
                right: 1,
            },
        ),
        DynamicSlice => (vec![x()?, i()?], P::Dims(vec![1, 2])),
        Gather => (vec![x()?, grid()?], P::Dim(0)),
        Scatter | ScatterAdd => (vec![x()?, grid()?, x()?], P::Dim(0)),
        IndexAdd | SelectAssign => (vec![x()?, i()?, x()?], P::Dim(0)),
        Embedding => (vec![x()?, i()?], P::None),
        SliceAssign => (vec![x()?, x()?], P::Slice(vec![])),
        SliceFill => (
            vec![x()?],
            P::SliceFill {
                indices: vec![],
                value: fill,
            },
        ),
        GatherNd => (vec![x()?, nd()?], P::None),
        ScatterNd => (vec![x()?, nd()?, x()?], P::ScatterNd { add: true }),
        AdvancedIndex => (
            vec![x()?, mask()?],
            P::Advanced {
                indices: vec![],
                array_positions: vec![],
            },
        ),
        MaskSelect => (vec![x()?, mask()?], P::None),
        Argwhere | Nonzero | UniqueWithCounts | Inv | Det => (vec![x()?], P::None),
        ArgsortLastDim => (vec![x()?], P::Descending(true)),
        Argsort | Sort | SortWithIndices => (
            vec![x()?],
            P::Sort {
                dim: 1,
                descending: false,
            },
        ),
        TopK | TopKWithIndices | ArgTopK => (
            vec![x()?],
            P::TopK {
                k: 1,
                dim: 1,
                largest: true,
                sorted: true,
            },
        ),
        Median | MedianWithIndices => (
            vec![x()?],
            P::DimKeep {
                dim: 1,
                keepdim: false,
            },
        ),
        Quantile => (
            vec![x()?],
            P::Quantile {
                q: 0.5,
                dim: 1,
                keepdim: false,
            },
        ),
        Percentile => (
            vec![x()?],
            P::Percentile {
                p: 50.,
                dim: 1,
                keepdim: false,
            },
        ),
        PadSequence => (
            vec![x()?, x()?],
            P::PadSequence {
                side: Default::default(),
                fill,
            },
        ),
        StackPadded => (
            vec![x()?, x()?],
            P::StackPadded {
                sample_shape: vec![2, 2],
                fill,
            },
        ),
        LengthsToMask => (
            vec![i()?],
            P::LengthsToMask {
                max_len: None,
                side: Default::default(),
            },
        ),
        Histogram => (
            vec![x()?],
            P::Histogram {
                bins: 2,
                range: None,
            },
        ),
        BinCount => (
            vec![i()?],
            P::BinCount {
                minlength: 0,
                max_bins: 8,
            },
        ),
        Conv1d | ConvTranspose1d => (
            vec![x()?.reshape((1, 1, 4))?, v()?.reshape((1, 1, 2))?],
            P::Conv1d {
                options: Default::default(),
            },
        ),
        Conv2d | ConvTranspose2d => (
            vec![image()?, image()?],
            P::Conv2d {
                options: Default::default(),
            },
        ),
        MaxPool2d => (
            vec![image()?],
            P::MaxPool {
                options: crate::Pool2dOptions::new([2, 2]),
            },
        ),
        AvgPool2d => (
            vec![image()?],
            P::AvgPool {
                options: crate::Pool2dOptions::new([2, 2]),
                count_include_pad: true,
            },
        ),
        AdaptiveMaxPool2d | AdaptiveAvgPool2d | UpsampleNearest2d => (
            vec![image()?],
            P::Size2d {
                size: [1, 1],
                layout,
            },
        ),
        Interpolate1d => (
            vec![x()?],
            P::Resize1d {
                size: 3,
                options: Default::default(),
            },
        ),
        Interpolate2d => (
            vec![image()?],
            P::Resize2d {
                size: [3, 3],
                options: Default::default(),
            },
        ),
        UpsampleNearest1d => (vec![x()?], P::Size1d { size: 3, layout }),
        UpsampleBilinear2d => (
            vec![image()?],
            P::Bilinear {
                size: [3, 3],
                layout,
                align_corners: false,
            },
        ),
        GridSample2d => (
            vec![image()?, v()?.reshape((1, 1, 1, 2))?],
            P::Grid {
                options: Default::default(),
            },
        ),
        Fold => (
            vec![x()?],
            P::Fold {
                dim: 0,
                output_size: 3,
                step: 1,
            },
        ),
        Fold2d => (
            vec![x()?.reshape((1, 4))?],
            P::Fold2d {
                output_size: [2, 2],
                kernel_size: [1, 1],
                options: Default::default(),
            },
        ),
        Cov => (
            vec![x()?],
            P::Correction {
                dim: 1,
                correction: 1,
            },
        ),
        Einsum => (vec![x()?, x()?], P::Equation("ij,jk->ik".into())),
        QuantizeDynamic => (vec![x()?], P::Quantize { axis: None }),
        Quantize | Dequantize => {
            let (a, p) = if id == Quantize {
                (x()?, P::Quantize { axis: None })
            } else {
                (
                    mask()?,
                    P::Dequantize {
                        axis: None,
                        dtype: F32,
                    },
                )
            };
            (
                vec![
                    a,
                    Tensor::full(1f32, (), &device)?,
                    Tensor::full(0u8, (), &device)?,
                ],
                p,
            )
        }
        SymmetricMatmul => (vec![x()?, x()?], P::Upper { upper: false }),
        SymmetricMv => (vec![x()?, v()?], P::Upper { upper: false }),
        SymmetricMatmulWithSide => (
            vec![x()?, x()?],
            P::Symmetric {
                upper: false,
                side: crate::MatrixSide::Right,
            },
        ),
        SymmetricRank1Update | SymmetricRank2Update => {
            let mut xs = vec![x()?, v()?];
            if id == SymmetricRank2Update {
                xs.push(v()?)
            }
            (
                xs,
                P::RankUpdate {
                    alpha: 1.,
                    beta: 1.,
                    upper: false,
                },
            )
        }
        GramUpdate | SymmetricRank2kUpdate => {
            let mut xs = vec![x()?, x()?];
            if id == SymmetricRank2kUpdate {
                xs.push(x()?)
            }
            (
                xs,
                P::GramUpdate {
                    alpha: 1.,
                    beta: 1.,
                    upper: false,
                    transpose: false,
                },
            )
        }
        TriangularMatmul | TriangularMatmulWithOptions | TriangularMv => (
            vec![x()?, if id == TriangularMv { v()? } else { x()? }],
            P::Triangular {
                options: Default::default(),
            },
        ),
        Solve => (vec![x()?, v()?], P::None),
        RngMix => (vec![i()?], P::None),
        RngRand | RngRandn => (
            vec![seed()?],
            P::RngFloat {
                shape: vec![3],
                dtype: F32,
            },
        ),
        RngRandint => (
            vec![seed()?],
            P::RngInteger {
                shape: vec![3],
                dtype: I64,
                low: 0,
                high: 7,
            },
        ),
        RngRandperm => (vec![seed()?], P::Count(4)),
        RngMultinomial => (
            vec![seed()?, v()?],
            P::Multinomial {
                samples: 1,
                replacement: false,
            },
        ),
        _ => return Ok(false),
    };
    let refs = inputs.iter().collect::<Vec<_>>();
    let specs = inputs.iter().map(|x| x.spec().clone()).collect::<Vec<_>>();
    let dynamic = crate::ir::dynamic_outputs(id, &refs, &params)?;
    let program = crate::ir::primitive_program(id, &specs, params.clone(), dynamic)?;
    assert!(!program.stablehlo_ir()?.contains("custom_call"), "{id}");
    let results = execute(device, id, &refs, params)?;
    assert_eq!(results.len(), program.outputs().count(), "{id}");
    for (value, spec) in results.iter().zip(program.outputs()) {
        assert_eq!(value.spec(), spec, "{id}");
        value.block_until_ready()?;
    }
    Ok(true)
}

/// Frozen outputs from the independent CPU reference implementations before
/// removal. Keep these paired with the operands in check_device.
pub(super) fn reference(id: OpId) -> Result<Vec<Tensor>> {
    use crate::OpId::*;
    macro_rules! expected {
        ($ty:ty,$dims:expr,$values:expr) => {
            Tensor::from_slice::<$ty, _>(&$values, &$dims[..], &Device::Cpu)?
        };
    }
    Ok(match id {
        Matmul => vec![expected!(f32, [2, 2], [0.4375, 0.5625, 0.84375, 1.140625])],
        LogSumExp => vec![expected!(f32, [2], [1.0759394, 1.507599])],
        Exp => vec![expected!(
            f32,
            [2, 2],
            [1.2840254, 1.6487212, 2.117, 2.3988752]
        )],
        Log => vec![expected!(
            f32,
            [2, 2],
            [-1.3862944, -0.6931472, -0.2876821, -0.13353139]
        )],
        Log1p => vec![expected!(
            f32,
            [2, 2],
            [0.22314355, 0.4054651, 0.5596158, 0.62860864]
        )],
        Expm1 => vec![expected!(
            f32,
            [2, 2],
            [0.28402543, 0.6487213, 1.117, 1.3988752]
        )],
        Sqrt => vec![expected!(
            f32,
            [2, 2],
            [0.5, 0.70710677, 0.8660254, 0.9354144]
        )],
        Recip => vec![expected!(f32, [2, 2], [4.0, 2.0, 1.3333334, 1.1428572])],
        Rsqrt => vec![expected!(
            f32,
            [2, 2],
            [2.0, 1.4142135, 1.1547005, 1.069045]
        )],
        Norm => vec![expected!(f32, [], [1.2808689])],
        Dot => vec![expected!(f32, [], [0.3125])],
        Mv => vec![expected!(f32, [2], [0.3125, 0.625])],
        Pow => vec![expected!(
            f32,
            [2, 2],
            [0.70710677, 0.70710677, 0.80592746, 0.8897276]
        )],
        Powf => vec![expected!(f32, [2, 2], [0.0625, 0.25, 0.5625, 0.765625])],
        Elu => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        Outer => vec![expected!(f32, [2, 2], [0.0625, 0.125, 0.125, 0.25])],
        LogicalAnd => vec![expected!(u8, [2, 2], [0, 1, 1, 0])],
        Sum => vec![expected!(f32, [2], [0.75, 1.625])],
        SliceScatter => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        WhereCond => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        Minimum => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        Maximum => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        Square => vec![expected!(f32, [2, 2], [0.0625, 0.25, 0.5625, 0.765625])],
        Floor => vec![expected!(f32, [2, 2], [0.0, 0.0, 0.0, 0.0])],
        Ceil => vec![expected!(f32, [2, 2], [1.0, 1.0, 1.0, 1.0])],
        Round => vec![expected!(f32, [2, 2], [0.0, 0.0, 1.0, 1.0])],
        RoundTo => vec![expected!(f32, [2, 2], [0.2, 0.5, 0.8, 0.9])],
        Trunc => vec![expected!(f32, [2, 2], [0.0, 0.0, 0.0, 0.0])],
        Sign => vec![expected!(f32, [2, 2], [1.0, 1.0, 1.0, 1.0])],
        IsNan => vec![expected!(u8, [2, 2], [0, 0, 0, 0])],
        IsInf => vec![expected!(u8, [2, 2], [0, 0, 0, 0])],
        IsFinite => vec![expected!(u8, [2, 2], [1, 1, 1, 1])],
        IsClose => vec![expected!(u8, [2, 2], [1, 1, 1, 1])],
        Mean => vec![expected!(f32, [2], [0.375, 0.8125])],
        Min => vec![expected!(f32, [2], [0.25, 0.75])],
        Max => vec![expected!(f32, [2], [0.5, 0.875])],
        Var => vec![expected!(f32, [2], [0.03125, 0.0078125])],
        Std => vec![expected!(f32, [2], [0.17677669, 0.088388346])],
        VarMean => vec![
            expected!(f32, [2], [0.03125, 0.0078125]),
            expected!(f32, [2], [0.375, 0.8125]),
        ],
        StdMean => vec![
            expected!(f32, [2], [0.17677669, 0.088388346]),
            expected!(f32, [2], [0.375, 0.8125]),
        ],
        Prod => vec![expected!(f32, [2], [0.125, 0.65625])],
        Cumsum => vec![expected!(f32, [2, 2], [0.25, 0.75, 0.75, 1.625])],
        Cumprod => vec![expected!(f32, [2, 2], [0.25, 0.125, 0.75, 0.65625])],
        Cummin => vec![
            expected!(f32, [2, 2], [0.25, 0.25, 0.75, 0.75]),
            expected!(i64, [2, 2], [0, 0, 0, 0]),
        ],
        Cummax => vec![
            expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875]),
            expected!(i64, [2, 2], [0, 1, 0, 1]),
        ],
        NanMean => vec![expected!(f32, [2], [0.375, 0.8125])],
        MaskedMean => vec![expected!(f32, [2], [0.5, 0.75])],
        Relu => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        Remainder => vec![expected!(f32, [2, 2], [0.0, 0.0, 0.0, 0.0])],
        Fmod => vec![expected!(f32, [2, 2], [0.0, 0.0, 0.0, 0.0])],
        FloorDivide => vec![expected!(f32, [2, 2], [1.0, 1.0, 1.0, 1.0])],
        Powi => vec![expected!(f32, [2, 2], [0.25, 0.25, 0.421875, 0.58618164])],
        BitwiseAnd => vec![expected!(i32, [2, 2], [1, 2, 3, 4])],
        BitwiseOr => vec![expected!(i32, [2, 2], [1, 2, 3, 4])],
        BitwiseXor => vec![expected!(i32, [2, 2], [0, 0, 0, 0])],
        BitwiseNot => vec![expected!(i32, [2, 2], [-2, -3, -4, -5])],
        BitwiseLeftShift => vec![expected!(i32, [2, 2], [2, 8, 24, 64])],
        BitwiseRightShift => vec![expected!(i32, [2, 2], [0, 0, 0, 0])],
        Softmax => vec![expected!(
            f32,
            [2, 2],
            [0.4378235, 0.5621765, 0.46879062, 0.53120935]
        )],
        LogSoftmax => vec![expected!(
            f32,
            [2, 2],
            [-0.8259394, -0.5759394, -0.75759906, -0.63259906]
        )],
        MaskedSoftmax => vec![expected!(f32, [2, 2], [0.0, 1.0, 1.0, 0.0])],
        Sigmoid => vec![expected!(
            f32,
            [2, 2],
            [0.5621765, 0.62245935, 0.6791787, 0.70578504]
        )],
        Sin => vec![expected!(
            f32,
            [2, 2],
            [0.24740396, 0.47942555, 0.6816388, 0.7675435]
        )],
        Cos => vec![expected!(
            f32,
            [2, 2],
            [0.9689124, 0.87758255, 0.73168886, 0.6409969]
        )],
        Tan => vec![expected!(
            f32,
            [2, 2],
            [0.25534192, 0.5463025, 0.93159646, 1.1974217]
        )],
        Asin => vec![expected!(
            f32,
            [2, 2],
            [0.25268024, 0.5235988, 0.8480621, 1.0654358]
        )],
        Acos => vec![expected!(
            f32,
            [2, 2],
            [1.3181161, 1.0471976, 0.7227343, 0.5053605]
        )],
        Atan => vec![expected!(
            f32,
            [2, 2],
            [0.24497867, 0.4636476, 0.6435011, 0.71883]
        )],
        Atan2 => vec![expected!(
            f32,
            [2, 2],
            [0.7853982, 0.7853982, 0.7853982, 0.7853982]
        )],
        Sinh => vec![expected!(
            f32,
            [2, 2],
            [0.25261232, 0.5210953, 0.8223167, 0.9910066]
        )],
        Cosh => vec![expected!(
            f32,
            [2, 2],
            [1.0314131, 1.127626, 1.2946833, 1.4078686]
        )],
        Tanh => vec![expected!(
            f32,
            [2, 2],
            [0.24491866, 0.46211717, 0.63514894, 0.7039056]
        )],
        Asinh => vec![expected!(
            f32,
            [2, 2],
            [0.24746646, 0.4812118, 0.6931472, 0.7901687]
        )],
        Acosh => vec![expected!(
            f32,
            [2, 2],
            [0.6931472, 0.9624236, 1.1588104, 1.316958]
        )],
        Atanh => vec![expected!(
            f32,
            [2, 2],
            [0.25541282, 0.54930615, 0.97295505, 1.3540251]
        )],
        Hypot => vec![expected!(
            f32,
            [2, 2],
            [0.35355338, 0.70710677, 1.0606601, 1.2374369]
        )],
        Erf => vec![expected!(
            f32,
            [2, 2],
            [0.2763264, 0.5204999, 0.71115565, 0.7840751]
        )],
        Deg2Rad => vec![expected!(
            f32,
            [2, 2],
            [0.004363323, 0.008726646, 0.01308997, 0.015271631]
        )],
        Rad2Deg => vec![expected!(
            f32,
            [2, 2],
            [14.323945, 28.64789, 42.971836, 50.13381]
        )],
        Silu => vec![expected!(
            f32,
            [2, 2],
            [0.14054413, 0.31122968, 0.50938404, 0.6175619]
        )],
        Gelu => vec![expected!(
            f32,
            [2, 2],
            [0.14967535, 0.345714, 0.5799606, 0.7079527]
        )],
        GeluErf => vec![expected!(
            f32,
            [2, 2],
            [0.14967658, 0.34573123, 0.5800295, 0.7080614]
        )],
        LeakyRelu => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        Softplus => vec![expected!(
            f32,
            [2, 2],
            [0.8259394, 0.974077, 1.136871, 1.2234446]
        )],
        Trace => vec![expected!(f32, [], [1.125])],
        Tril => vec![expected!(f32, [2, 2], [0.25, 0.0, 0.75, 0.875])],
        Triu => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.0, 0.875])],
        ToMask => vec![expected!(u8, [2, 2], [1, 1, 1, 1])],
        Add => vec![expected!(f32, [2, 2], [0.5, 1.0, 1.5, 1.75])],
        Sub => vec![expected!(f32, [2, 2], [0.0, 0.0, 0.0, 0.0])],
        Mul => vec![expected!(f32, [2, 2], [0.0625, 0.25, 0.5625, 0.765625])],
        Div => vec![expected!(f32, [2, 2], [1.0, 1.0, 1.0, 1.0])],
        Neg => vec![expected!(f32, [2, 2], [-0.25, -0.5, -0.75, -0.875])],
        Abs => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        Affine => vec![expected!(f32, [2, 2], [1.5, 2.0, 2.5, 2.75])],
        Eq => vec![expected!(u8, [2, 2], [1, 1, 1, 1])],
        Ne => vec![expected!(u8, [2, 2], [0, 0, 0, 0])],
        Lt => vec![expected!(u8, [2, 2], [0, 0, 0, 0])],
        Le => vec![expected!(u8, [2, 2], [1, 1, 1, 1])],
        Gt => vec![expected!(u8, [2, 2], [0, 0, 0, 0])],
        Ge => vec![expected!(u8, [2, 2], [1, 1, 1, 1])],
        ArgMin => vec![expected!(i64, [2], [0, 0])],
        ArgMax => vec![expected!(i64, [2], [1, 1])],
        AddScalar => vec![expected!(f32, [2, 2], [2.25, 2.5, 2.75, 2.875])],
        SubScalar => vec![expected!(f32, [2, 2], [-1.75, -1.5, -1.25, -1.125])],
        MulScalar => vec![expected!(f32, [2, 2], [0.5, 1.0, 1.5, 1.75])],
        DivScalar => vec![expected!(f32, [2, 2], [0.125, 0.25, 0.375, 0.4375])],
        RdivScalar => vec![expected!(f32, [2, 2], [8.0, 4.0, 2.6666667, 2.2857144])],
        MinimumScalar => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        MaximumScalar => vec![expected!(f32, [2, 2], [2.0, 2.0, 2.0, 2.0])],
        EqScalar => vec![expected!(u8, [2, 2], [0, 0, 0, 0])],
        NeScalar => vec![expected!(u8, [2, 2], [1, 1, 1, 1])],
        LtScalar => vec![expected!(u8, [2, 2], [1, 1, 1, 1])],
        LeScalar => vec![expected!(u8, [2, 2], [1, 1, 1, 1])],
        GtScalar => vec![expected!(u8, [2, 2], [0, 0, 0, 0])],
        GeScalar => vec![expected!(u8, [2, 2], [0, 0, 0, 0])],
        RemainderScalar => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        FmodScalar => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        FloorDivideScalar => vec![expected!(f32, [2, 2], [0.0, 0.0, 0.0, 0.0])],
        BroadcastAdd => vec![expected!(f32, [2, 2], [0.5, 1.0, 1.5, 1.75])],
        BroadcastSub => vec![expected!(f32, [2, 2], [0.0, 0.0, 0.0, 0.0])],
        BroadcastMul => vec![expected!(f32, [2, 2], [0.0625, 0.25, 0.5625, 0.765625])],
        BroadcastDiv => vec![expected!(f32, [2, 2], [1.0, 1.0, 1.0, 1.0])],
        BroadcastMinimum => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        BroadcastMaximum => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        SumAll => vec![expected!(f32, [], [2.375])],
        SumKeepdim => vec![expected!(f32, [2, 1], [0.75, 1.625])],
        MinAll => vec![expected!(f32, [], [0.25])],
        MinKeepdim => vec![expected!(f32, [2, 1], [0.25, 0.75])],
        MaxAll => vec![expected!(f32, [], [0.875])],
        MaxKeepdim => vec![expected!(f32, [2, 1], [0.5, 0.875])],
        MeanAll => vec![expected!(f32, [], [0.59375])],
        MeanKeepdim => vec![expected!(f32, [2, 1], [0.375, 0.8125])],
        MeanDims => vec![expected!(f32, [2], [0.375, 0.8125])],
        ArgMinKeepdim => vec![expected!(i64, [2, 1], [0, 0])],
        ArgMaxKeepdim => vec![expected!(i64, [2, 1], [1, 1])],
        ProdAll => vec![expected!(f32, [], [0.08203125])],
        ProdDims => vec![expected!(f32, [2], [0.125, 0.65625])],
        ProdKeepdim => vec![expected!(f32, [2, 1], [0.125, 0.65625])],
        StdDims => vec![expected!(f32, [2], [0.17677669, 0.088388346])],
        StdKeepdim => vec![expected!(f32, [2, 1], [0.17677669, 0.088388346])],
        StdMeanDims => vec![
            expected!(f32, [2], [0.17677669, 0.088388346]),
            expected!(f32, [2], [0.375, 0.8125]),
        ],
        StdWithCorrection => vec![expected!(f32, [2], [0.17677669, 0.088388346])],
        VarDims => vec![expected!(f32, [2], [0.03125, 0.0078125])],
        VarKeepdim => vec![expected!(f32, [2, 1], [0.03125, 0.0078125])],
        VarMeanDims => vec![
            expected!(f32, [2], [0.03125, 0.0078125]),
            expected!(f32, [2], [0.375, 0.8125]),
        ],
        VarWithCorrection => vec![expected!(f32, [2], [0.03125, 0.0078125])],
        PadWithZeros => vec![expected!(
            f32,
            [2, 5],
            [0.0, 0.25, 0.5, 0.0, 0.0, 0.0, 0.75, 0.875, 0.0, 0.0]
        )],
        SliceScatter0 => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        BroadcastPow => vec![expected!(
            f32,
            [2, 2],
            [0.70710677, 0.70710677, 0.80592746, 0.8897276]
        )],
        BroadcastMatmul => vec![expected!(f32, [2, 2], [0.4375, 0.5625, 0.84375, 1.140625])],
        Atan2Scalar => vec![expected!(
            f32,
            [2, 2],
            [0.124354996, 0.24497867, 0.35877067, 0.41241044]
        )],
        HypotScalar => vec![expected!(
            f32,
            [2, 2],
            [2.0155644, 2.0615528, 2.1360009, 2.183031]
        )],
        LogSumExpDims => vec![expected!(f32, [2], [1.0759394, 1.507599])],
        LogSumExpKeepdim => vec![expected!(f32, [2, 1], [1.0759394, 1.507599])],
        BitwiseAndScalar => vec![expected!(i32, [2, 2], [1, 0, 1, 0])],
        BitwiseOrScalar => vec![expected!(i32, [2, 2], [1, 3, 3, 5])],
        BitwiseXorScalar => vec![expected!(i32, [2, 2], [0, 3, 2, 5])],
        BitwiseLeftShiftScalar => vec![expected!(i32, [2, 2], [2, 4, 6, 8])],
        BitwiseRightShiftScalar => vec![expected!(i32, [2, 2], [0, 1, 1, 2])],
        Gram => vec![expected!(f32, [2, 2], [0.3125, 0.625, 0.625, 1.328125])],
        TriangularSolve => vec![expected!(f32, [2, 2], [1.0, 2.0, 0.0, -0.71428573])],
        TriangularSolveWithOptions => vec![expected!(f32, [2, 2], [1.0, 2.0, 0.0, -0.71428573])],
        BatchMv => vec![expected!(f32, [2], [0.3125, 0.625])],
        BatchTriangularSolve => vec![expected!(f32, [2, 2], [1.0, 2.0, 0.0, -0.71428573])],
        BatchTriangularSolveVector => vec![expected!(f32, [2], [1.0, -0.2857143])],
        SumDims => vec![expected!(f32, [2], [0.75, 1.625])],
        MinDims => vec![expected!(f32, [2], [0.25, 0.75])],
        MaxDims => vec![expected!(f32, [2], [0.5, 0.875])],
        Cholesky => vec![expected!(f32, [2, 2], [2.0, 0.0, 0.5, 1.6583124])],
        Qr => vec![
            expected!(
                f32,
                [2, 2],
                [-0.3162278, -0.9486833, -0.9486833, 0.31622773]
            ),
            expected!(f32, [2, 2], [-0.7905694, -0.98821187, 0.0, -0.19764245]),
        ],
        Svd => vec![
            expected!(
                f32,
                [2, 2],
                [-0.42977172, -0.9029376, -0.9029376, 0.42977166]
            ),
            expected!(f32, [2], [1.274993, 0.12254976]),
            expected!(
                f32,
                [2, 2],
                [-0.6154122, -0.78820544, 0.78820544, -0.6154122]
            ),
        ],
        Eigh => vec![
            expected!(f32, [2], [-0.25000003, 1.375]),
            expected!(f32, [2, 2], [-0.8320503, 0.55470026, 0.55470026, 0.8320503]),
        ],
        Lu => vec![
            expected!(f32, [2, 2], [0.0, 1.0, 1.0, 0.0]),
            expected!(f32, [2, 2], [1.0, 0.0, 0.33333334, 1.0]),
            expected!(f32, [2, 2], [0.75, 0.875, 0.0, 0.20833331]),
        ],
        Cat => vec![expected!(f32, [2, 2], [0.25, 0.5, 0.75, 0.875])],
        Stack => vec![expected!(f32, [2, 1, 2], [0.25, 0.5, 0.75, 0.875])],
        _ => panic!("missing reference for {id}"),
    })
}
