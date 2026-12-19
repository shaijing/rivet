//! Structured fixtures for direct operations whose operands or results
//! cannot be represented by the homogeneous binary test.
use super::*;
use crate::{OpScalar, SpatialLayout};

pub(super) fn verify(id: OpId, device: Device) -> Result<bool> {
    use OpId::*;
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
