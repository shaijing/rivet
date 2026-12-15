//! Static contracts. Unknown means that the catalogue makes no guarantee;
//! rules are not a substitute for specialization by the type checker.
use super::{Arity, Category, Implementation, KernelFamily, OpKind, OpSchema};
use OpKind::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArityRelation {
    Independent,
    SameAsInputs,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Signature {
    pub operands: Arity,
    pub results: Arity,
    pub relation: ArityRelation,
}
impl Signature {
    pub const fn accepts(self, inputs: usize, outputs: usize) -> bool {
        self.operands.accepts(inputs)
            && self.results.accepts(outputs)
            && (matches!(self.relation, ArityRelation::Independent) || inputs == outputs)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DialectForm {
    pub name: &'static str,
    pub operands: Arity,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelSelector {
    SelfOp,
    Shared(OpKind),
    None,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttrKind {
    Bool,
    UInt,
    Float,
    Axis,
    Axes,
    Shape,
    DType,
    IndexMap,
    Layout,
    GridIndexing,
    RandomKey,
    Literal,
    Text,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttrSchema {
    pub name: &'static str,
    pub kind: AttrKind,
    pub required: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShapeRule {
    Sequence,
    Padding,
    Spectral,
    Spatial,
    Contraction,
    MatrixFunction,
    Solve,
    Grid,
    Preserve,
    Broadcast,
    Reduction,
    Reshape,
    Permute,
    Matmul,
    Index,
    Convolution,
    DataDependent,
    Unknown,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
/// Staged result typing after weak scalar resolution. This does not
/// describe the dtype of intermediate accumulators or eager mask storage.
pub enum TypeRule {
    SameType,
    PerInput,
    BranchValues,
    Preserve,
    Comparison,
    Cast,
    Explicit,
    Unknown,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryBehavior {
    View,
    Fresh,
    MayAlias,
    Unknown,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpStructure {
    Regular,
    Region,
    Terminator,
    Structural,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RuntimeReason {
    DeviceSpecific,
    DynamicOutput,
    Unspecified,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexMode {
    Select,
    Gather,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexDirection {
    Forward,
    Transpose,
}

macro_rules! attrs {
    ($($name:literal:$kind:ident=$required:literal),+)=>{
        &[$(AttrSchema{name:$name,kind:AttrKind::$kind,required:$required}),+]
    }
}
/// Direct dependencies before optimization. Optional entries may vary with
/// dtype, shape or attributes. A frozen program may fold even required nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecompositionSchema {
    pub name: &'static str,
    pub required: &'static [OpKind],
    pub possible: &'static [OpKind],
}
impl DecompositionSchema {
    pub fn optional(self) -> impl Iterator<Item = OpKind> {
        self.possible
            .iter()
            .copied()
            .filter(move |k| !self.required.contains(k))
    }
}
impl OpSchema {
    pub const fn decomposition(self) -> Option<DecompositionSchema> {
        let Implementation::Composite(possible) = self.implementation else {
            return None;
        };
        let required: &'static [OpKind] = match self.kind {
            Conv2d => &[Reshape],
            Softmax | LogSoftmax | VectorNorm => &[Cast],
            Normalize | LeakyRelu => &[],
            Relu => &[Less, WhereCond, StopGradient],
            MaskedSoftmax => &[Broadcast],
            LogSumExp | LogSumExpKeepdim | LogSumExpDims => &[],
            LayerNorm => &[
                Cast,
                IndexSelect,
                Sub,
                Mean,
                Square,
                Scalar,
                Add,
                Rsqrt,
                Mul,
            ],
            RmsNorm => &[Cast, Mean, Square, Scalar, Add, Rsqrt, Mul],
            Var => &[Cast, Sub, Mean, Square, Sum, Scalar, Div],
            CartesianGrid => &[Meshgrid],
            AddScalar => &[Add],
            SubScalar | RsubScalar => &[Sub],
            MulScalar => &[Mul],
            LtScalar => &[Less],
            Beta => &[PositiveLgamma, Add, Sub, Exp],
            // Fixed recipes use every declared dependency. For recipes
            // with shape- or option-dependent branches, possible is a union.
            DivScalar
            | RdivScalar
            | Recip
            | Rsqrt
            | Square
            | Std
            | VarMean
            | StdMean
            | Meshgrid
            | Tan
            | Silu
            | Gelu
            | GeluErf
            | CosineSimilarity
            | Gt
            | WeightedSquaredError
            | Atan2Scalar
            | HypotScalar
            | View
            | ViewInfer
            | Expand
            | BroadcastLeft
            | Squeeze
            | SqueezeAll
            | Unsqueeze
            | SqueezeDims
            | UnsqueezeDims
            | SwapDims
            | MoveDim
            | MoveDims
            | Repeat
            | RepeatDim
            | RepeatInterleave
            | RepeatInterleaveCounts
            | Narrow
            | Get
            | GetOnDim
            | Roll
            | Unfold
            | Slice
            | Take
            | Embedding
            | GatherNd
            | MaskSelect
            | AdvancedIndex
            | Affine
            | Elu
            | ClampMin
            | ClampMax
            | Norm
            | NormL1
            | Tril
            | Triu
            | Outer
            | Gram
            | CopyTo
            | MatrixExp
            | Inverse
            | Det
            | Qr
            | Lu
            | Svd
            | Eig
            | Pinv
            | Slogdet
            | Svdvals
            | Lstsq => possible,
            _ => &[],
        };
        Some(DecompositionSchema {
            name: self.name,
            required,
            possible,
        })
    }
    pub const fn signature(self) -> Signature {
        Signature {
            operands: self.operands,
            results: self.results,
            relation: match self.kind {
                Meshgrid | CopyManyTo => ArityRelation::SameAsInputs,
                _ => ArityRelation::Independent,
            },
        }
    }
    /// Eager calls pass indices as tensors rather than static maps.
    pub const fn device_signature(self) -> Option<Signature> {
        if !self.kind.has_device_api() {
            return None;
        }
        let operands = match self.kind {
            SparseSolve => Arity::Fixed(4),
            RepeatInterleaveCounts
            | Embedding
            | Take
            | GatherNd
            | MaskSelect
            | Powi
            | IndexSelect
            | Gather => Arity::Fixed(2),
            Scatter | ScatterNd | SelectAssign | IndexAdd | ScatterAdd => Arity::Fixed(3),
            _ => self.operands,
        };
        Some(Signature {
            operands,
            ..self.signature()
        })
    }
    pub const fn kernel_selector(self) -> KernelSelector {
        use KernelSelector::{SelfOp, Shared};
        match self.kind {
            AddScalar => Shared(Add),
            SubScalar | RsubScalar => Shared(Sub),
            MulScalar | Square => Shared(Mul),
            DivScalar | RdivScalar => Shared(Div),
            _ if matches!(
                self.kernel,
                KernelFamily::None | KernelFamily::Region | KernelFamily::Composite
            ) =>
            {
                KernelSelector::None
            }
            _ => SelfOp,
        }
    }
    /// Known semantic attributes, not Pliron serialization fields. An empty
    /// slice is not proof that the operation has no parameters.
    pub const fn attributes(self) -> &'static [AttrSchema] {
        match self.kind {
            RandomNormal | RandomUniform => {
                attrs!("key":RandomKey=true,"shape":Shape=true,"dtype":DType=false)
            }
            DeviceCopy => attrs!("value":Text=true),
            CopyTo | CopyManyTo | ToDevice => attrs!("device":Text=true),
            Affine => attrs!("mul":Float=true,"add":Float=true),
            PowiScalar => attrs!("exponent":UInt=true),
            Elu => attrs!("alpha":Float=false),
            Clamp => attrs!("min":Float=false,"max":Float=false),
            ClampMin | ClampMax | MaskFill => attrs!("value":Literal=true),
            NanToNum => attrs!("nan":Float=false,"posinf":Float=false,"neginf":Float=false),
            Narrow => attrs!("dim":Axis=true,"start":UInt=true,"length":UInt=true),
            Get => attrs!("index":UInt=true),
            GetOnDim => attrs!("dim":Axis=true,"index":UInt=true),
            ViewInfer | Expand | BroadcastLeft => attrs!("shape":Shape=true),
            Take | Scatter | SelectAssign | RepeatInterleaveCounts => {
                attrs!("indexes":IndexMap=true,"dim":Axis=true)
            }
            Powi | AdvancedIndex | Embedding | GatherNd | MaskSelect | ScatterNd => {
                attrs!("indexes":IndexMap=true)
            }
            SparseSolve => {
                attrs!("columns":IndexMap=true,"row_ptr":IndexMap=true,"transpose":Bool=false)
            }
            Sort | SortWithIndices => attrs!("dim":Axis=false,"descending":Bool=false),
            TopK | TopKWithIndices => {
                attrs!("k":UInt=true,"dim":Axis=false,"largest":Bool=false,"sorted":Bool=false)
            }
            Cumsum | Cumprod | Cummin | Cummax => attrs!("dim":Axis=true),
            NanMin | NanMax | NanSum | NanMean | MinWithIndices | MaxWithIndices | Median
            | MedianWithIndices => attrs!("dim":Axis=false,"keepdim":Bool=false),
            Prod | MaskedSum | MaskedMean => attrs!("axes":Axes=false,"keepdim":Bool=false),
            Fft | Ifft | Rfft | Irfft | FftComplex => {
                attrs!("dim":Axis=false,"n":UInt=false,"norm":Text=false)
            }
            Stft => {
                attrs!("n_fft":UInt=true,"hop_length":UInt=false,"center":Bool=false,"onesided":Bool=false,"norm":Text=false)
            }
            ConvTranspose1d | ConvTranspose2d => {
                attrs!("stride":Shape=false,"padding":Shape=false,"output_padding":Shape=false,"dilation":Shape=false,"groups":UInt=false,"layout":Layout=false)
            }
            Factor | FactorJvp | FactorVjp => attrs!("value":Text=true),
            Constant => attrs!("value":Literal=true),
            Scalar => attrs!("value":Literal=true,"dtype":DType=false),
            AddScalar | SubScalar | RsubScalar | MulScalar | DivScalar | RdivScalar | LtScalar
            | Atan2Scalar | HypotScalar => attrs!("value":Literal=true),
            LogSumExp | LogSumExpKeepdim | LogSumExpDims => {
                attrs!("axes":Axes=true,"keepdim":Bool=false)
            }
            Softmax | LogSoftmax | MaskedSoftmax | Cat | Stack | IterDim => attrs!("dim":Axis=true),
            Normalize => attrs!("dim":Axis=true,"p":Float=false,"eps":Float=false),
            VectorNorm => attrs!("dim":Axis=true,"p":Float=false,"keepdim":Bool=false),
            CosineSimilarity => attrs!("dim":Axis=true,"eps":Float=false),
            LeakyRelu => attrs!("negative_slope":Float=false),
            Chunk => attrs!("chunks":UInt=true,"dim":Axis=true),
            Split => attrs!("size":UInt=true,"dim":Axis=true),
            SplitWithSizes => attrs!("sizes":Shape=true,"dim":Axis=true),
            StackPadded => attrs!("sample_shape":Shape=true,"fill":Literal=true),
            Einsum => attrs!("equation":Text=true),
            Reshape | Broadcast | View => attrs!("shape":Shape=true),
            Permute => attrs!("axes":Axes=true),
            LayerNorm | RmsNorm => attrs!("normalized_shape":Shape=true,"eps":Float=false),
            Var | VarMean | Std | StdMean => {
                attrs!("axes":Axes=true,"keepdim":Bool=false,"correction":UInt=false)
            }
            Sum | Mean | Min | Max => attrs!("axes":Axes=true,"keepdim":Bool=false),
            Cast => attrs!("dtype":DType=true),
            Powf => attrs!("exponent":Float=true),
            IndexSelect | Gather => {
                attrs!("shape":Shape=true,"indexes":IndexMap=true,"dim":Axis=true)
            }
            IndexAdd | ScatterAdd => {
                attrs!("shape":Shape=true,"indexes":IndexMap=true,"dim":Axis=true,"zero_base":Bool=false)
            }
            Meshgrid | CartesianGrid => attrs!("indexing":GridIndexing=false),
            Conv1d | Conv2d => {
                attrs!("stride":Shape=false,"padding":Shape=false,"dilation":Shape=false,"groups":UInt=false,"layout":Layout=false)
            }
            Polygamma | BesselJn | BesselYn => attrs!("order":UInt=true),
            Betainc | BetaDensity => attrs!("a":Float=true,"b":Float=true),
            Zeta => attrs!("s":Float=true),
            _ => &[],
        }
    }
    pub fn has_attribute(self, name: &str) -> bool {
        self.attributes().iter().any(|a| a.name == name)
    }
    pub const fn shape_rule(self) -> ShapeRule {
        match self.kind {
            View | ViewInfer | Flatten | FlattenAll | FlattenFrom | FlattenTo | Squeeze
            | SqueezeAll | Unsqueeze | SqueezeDims | UnsqueezeDims => ShapeRule::Reshape,
            Repeat | RepeatDim | RepeatInterleave | Cat | Stack | Chunk | Split
            | SplitWithSizes | IterDim => ShapeRule::Sequence,
            PadConstant | Pad | PadWithZeros | PadWithSame | StackPadded | PadSequence => {
                ShapeRule::Padding
            }
            Fft | Ifft | Rfft | Irfft | FftComplex | Stft => ShapeRule::Spectral,
            AvgPool2d | AdaptiveAvgPool2d | MaxPool2d | AdaptiveMaxPool2d | Interpolate1d
            | UpsampleNearest1d | Interpolate2d | UpsampleNearest2d | UpsampleBilinear2d | Fold
            | Fold2d | GridSample2d => ShapeRule::Spatial,
            Qr | Lu | Eigh | Eig | Svd | Pinv | Svdvals | Eigvalsh | Factor | FactorJvp
            | FactorVjp | MatrixCopy | Gram | Cov => ShapeRule::MatrixFunction,
            DeviceCopy => ShapeRule::Preserve,
            Expand | BroadcastLeft | MaskFill | Powi => ShapeRule::Broadcast,
            SwapDims | MoveDim | MoveDims => ShapeRule::Permute,
            RepeatInterleaveCounts
            | Flip
            | Roll
            | RollDims
            | Narrow
            | Get
            | GetOnDim
            | Unfold
            | Slice
            | Diagonal
            | Diag
            | Take
            | Embedding
            | GatherNd
            | MaskSelect
            | Sort
            | SortWithIndices
            | TopK
            | TopKWithIndices
            | AdvancedIndex => ShapeRule::Index,
            Trace | Norm | NormL1 | MaskedSum | MaskedMean | NanMin | NanMax | NanSum | NanMean
            | Prod | MinWithIndices | MaxWithIndices | MedianWithIndices | Median | Quantile
            | Percentile | Slogdet | Det => ShapeRule::Reduction,
            Affine | Elu | PowiScalar | NanToNum | Clamp | ClampMin | ClampMax | Tril | Triu
            | Cumsum | Cumprod | SliceScatter | SliceScatter0 | SliceAssign | SliceFill
            | SelectAssign | Scatter | ScatterNd | Cummin | Cummax | CopyTo | ToDevice
            | CopyManyTo | MatrixExp | Cholesky | Inverse | MatrixPower => ShapeRule::Preserve,
            TensordotAxes | Tensordot | Einsum | Outer | Cross => ShapeRule::Contraction,
            BatchMv
            | Addmm
            | Addmv
            | Addr
            | Baddbmm
            | Addbmm
            | BatchedAddmm
            | BatchAddmv
            | GramUpdate
            | SymmetricRank1Update
            | SymmetricRank2Update
            | SymmetricRank2kUpdate
            | SymmetricMatmul
            | SymmetricMatmulWithSide
            | SymmetricMv
            | TriangularMatmul
            | TriangularMatmulWithOptions
            | TriangularMv => ShapeRule::Matmul,
            Lstsq
            | SolveWithOptions
            | Solve
            | SparseSolve
            | BatchTriangularSolve
            | BatchTriangularSolveVector
            | TriangularSolveWithOptions
            | TriangularSolve
            | CholeskySolve => ShapeRule::Solve,
            Conv1d | ConvTranspose1d | ConvTranspose2d => ShapeRule::Convolution,
            Floor | Copy | ForceContiguous | Contiguous | Tan | RmsNorm | LayerNorm | Abs => {
                ShapeRule::Preserve
            }
            Minimum | Maximum => ShapeRule::Broadcast,
            Softmax | LogSoftmax | MaskedSoftmax | Normalize | Gelu | Relu | LeakyRelu => {
                ShapeRule::Preserve
            }
            VectorNorm | CosineSimilarity | WeightedSquaredError => ShapeRule::Reduction,
            Meshgrid | CartesianGrid => ShapeRule::Grid,
            Beta => ShapeRule::Broadcast,
            AddScalar | SubScalar | RsubScalar | MulScalar | DivScalar | RdivScalar | LtScalar
            | Atan2Scalar | HypotScalar => ShapeRule::Preserve,
            LogSumExp | LogSumExpDims | LogSumExpKeepdim | VarMean | StdMean => {
                ShapeRule::Reduction
            }
            Reshape => ShapeRule::Reshape,
            Permute => ShapeRule::Permute,
            Matmul => ShapeRule::Matmul,
            Conv2d => ShapeRule::Convolution,
            Nonzero | Argwhere | UniqueWithCounts => ShapeRule::DataDependent,
            IndexSelect | Gather | ScatterAdd | IndexAdd => ShapeRule::Index,
            Sum | Mean | Min | Max | Var | Std => ShapeRule::Reduction,
            Broadcast | Add | Sub | Mul | Div | Pow | Atan2 | Hypot | Less | Eq | Ne | Le | Ge
            | Gt | WhereCond => ShapeRule::Broadcast,
            Neg | Exp | Log | Sqrt | Sin | Cos | Log1p | Expm1 | Asin | Acos | Atan | Sinh
            | Cosh | Asinh | Acosh | Atanh | Deg2Rad | Rad2Deg | Softplus | Tanh | Sigmoid
            | Silu | GeluErf | Recip | Rsqrt | Cast | Square | Powf | StopGradient => {
                ShapeRule::Preserve
            }
            _ if matches!(self.category, Category::Special) && !matches!(self.kind, Beta) => {
                ShapeRule::Preserve
            }
            _ => ShapeRule::Unknown,
        }
    }
    pub const fn type_rule(self) -> TypeRule {
        match self.kind {
            Factor | DeviceCopy => TypeRule::Preserve,
            FactorJvp | FactorVjp => TypeRule::SameType,
            // Single-operand composites preserve the source dtype unless
            // their result convention is explicitly handled below.
            Stft
            | Cat
            | Stack
            | StackPadded
            | SliceScatter
            | SliceScatter0
            | SliceAssign
            | SelectAssign
            | Scatter
            | ScatterNd
            | TensordotAxes
            | Tensordot
            | Einsum
            | Outer
            | BatchMv
            | Cross
            | Addmm
            | Addmv
            | Addr
            | Baddbmm
            | Addbmm
            | BatchedAddmm
            | BatchAddmv
            | GramUpdate
            | SymmetricRank1Update
            | SymmetricRank2Update
            | SymmetricRank2kUpdate
            | SymmetricMatmul
            | SymmetricMatmulWithSide
            | SymmetricMv
            | TriangularMatmul
            | TriangularMatmulWithOptions
            | TriangularMv
            | Conv1d
            | ConvTranspose1d
            | ConvTranspose2d
            | GridSample2d
            | Lstsq
            | SolveWithOptions
            | Solve
            | SparseSolve
            | BatchTriangularSolve
            | BatchTriangularSolveVector
            | TriangularSolveWithOptions
            | TriangularSolve
            | CholeskySolve => TypeRule::SameType,
            PadSequence | SortWithIndices | TopKWithIndices | Cummin | Cummax | MinWithIndices
            | MaxWithIndices | MedianWithIndices | CopyManyTo => TypeRule::PerInput,
            MaskFill | MaskedSum | MaskedMean => TypeRule::BranchValues,
            Quantile | Percentile => TypeRule::Explicit,
            Less | Eq | Ne | Le | Ge | Gt | LtScalar => TypeRule::Comparison,
            Cast => TypeRule::Cast,
            Scalar | Constant | RandomUniform | RandomNormal => TypeRule::Explicit,
            Meshgrid => TypeRule::PerInput,
            WhereCond => TypeRule::BranchValues,
            Add | Sub | Mul | Div | Pow | Atan2 | Hypot | Matmul | Minimum | Maximum | IndexAdd
            | ScatterAdd | Beta | CartesianGrid | CosineSimilarity | Conv2d | LayerNorm
            | RmsNorm | WeightedSquaredError => TypeRule::SameType,
            Floor | ForceContiguous | Contiguous | Abs | Neg | Sin | Cos | Log1p | Expm1 | Asin
            | Acos | Atan | Sinh | Cosh | Asinh | Acosh | Atanh | Deg2Rad | Rad2Deg | Softplus
            | Exp | Log | Tanh | Sqrt | Sigmoid | Powf | Min | Max | Mean | Sum | AddScalar
            | SubScalar | RsubScalar | MulScalar | DivScalar | RdivScalar | Atan2Scalar
            | HypotScalar | Recip | Rsqrt | Square | Var | Std | VarMean | StdMean | Relu
            | LeakyRelu | Gelu | GeluErf | Silu | Tan | VectorNorm | Normalize | Softmax
            | MaskedSoftmax | LogSoftmax | LogSumExp | LogSumExpDims | LogSumExpKeepdim => {
                TypeRule::Preserve
            }
            _ if matches!(self.category, Category::Special) => TypeRule::Preserve,
            Permute | Reshape | Broadcast | StopGradient | IndexSelect | Gather | Copy => {
                TypeRule::Preserve
            }
            _ if matches!(self.implementation, Implementation::Composite(_))
                && matches!(self.operands, Arity::Fixed(1)) =>
            {
                TypeRule::Preserve
            }
            _ => TypeRule::Unknown,
        }
    }
    pub const fn memory(self) -> MemoryBehavior {
        match self.kind {
            Permute | Broadcast | Narrow | View | ViewInfer => MemoryBehavior::View,
            Reshape | Contiguous | ToDevice | Cast => MemoryBehavior::MayAlias,
            Copy | CopyTo => MemoryBehavior::Fresh,
            _ => MemoryBehavior::Unknown,
        }
    }
    pub const fn structure(self) -> OpStructure {
        match self.kind {
            Return | Yield => OpStructure::Terminator,
            _ if matches!(self.category, Category::Structural) => OpStructure::Structural,
            _ if matches!(self.kernel, KernelFamily::Region) => OpStructure::Region,
            _ => OpStructure::Regular,
        }
    }
    pub const fn runtime_reason(self) -> Option<RuntimeReason> {
        if !matches!(self.implementation, Implementation::RuntimeOnly) {
            return None;
        }
        Some(match self.kind {
            CopyManyTo | ToDevice | CopyTo => RuntimeReason::DeviceSpecific,
            _ if matches!(self.shape_rule(), ShapeRule::DataDependent) => {
                RuntimeReason::DynamicOutput
            }
            _ => RuntimeReason::Unspecified,
        })
    }
    /// Mathematical hints only; do not license floating-point reassociation.
    pub fn traits(self) -> impl Iterator<Item = &'static str> {
        [
            ("commutative", matches!(self.kind, Add | Mul | Eq | Ne)),
            (
                "broadcastable",
                matches!(self.shape_rule(), ShapeRule::Broadcast),
            ),
            (
                "reduction",
                matches!(self.shape_rule(), ShapeRule::Reduction),
            ),
            ("view_like", matches!(self.memory(), MemoryBehavior::View)),
            (
                "data_dependent_shape",
                matches!(self.shape_rule(), ShapeRule::DataDependent),
            ),
            (
                "terminator",
                matches!(self.structure(), OpStructure::Terminator),
            ),
            (
                "has_regions",
                matches!(self.structure(), OpStructure::Region),
            ),
        ]
        .into_iter()
        .filter_map(|(name, yes)| yes.then_some(name))
    }
}
impl OpKind {
    pub const fn indexed(mode: IndexMode, direction: IndexDirection) -> Self {
        Self::index(
            matches!(mode, IndexMode::Select),
            matches!(direction, IndexDirection::Transpose),
        )
    }
    pub fn aliases(self) -> impl Iterator<Item = &'static str> {
        Self::ALIASES
            .iter()
            .filter_map(move |&(name, k)| (k == self).then_some(name))
    }
    pub fn depends_on(self, other: Self) -> bool {
        self.schema()
            .dependencies()
            .iter()
            .any(|&d| d == other || d.depends_on(other))
    }
    pub fn dependents(self, transitive: bool) -> impl Iterator<Item = Self> {
        Self::ALL.iter().copied().filter(move |k| {
            if transitive {
                k.depends_on(self)
            } else {
                k.schema().dependencies().contains(&self)
            }
        })
    }
    pub const fn is_staged(self) -> bool {
        !self.is_runtime_only()
    }
    pub const fn is_runtime_only(self) -> bool {
        matches!(
            self.schema_ref().implementation,
            Implementation::RuntimeOnly
        )
    }
    pub const fn is_ir_only(self) -> bool {
        matches!(self.schema_ref().implementation, Implementation::IrOnly)
    }
    pub const fn is_composite(self) -> bool {
        matches!(
            self.schema_ref().implementation,
            Implementation::Composite(_)
        )
    }
    pub const fn is_primitive(self) -> bool {
        matches!(
            self.schema_ref().implementation,
            Implementation::Primitive(_)
        )
    }
    pub const fn dependencies(self) -> &'static [Self] {
        self.schema().dependencies()
    }
    pub fn by_category(category: Category) -> impl Iterator<Item = Self> {
        Self::ALL
            .iter()
            .copied()
            .filter(move |k| k.schema_ref().category == category)
    }
    pub fn by_kernel(kernel: KernelFamily) -> impl Iterator<Item = Self> {
        Self::ALL
            .iter()
            .copied()
            .filter(move |k| k.schema_ref().kernel == kernel)
    }
    pub fn by_dialect(name: &str) -> impl Iterator<Item = Self> + '_ {
        Self::query(None, None, None, Some(name))
    }
    /// Canonical kinds in catalogue order. Categories and kernel families use
    /// their public enum spellings, case-insensitively; dialects are exact.
    pub fn query<'a>(
        category: Option<&'a str>,
        kernel: Option<&'a str>,
        implementation: Option<&'a str>,
        dialect: Option<&'a str>,
    ) -> impl Iterator<Item = Self> + 'a {
        Self::ALL.iter().copied().filter(move |k| {
            let s = k.schema_ref();
            category.is_none_or(|v| v.eq_ignore_ascii_case(s.category.name()))
                && kernel.is_none_or(|v| v.eq_ignore_ascii_case(s.kernel.name()))
                && implementation.is_none_or(|v| v.eq_ignore_ascii_case(s.implementation.name()))
                && dialect.is_none_or(|v| k.dialect_forms().iter().any(|f| f.name == v))
        })
    }
}
