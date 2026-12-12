//! Device capabilities describe dtype support, independent of input shapes.
//! Storage owns the allocation. A transfer reads only logical elements in
//! row-major order and produces independent storage on the destination.

use crate::{DType, Error, Layout, Result, Shape, WithDType};

// Keep the Rust variants and the names used by Python in one registry.
macro_rules! backend_ops {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        /// Operations with a device-level capability query. The dtype refers
        /// to the data operand, or the input labels for one-hot encoding.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum BackendOp { $($variant),+ }

        impl std::str::FromStr for BackendOp {
            type Err = Error;

            fn from_str(name: &str) -> Result<Self> {
                match name {
                    $($name => Ok(Self::$variant),)+
                    _ => Err(Error::UnknownBackendOp(name.to_owned())),
                }
            }
        }
    };
}

backend_ops! {
    Matmul => "matmul",
    LogSumExp => "log_sum_exp",
    Exp => "exp",
    Log => "log",
    Log1p => "log1p",
    Expm1 => "expm1",
    Sqrt => "sqrt",
    Recip => "recip",
    Rsqrt => "rsqrt",
    Norm => "norm",
    Dot => "dot",
    Mv => "mv",
    Pow => "pow",
    Powf => "powf",
    Elu => "elu",
    NormL1 => "norm_l1",
    Outer => "outer",
    LogicalNot => "logical_not",
    LogicalAnd => "logical_and",
    LogicalOr => "logical_or",
    LogicalXor => "logical_xor",
    Any => "any",
    All => "all",
    OneHot => "one_hot",
    OneHotFill => "one_hot_fill",
    Copy => "copy",
    Cast => "cast",
    IndexSelect => "index_select",
    Sum => "sum",
    MaskFill => "mask_fill",
    Pad => "pad",
    Full => "full",
    Arange => "arange",
    Gather => "gather",
    Scatter => "scatter",
    ScatterAdd => "scatter_add",
    IndexAdd => "index_add",
    SliceScatter => "slice_scatter",
    Embedding => "embedding",
    WhereCond => "where_cond",
    Minimum => "minimum",
    Maximum => "maximum",
    Clamp => "clamp",
    ClampMin => "clamp_min",
    ClampMax => "clamp_max",
    Square => "square",
    Floor => "floor",
    Ceil => "ceil",
    Round => "round",
    RoundTo => "round_to",
    Trunc => "trunc",
    Sign => "sign",
    IsNan => "is_nan",
    IsInf => "is_inf",
    IsFinite => "is_finite",
    ContainsNan => "contains_nan",
    MaskSelect => "mask_select",
    Argwhere => "argwhere",
    Nonzero => "nonzero",
    NanToNum => "nan_to_num",
    IsClose => "is_close",
    AllClose => "all_close",
    Mean => "mean",
    Min => "min",
    Max => "max",
    Var => "var",
    Std => "std",
    VarMean => "var_mean",
    StdMean => "std_mean",
    Prod => "prod",
    Cumsum => "cumsum",
    Cumprod => "cumprod",
    Cummin => "cummin",
    Cummax => "cummax",
}

/// Backend-owned allocations and layout-aware storage operations.
pub trait BackendStorage: Send + Sync + Sized + 'static {
    type Device: BackendDevice<Storage = Self>;

    fn dtype(&self) -> DType;

    fn device(&self) -> &Self::Device;

    fn try_clone(&self, layout: &Layout) -> Result<Self>;

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self>;

    /// Copy a logical view between devices of this backend. A backend must
    /// explicitly opt in, even if it only implements local copies.
    fn copy_to(&self, _layout: &Layout, _target: &Self::Device) -> Result<Self> {
        Err(Error::UnsupportedBackendOperation { op: "copy" })
    }
}

/// Allocation, execution capabilities and completion on a concrete device.
pub trait BackendDevice: Clone + Send + Sync + 'static {
    type Storage: BackendStorage<Device = Self>;

    /// Return false unless the backend implements the operation for this dtype.
    fn supports(&self, _op: BackendOp, _dtype: DType) -> bool {
        false
    }

    /// Wait for work on this device, propagating deferred errors.
    fn synchronize(&self) -> Result<()> {
        Err(Error::UnsupportedBackendOperation { op: "synchronize" })
    }

    fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage>;

    fn ones(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage>;

    fn storage_from_vec<T: WithDType>(&self, data: Vec<T>) -> Result<Self::Storage>;

    fn storage_from_slice<T: WithDType>(&self, data: &[T]) -> Result<Self::Storage>;
}
