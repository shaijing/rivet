use half::{bf16, f16};

/// The runtime element types supported by a Rivet tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    U8,
    U32,
    I16,
    I32,
    I64,
    BF16,
    F16,
    F32,
    F64,
}

impl DType {
    /// Stable name used by integration metadata and public bindings.
    pub const fn name(self) -> &'static str {
        match self {
            Self::U8 => "uint8",
            Self::U32 => "uint32",
            Self::I16 => "int16",
            Self::I32 => "int32",
            Self::I64 => "int64",
            Self::BF16 => "bfloat16",
            Self::F16 => "float16",
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }

    pub const fn size_in_bytes(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::I16 | Self::BF16 | Self::F16 => 2,
            Self::I64 | Self::F64 => 8,
        }
    }

    pub const fn is_int(self) -> bool {
        matches!(
            self,
            Self::U8 | Self::U32 | Self::I16 | Self::I32 | Self::I64
        )
    }

    pub const fn is_float(self) -> bool {
        !self.is_int()
    }
}

/// Maps a Rust scalar to its runtime dtype without requiring storage support.
pub trait WithDType: Copy + Send + Sync + 'static {
    const DTYPE: DType;
}

macro_rules! impl_with_dtype {
    ($ty:ty, $variant:ident) => {
        impl private::Sealed for $ty {}
        impl TensorElement for $ty {}
        impl WithDType for $ty {
            const DTYPE: DType = DType::$variant;
        }
    };
}

// Share the complete list between per-type implementations and backends
// that need to generate an exhaustive match over the same variants.
#[macro_export]
macro_rules! for_each_dtype {
    ($apply:ident) => {
        $crate::for_each_dtype!(@list $crate::apply_each_dtype, $apply);
    };
    (@list $callback:path $(, $apply:ident)?) => {
        $callback! {
            $($apply;)?
            u8: U8, u32: U32, i16: I16, i32: I32, i64: I64,
            bf16: BF16, f16: F16, f32: F32, f64: F64,
        }
    };
}
#[doc(hidden)]
#[macro_export]
macro_rules! apply_each_dtype {
    ($apply:ident; $($ty:ident: $variant:ident),+ $(,)?) => {
        $($apply!($ty, $variant);)+
    };
}
mod private {
    pub trait Sealed {}
}

/// Fixed-width tensor scalars with a valid bit pattern for every byte sequence.
pub trait TensorElement: WithDType + private::Sealed + bytemuck::Pod {}

for_each_dtype!(impl_with_dtype);
