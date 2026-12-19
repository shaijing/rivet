/// Floating-point element contract for model-oriented math kernels.
///
/// The backend computes transcendental operations in `f64` and casts back to
/// the storage dtype. This gives all supported floating dtypes one explicit
/// implementation while preserving the tensor's dtype at the API boundary.
pub trait FloatElement: Copy + Send + Sync + 'static {
    fn to_f64(self) -> f64;
    fn from_f64(value: f64) -> Self;
}

macro_rules! impl_float_element {
    ($ty:ty) => {
        impl FloatElement for $ty {
            fn to_f64(self) -> f64 {
                self as f64
            }

            fn from_f64(value: f64) -> Self {
                value as $ty
            }
        }
    };
}

impl_float_element!(f32);
impl_float_element!(f64);

impl FloatElement for half::f16 {
    fn to_f64(self) -> f64 {
        self.to_f64()
    }

    fn from_f64(value: f64) -> Self {
        Self::from_f64(value)
    }
}

impl FloatElement for half::bf16 {
    fn to_f64(self) -> f64 {
        self.to_f64()
    }

    fn from_f64(value: f64) -> Self {
        Self::from_f64(value)
    }
}
