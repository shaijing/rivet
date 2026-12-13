// Preserve IEEE comparison semantics for signed zero, infinities and NaNs.
#define COMPARE_KERNEL(T, suffix, name, op, rhs)                             \
extern "C" __global__ void name##_##suffix(                            \
        unsigned char *out, const T *a, const T *b, View x, View y,         \
        Index n, double alpha, double beta) {                                \
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n;      \
         i += Index(blockDim.x) * gridDim.x)                                 \
        out[i] = a[x.at(i)] op (rhs);                                        \
}

#define COMPARE_PAIR(T, suffix, name, op)                                    \
    COMPARE_KERNEL(T, suffix, name, op, b[y.at(i)])                          \
    COMPARE_KERNEL(T, suffix, name##_scalar, op, T(alpha))

#define COMPARISONS(T, suffix)                                               \
    COMPARE_PAIR(T, suffix, eq, ==)                                          \
    COMPARE_PAIR(T, suffix, ne, !=)                                          \
    COMPARE_PAIR(T, suffix, lt, <)                                           \
    COMPARE_PAIR(T, suffix, le, <=)                                          \
    COMPARE_PAIR(T, suffix, gt, >)                                           \
    COMPARE_PAIR(T, suffix, ge, >=)

COMPARISONS(float, f32)
COMPARISONS(double, f64)

#undef COMPARISONS
#undef COMPARE_PAIR
#undef COMPARE_KERNEL

// The extrema pullback splits the seed across all tied NaN positions.
#define EQUAL_NAN(T, suffix)                                                 \
extern "C" __global__ void cmp_equal_nan_##suffix(                           \
        unsigned char *out, const T *a, const T *b, View x, View y,         \
        Index n, double alpha, double beta) {                                \
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n;      \
         i += Index(blockDim.x) * gridDim.x) {                               \
        const T lhs = a[x.at(i)], rhs = b[y.at(i)];                          \
        out[i] = lhs == rhs || (isnan(lhs) && isnan(rhs));                   \
    }                                                                        \
}

EQUAL_NAN(float, f32)
EQUAL_NAN(double, f64)
#undef EQUAL_NAN
