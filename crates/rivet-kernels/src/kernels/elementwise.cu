// The host passes scalar parameters as doubles. Arithmetic executes in the
// input type, including the intermediate used by decimal rounding.
template<typename T>
__device__ T decimal_round(T value, T scale, double decimals) {
    if (decimals < 0) return rint(value / scale) * scale;
    if (decimals == 0) return rint(value);
    T scaled = value * scale;
    return isfinite(scaled) ? rint(scaled) / scale : value;
}

// Match CPU extrema for a single NaN and for ties between signed zeros.
template<typename T>
__device__ T pair_extreme(T lhs, T rhs, bool minimum) {
    if (isnan(lhs)) return rhs;
    if (isnan(rhs)) return lhs;
    if (lhs == rhs) return bool(signbit(lhs)) == minimum ? lhs : rhs;
    return (minimum ? lhs < rhs : lhs > rhs) ? lhs : rhs;
}

#define ELEMENTWISE_KERNEL(T, suffix, name, expr) \
extern "C" __global__ void name##_##suffix(T *out, const T *a, const T *b, \
    View x, View y, Index n, double alpha, double beta) { \
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; \
         i += Index(blockDim.x) * gridDim.x) { \
        const T u = a[x.at(i)]; \
        out[i] = (expr); \
    } \
}

#define ELEMENTWISE(T, suffix) \
    ELEMENTWISE_KERNEL(T, suffix, copy, u) \
    ELEMENTWISE_KERNEL(T, suffix, add, u + b[y.at(i)]) \
    ELEMENTWISE_KERNEL(T, suffix, sub, u - b[y.at(i)]) \
    ELEMENTWISE_KERNEL(T, suffix, mul, u * b[y.at(i)]) \
    ELEMENTWISE_KERNEL(T, suffix, div, u / b[y.at(i)]) \
    ELEMENTWISE_KERNEL(T, suffix, minimum, pair_extreme(u, b[y.at(i)], true)) \
    ELEMENTWISE_KERNEL(T, suffix, maximum, pair_extreme(u, b[y.at(i)], false)) \
    ELEMENTWISE_KERNEL(T, suffix, add_scalar, u + T(alpha)) \
    ELEMENTWISE_KERNEL(T, suffix, sub_scalar, u - T(alpha)) \
    ELEMENTWISE_KERNEL(T, suffix, mul_scalar, u * T(alpha)) \
    ELEMENTWISE_KERNEL(T, suffix, div_scalar, u / T(alpha)) \
    ELEMENTWISE_KERNEL(T, suffix, minimum_scalar, pair_extreme(u, T(alpha), true)) \
    ELEMENTWISE_KERNEL(T, suffix, maximum_scalar, pair_extreme(u, T(alpha), false)) \
    ELEMENTWISE_KERNEL(T, suffix, affine, u * T(alpha) + T(beta)) \
    ELEMENTWISE_KERNEL(T, suffix, neg, -u) \
    ELEMENTWISE_KERNEL(T, suffix, abs, fabs(u)) \
    ELEMENTWISE_KERNEL(T, suffix, exp, exp(u)) \
    ELEMENTWISE_KERNEL(T, suffix, log, log(u)) \
    ELEMENTWISE_KERNEL(T, suffix, log1p, log1p(u)) \
    ELEMENTWISE_KERNEL(T, suffix, expm1, expm1(u)) \
    ELEMENTWISE_KERNEL(T, suffix, sqrt, sqrt(u)) \
    ELEMENTWISE_KERNEL(T, suffix, recip, T(1) / u) \
    ELEMENTWISE_KERNEL(T, suffix, rsqrt, T(1) / sqrt(u)) \
    ELEMENTWISE_KERNEL(T, suffix, floor, floor(u)) \
    ELEMENTWISE_KERNEL(T, suffix, ceil, ceil(u)) \
    ELEMENTWISE_KERNEL(T, suffix, trunc, trunc(u)) \
    ELEMENTWISE_KERNEL(T, suffix, sign, (u == 0 || isnan(u)) ? u : copysign(T(1), u)) \
    ELEMENTWISE_KERNEL(T, suffix, round_to, decimal_round(u, T(alpha), beta))

ELEMENTWISE(float, f32)
ELEMENTWISE(double, f64)
#undef ELEMENTWISE
#undef ELEMENTWISE_KERNEL
