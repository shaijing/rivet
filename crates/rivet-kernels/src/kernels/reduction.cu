// Each block reduces a strided row. The host submits 256 threads per block.
template<typename T, bool Mean>
__device__ void reduce_sum(T *out, const T *a, View x, Index n, Index width, Index inner) {
    __shared__ double partial[256];
    const unsigned t = threadIdx.x;
    for (Index i = blockIdx.x; i < n; i += gridDim.x) {
        const Index base = (i / inner) * width * inner + i % inner;
        double sum = 0;
        for (Index j = t; j < width; j += blockDim.x)
            sum += a[x.at(base + j * inner)];
        partial[t] = sum;
        __syncthreads();
        for (unsigned k = blockDim.x / 2; k; k >>= 1) {
            if (t < k) partial[t] += partial[t + k];
            __syncthreads();
        }
        if (!t) out[i] = Mean ? partial[0] / double(width) : partial[0];
        __syncthreads();
    }
}

template<typename T>
struct Extreme {
    T value;
    Index position;
};

// A NaN takes precedence over every number. Equal values (including signed
// zeros) and pairs of NaNs use the first logical position across all lanes.
template<bool Minimum, typename T>
__device__ Extreme<T> choose_extreme(Extreme<T> a, Extreme<T> b) {
    if (isnan(a.value) != isnan(b.value)) return isnan(a.value) ? a : b;
    if (a.value == b.value || isnan(a.value)) return a.position < b.position ? a : b;
    const bool take_a = Minimum ? a.value < b.value : a.value > b.value;
    return take_a ? a : b;
}

template<bool Minimum, bool ReturnIndex, typename T, typename Out>
__device__ void reduce_extreme(Out *out, const T *a, View x, Index n, Index width, Index inner) {
    __shared__ Extreme<T> partial[256];
    const unsigned t = threadIdx.x;
    for (Index i = blockIdx.x; i < n; i += gridDim.x) {
        const Index base = (i / inner) * width * inner + i % inner;
        if (t < width) {
            Extreme<T> best = {a[x.at(base + t * inner)], t};
            for (Index j = t + blockDim.x; j < width; j += blockDim.x) {
                Extreme<T> next = {a[x.at(base + j * inner)], j};
                best = choose_extreme<Minimum>(best, next);
            }
            partial[t] = best;
        }
        __syncthreads();
        for (unsigned k = blockDim.x / 2; k; k >>= 1) {
            if (t < k && t + k < width)
                partial[t] = choose_extreme<Minimum>(partial[t], partial[t + k]);
            __syncthreads();
        }
        if (!t) {
            if (ReturnIndex) out[i] = partial[0].position;
            else out[i] = partial[0].value;
        }
        __syncthreads();
    }
}

#define SUM_KERNEL(name, T, suffix, mean) \
extern "C" __global__ void name##_##suffix(T *out, const T *a, View x, \
    Index n, Index width, Index inner) { \
    reduce_sum<T, mean>(out, a, x, n, width, inner); \
}

#define EXTREME_KERNEL(name, T, suffix, Out, minimum, indices) \
extern "C" __global__ void name##_##suffix(Out *out, const T *a, View x, \
    Index n, Index width, Index inner) { \
    reduce_extreme<minimum, indices>(out, a, x, n, width, inner); \
}

#define REDUCTIONS(T, suffix) \
    SUM_KERNEL(sum, T, suffix, false) \
    SUM_KERNEL(mean, T, suffix, true) \
    EXTREME_KERNEL(min, T, suffix, T, true, false) \
    EXTREME_KERNEL(max, T, suffix, T, false, false) \
    EXTREME_KERNEL(argmin, T, suffix, long long, true, true) \
    EXTREME_KERNEL(argmax, T, suffix, long long, false, true)

REDUCTIONS(float, f32)
REDUCTIONS(double, f64)

#undef REDUCTIONS
#undef EXTREME_KERNEL
#undef SUM_KERNEL
