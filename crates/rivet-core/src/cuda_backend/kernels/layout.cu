// Views are passed by value from storage.rs. No shape data is staged
// in device memory. Dense views use rank zero and a base offset.
using Index = unsigned long long;
struct View {
    Index offset, rank, dims[32], strides[32];

    __device__ Index at(Index i) const {
        if (!rank) return offset + i;
        Index pos = offset;
        for (int d = int(rank) - 1; d >= 0; --d) {
            pos += (i % dims[d]) * strides[d];
            i /= dims[d];
        }
        return pos;
    }
};

#define KERNELS(T, suffix, Other) \
extern "C" __global__ void fold_##suffix(T *out, const T *a, View x, View y, Index n) { \
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; \
         i += Index(blockDim.x) * gridDim.x) atomicAdd(out + y.at(i), a[x.at(i)]); \
} \
extern "C" __global__ void cast_##suffix(Other *out, const T *a, View x, Index n) { \
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; \
         i += Index(blockDim.x) * gridDim.x) out[i] = Other(a[x.at(i)]); \
}

KERNELS(float, f32, double)
KERNELS(double, f64, float)
#undef KERNELS

#define DISCRETE_COPY(T, suffix) \
extern "C" __global__ void copy_##suffix(T *out, const T *a, const T *, View x, View, Index n, double, double) { \
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; \
         i += Index(blockDim.x) * gridDim.x) out[i] = a[x.at(i)]; \
}
DISCRETE_COPY(unsigned char, u8)
DISCRETE_COPY(long long, i64)
#undef DISCRETE_COPY

#define MASK_KERNELS(T, suffix) \
extern "C" __global__ void mask_cast_##suffix(T *out, const unsigned char *a, View x, Index n) { \
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; \
         i += Index(blockDim.x) * gridDim.x) out[i] = T(a[x.at(i)]); \
} \
extern "C" __global__ void select_##suffix(T *out, const T *a, const T *b, const unsigned char *mask, \
        View x, View y, View m, Index n) { \
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; \
         i += Index(blockDim.x) * gridDim.x) out[i] = mask[m.at(i)] ? a[x.at(i)] : b[y.at(i)]; \
}
MASK_KERNELS(float, f32)
MASK_KERNELS(double, f64)
#undef MASK_KERNELS
