// View and Op are passed by value from storage.rs. No shape data is staged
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

template<typename T>
__device__ void eval(T *out, const T *a, const T *b, View x, View y,
                     Index n, int op, double alpha, double beta) {
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += Index(blockDim.x) * gridDim.x) {
        const T u = a[x.at(i)];
        switch (op) {
            case 0: out[i] = u; break;
            case 1: out[i] = u + b[y.at(i)]; break;
            case 2: out[i] = u - b[y.at(i)]; break;
            case 3: out[i] = u * b[y.at(i)]; break;
            case 4: out[i] = u / b[y.at(i)]; break;
            case 5: out[i] = u * T(alpha) + T(beta); break;
            case 6: out[i] = -u; break;
            case 7: out[i] = fabs(u); break;
            case 8: out[i] = u + T(alpha); break;
            case 9: out[i] = u - T(alpha); break;
            case 10: out[i] = u * T(alpha); break;
            case 11: out[i] = u / T(alpha); break;
        }
    }
}

template<typename T>
__device__ void reduce(T *out, const T *a, View x, Index n, Index width,
                       Index inner, int mean) {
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
        if (!t) out[i] = mean ? partial[0] / double(width) : partial[0];
        __syncthreads();
    }
}

#define KERNELS(T, suffix, Other) \
extern "C" __global__ void eval_##suffix(T *out, const T *a, const T *b, \
    View x, View y, Index n, int op, double alpha, double beta) { \
    eval(out, a, b, x, y, n, op, alpha, beta); \
} \
extern "C" __global__ void reduce_##suffix(T *out, const T *a, View x, \
    Index n, Index width, Index inner, int mean) { \
    reduce(out, a, x, n, width, inner, mean); \
} \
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
