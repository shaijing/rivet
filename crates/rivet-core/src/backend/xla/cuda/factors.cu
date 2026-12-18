// Column-major result packing for cuSOLVER. Mode 0 clears POTRF's upper
// triangle, mode 1 extracts R before ORGQR and mode 2 expands GETRF.
template<typename T>
__device__ void pack(int mode, int m, int n, T *a, T *p, T *l, T *u, const int *piv) {
    const long long k = m < n ? m : n;
    const long long start = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    if (mode == 0) {
        for (long long i = start; i < (long long)m * n; i += stride)
            if (i % m < i / m) a[i] = 0;
        return;
    }
    for (long long i = start; i < k * n; i += stride) {
        const long long row = i % k, col = i / k;
        u[i] = row <= col ? a[row + col * m] : 0;
    }
    if (mode == 1) return;
    for (long long i = start; i < k * m; i += stride) {
        const long long row = i % m, col = i / m;
        l[i] = row > col ? a[i] : T(row == col);
    }
    // P is pre-zeroed. Undo LAPACK's one-based swaps for each column.
    for (long long col = start; col < m; col += stride) {
        int row = int(col);
        for (int j = int(k) - 1; j >= 0; --j) {
            int other = piv[j] - 1;
            row = row == j ? other : row == other ? j : row;
        }
        if (row >= 0 && row < m) p[row + col * m] = 1;
    }
}

extern "C" __global__ void pack_f32(int mode, int m, int n, float *a,
        float *p, float *l, float *u, const int *piv) {
    pack(mode, m, n, a, p, l, u, piv);
}
extern "C" __global__ void pack_f64(int mode, int m, int n, double *a,
        double *p, double *l, double *u, const int *piv) {
    pack(mode, m, n, a, p, l, u, piv);
}
