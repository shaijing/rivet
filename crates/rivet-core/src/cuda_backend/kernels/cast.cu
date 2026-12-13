// NVRTC runs without toolkit headers. Half buffers hold the original 16 bits.
using Bits = unsigned short;
__device__ float read_f16(Bits bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}
__device__ Bits write_f16(double value) {
    Bits bits;
#ifdef RIVET_F16C
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(float(value)));
#else
    asm("cvt.rn.f16.f64 %0, %1;" : "=h"(bits) : "d"(value));
#endif
    return bits;
}
__device__ Bits write_bf16(float value) {
    unsigned bits = __float_as_uint(value);
    if (isnan(value)) return (bits >> 16) | 0x40;
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}
__device__ Bits write_bf16(double value) {
    // Match half::bf16::from_f64: retain the upper 20 fraction bits.
    if (!isfinite(value)) return write_bf16(float(value));
    return write_bf16(float(__longlong_as_double(__double_as_longlong(value) & ~0xffffffffULL)));
}

// Rust float-to-integer casts saturate and map NaN to zero.
template<typename T>
__device__ T integer_cast(double x, T lo, T hi) {
    if (isnan(x)) return 0;
    if (x <= double(lo)) return lo;
    if (x >= double(hi)) return hi;
    return T(x);
}

#define CAST(T, src, read, U, dst, convert) \
extern "C" __global__ void cast_to_##dst##_##src(U *out, const T *a, View x, Index n) { \
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; \
         i += Index(blockDim.x) * gridDim.x) { \
        const T raw = a[x.at(i)]; \
        const auto value = read; \
        out[i] = convert; \
    } \
}

#define STORAGE_KERNELS(T, src, read, one) \
extern "C" __global__ void ones_##src(T *out, Index n) { \
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; \
         i += Index(blockDim.x) * gridDim.x) out[i] = one; \
} \
CAST(T, src, read, unsigned char, u8, integer_cast<unsigned char>(value, 0, 255)) \
CAST(T, src, read, unsigned int, u32, integer_cast<unsigned int>(value, 0, 0xffffffffU)) \
CAST(T, src, read, short, i16, integer_cast<short>(value, -32768, 32767)) \
CAST(T, src, read, int, i32, integer_cast<int>(value, -2147483647 - 1, 2147483647)) \
CAST(T, src, read, long long, i64, integer_cast<long long>(value, -9223372036854775807LL - 1, 9223372036854775807LL)) \
CAST(T, src, read, Bits, f16, write_f16(value)) \
CAST(T, src, read, Bits, bf16, write_bf16(value)) \
CAST(T, src, read, float, f32, float(value)) \
CAST(T, src, read, double, f64, double(value))

STORAGE_KERNELS(unsigned char, u8, double(raw), 1)
STORAGE_KERNELS(unsigned int, u32, double(raw), 1)
STORAGE_KERNELS(short, i16, double(raw), 1)
STORAGE_KERNELS(int, i32, double(raw), 1)
STORAGE_KERNELS(long long, i64, double(raw), 1)
STORAGE_KERNELS(Bits, bf16, __uint_as_float(unsigned(raw) << 16), 0x3f80)
STORAGE_KERNELS(Bits, f16, read_f16(raw), 0x3c00)
STORAGE_KERNELS(float, f32, raw, 1)
STORAGE_KERNELS(double, f64, raw, 1)
#undef STORAGE_KERNELS
#undef CAST
