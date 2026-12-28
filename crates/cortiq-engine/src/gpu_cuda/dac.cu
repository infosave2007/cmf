// What a causal 1-D convolution stack needs beside its GEMMs
// (`gpu_cuda/dac.rs`): rows are time, [T][channels], f32.
typedef unsigned long long u64;

// Rows t0.. of y start as the bias.
extern "C" __global__ void dac_bias(float* __restrict__ y, const float* __restrict__ b, u64 n, int c)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = b[i % c];
}

// Overlap-add of a transposed convolution: raw [T][c][k] -> y [T s][c], the
// (k - s) rows past the end left out.
extern "C" __global__ void dac_ola(const float* __restrict__ raw, float* __restrict__ y, const float* __restrict__ b, u64 n, int c, int k, int s)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64 at = i / c;
    const int o = (int)(i % c);
    long long t = (long long)(at / s);
    float v = b[o];
    for (int j = (int)(at % s); j < k && t >= 0; j += s, t--) v += raw[((u64)t * c + o) * k + j];
    y[i] = v;
}

// x + sin^2(a x) * inv_b
extern "C" __global__ void dac_snake(const float* __restrict__ x, float* __restrict__ y, const float* __restrict__ a, const float* __restrict__ ib, u64 n, int c)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i], q = sinf(a[i % c] * v);
    y[i] = v + q * q * ib[i % c];
}

extern "C" __global__ void dac_add(float* __restrict__ x, const float* __restrict__ y, u64 n)
{
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
