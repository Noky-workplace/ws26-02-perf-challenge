// LegacyFlow in CUDA, FP64 throughout.
//   1. Worker threads copy the grid into pinned memory and upload it while the GPU does attention.
//   2. Attention runs in blocks of query rows, so the full N x N matrix is never stored.
//   3. Diffusion does up to 4 steps per pass over the grid.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "pack.h"

typedef long long i64;
static char g_err[256];
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    snprintf(g_err, sizeof g_err, "line %d: %s", __LINE__, cudaGetErrorString(e_)); return -1; } } while (0)
#define BL(x) do { int e_ = (int)(x); if (e_ != 0) { \
    snprintf(g_err, sizeof g_err, "line %d: cuBLAS error %d", __LINE__, e_); return -1; } } while (0)

// ---------------------------------------------------------------- attention
// P1 is P with a column of ones, so one product gives both the weighted sum and the total weight.
__global__ void add_ones(const double* __restrict__ P, double* __restrict__ P1, int N, int D) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (i64)N * (D + 1)) return;
    int n = (int)(i / (D + 1)), d = (int)(i % (D + 1));
    P1[i] = d < D ? P[(i64)n * D + d] : 1.0;
}

// The same matrix stored the other way round: one column per feature.
__global__ void add_ones_t(const double* __restrict__ P, double* __restrict__ P1, int N, int D) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (i64)N * (D + 1)) return;
    int d = (int)(i / N), n = (int)(i % N);
    P1[i] = d < D ? P[(i64)n * D + d] : 1.0;
}

__global__ void row_norm2(const double* __restrict__ X, double* __restrict__ out, int N, int D) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    double s = 0;
    for (int d = 0; d < D; ++d) { double v = X[(i64)n * D + d]; s += v * v; }
    out[n] = s;
}

// Largest score of each query. Only needed when exp(score) could overflow.
__global__ void row_max(const double* __restrict__ S, double* __restrict__ mx, int N, i64 rs, i64 js) {
    __shared__ double part[256];
    int r = blockIdx.x, t = threadIdx.x;
    double m = -INFINITY;
    for (int j = t; j < N; j += 256) m = fmax(m, S[r * rs + j * js]);
    part[t] = m;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
        if (t < h) part[t] = fmax(part[t], part[t + h]);
        __syncthreads();
    }
    if (t == 0) mx[r] = part[0];
}

__global__ void exp_scores(double* __restrict__ S, const double* __restrict__ mx, int N, int rows, int shift, int by_row) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (i64)N * rows) return;
    S[i] = exp(shift ? S[i] - mx[by_row ? i / N : i % rows] : S[i]);
}

// One block per query: exp() of its scores in place, and their total.
__global__ void exp_total(double* __restrict__ S, const double* __restrict__ mx, double* __restrict__ total, int N, int shift) {
    __shared__ double part[256];
    int r = blockIdx.x, t = threadIdx.x;
    double* s = S + (i64)r * N;
    double m = shift ? mx[r] : 0.0, sum = 0;
    for (int j = t; j < N; j += 256) { double e = exp(s[j] - m); s[j] = e; sum += e; }
    part[t] = sum;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
        if (t < h) part[t] += part[t + h];
        __syncthreads();
    }
    if (t == 0) total[r] = part[0];
}

// The same, but added to the totals so far. No shift.
__global__ void exp_total_add(double* __restrict__ S, double* __restrict__ total, int nk) {
    __shared__ double part[256];
    int r = blockIdx.x, t = threadIdx.x;
    double* s = S + (i64)r * nk;
    double sum = 0;
    for (int j = t; j < nk; j += 256) { double e = exp(s[j]); s[j] = e; sum += e; }
    part[t] = sum;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
        if (t < h) part[t] += part[t + h];
        __syncthreads();
    }
    if (t == 0) total[r] += part[0];
}

__global__ void row_energy2(const double* __restrict__ U, const double* __restrict__ total, double* __restrict__ E,
                            int rows, int D, int rs, int ds) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    double w = 1.0 / total[r], s = 0;
    for (int d = 0; d < D; ++d) { double v = U[(i64)r * rs + (i64)d * ds] * w; s += v * v; }
    E[r] = s;
}

__global__ void row_energy(const double* __restrict__ U, double* __restrict__ E, int rows, int D, int rs, int ds) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const double* u = U + (i64)r * rs;
    double w = 1.0 / u[(i64)D * ds], s = 0;
    for (int d = 0; d < D; ++d) { double v = u[(i64)d * ds] * w; s += v * v; }
    E[r] = s;
}

__global__ void deposit(const i64* __restrict__ c, const double* __restrict__ E, double* grid, int N, int W) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N) atomicAdd(&grid[c[2 * n] * W + c[2 * n + 1]], E[n]);
}

// The same, only for particles in grid rows lo <= row < hi.
__global__ void deposit_rows(const i64* __restrict__ c, const double* __restrict__ E, double* grid, int N, int W, int lo, int hi) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N && c[2 * n] >= lo && c[2 * n] < hi) atomicAdd(&grid[c[2 * n] * W + c[2 * n + 1]], E[n]);
}

// ---------------------------------------------------------------- diffusion
// -0.1 tanh(u) + 0.05 sin(u). For |u| <= 2 an odd polynomial is within 1.3e-11 of it.
__device__ __forceinline__ double react(double u) {
    if (fabs(u) > 2.0) return -0.1 * tanh(u) + 0.05 * sin(u);
    double t = u * u, p = 1.8960683850452404e-11;
    p = fma(p, t, -6.53525495409291e-10);
    p = fma(p, t, 1.0410266833054651e-08);
    p = fma(p, t, -1.0213578112351868e-07);
    p = fma(p, t, 6.956899408339206e-07);
    p = fma(p, t, -3.530704356546379e-06);
    p = fma(p, t, 1.4084363196034926e-05);
    p = fma(p, t, -4.6418206312220985e-05);
    p = fma(p, t, 0.00013312571377957204);
    p = fma(p, t, -0.00035003213064444775);
    p = fma(p, t, 0.0008815038816771379);
    p = fma(p, t, -0.0021851129320690043);
    p = fma(p, t, 0.005386536345611167);
    p = fma(p, t, -0.012916624063307723);
    p = fma(p, t, 0.024999998026545414);
    p = fma(p, t, -0.04999999998463105);
    return p * u;
}

__device__ __forceinline__ int wrap(int i, int n) {
    while (i < 0) i += n;
    while (i >= n) i -= n;
    return i;
}

// Each block owns a BX x BY tile. It loads the tile plus a border of T cells on every side
// (wrapping around the grid), then does T steps. The valid area shrinks by one cell per step,
// so after T steps exactly the tile itself is correct.
const int BX = 64, BY = 32, THREADS = 256;
template <int T>
__global__ void steps_kernel(const double* __restrict__ src, double* __restrict__ dst, int H, int W, double dt) {
    const int SX = BX + 2 * T, SY = BY + 2 * T;
    __shared__ double buf[2][SY * SX];
    int x0 = blockIdx.x * BX, y0 = blockIdx.y * BY, t = threadIdx.x;
    for (int i = t; i < SX * SY; i += THREADS)
        buf[0][i] = src[(i64)wrap(y0 - T + i / SX, H) * W + wrap(x0 - T + i % SX, W)];
    __syncthreads();
    for (int s = 1; s <= T; ++s) {
        const double* a = buf[(s - 1) & 1];
        double* b = buf[s & 1];
        int nx = SX - 2 * s, ny = SY - 2 * s;
        for (int i = t; i < nx * ny; i += THREADS) {
            int k = (s + i / nx) * SX + s + i % nx;
            double u = a[k];
            double lap = a[k - 1] + a[k + 1] + a[k - SX] + a[k + SX] - 4.0 * u;
            b[k] = u + dt * (0.2 * lap + react(u));
        }
        __syncthreads();
    }
    const double* r = buf[T & 1];
    for (int i = t; i < BX * BY; i += THREADS) {
        int y = i / BX, x = i % BX;
        if (y0 + y < H && x0 + x < W) dst[(i64)(y0 + y) * W + x0 + x] = r[(y + T) * SX + x + T];
    }
}

// The same function in FP32, for |u| <= 2 only. Error including rounding is below 7e-9.
// It is multiplied by dt and added to an FP64 value, so errors add up to at most
// about 7e-9 * dt * steps.
__device__ __forceinline__ float react32(float u) {
    float x = fmaf(0.5f * u, u, -1.0f), p = -5.88246621e-06f;
    p = fmaf(p, x, 1.31396682e-05f);
    p = fmaf(p, x, -1.02320682e-05f);
    p = fmaf(p, x, 2.28553781e-05f);
    p = fmaf(p, x, -7.4949603e-05f);
    p = fmaf(p, x, 0.000167415143f);
    p = fmaf(p, x, -0.000359618483f);
    p = fmaf(p, x, 0.00080326997f);
    p = fmaf(p, x, -0.00179683475f);
    p = fmaf(p, x, 0.00395104522f);
    p = fmaf(p, x, -0.00759140821f);
    p = fmaf(p, x, 0.00730780186f);
    p = fmaf(p, x, -0.0278955456f);
    return p * u;
}

// Threads form an SX x R rectangle and walk down the rows, so no divisions are needed.
// Only rows lo <= row < hi are updated. They may be outside 0..H-1 and then wrap around.
template <int T, int SX, int SY, int THR>
__global__ void tile_kernel(const double* __restrict__ src, double* __restrict__ dst, int H, int W, double dt, int lo, int hi) {
    const int R = THR / SX, BX_ = SX - 2 * T, BY_ = SY - 2 * T;
    __shared__ double buf[2][SY * SX];
    const int x = threadIdx.x % SX, ty = threadIdx.x / SX;
    const int x0 = blockIdx.x * BX_ - T, y0 = lo + blockIdx.y * BY_ - T;
    const int gx = wrap(x0 + x, W);
    for (int y = ty; y < SY; y += R) buf[0][y * SX + x] = src[(i64)wrap(y0 + y, H) * W + gx];
    __syncthreads();
    const double cu = 1.0 - 0.8 * dt, cn = 0.2 * dt;
    for (int s = 1; s <= T; ++s) {
        const double* a = buf[(s - 1) & 1];
        double* b = buf[s & 1];
        if (x >= s && x < SX - s)
            for (int y = ty; y < SY; y += R) {
                if (y < s || y >= SY - s) continue;
                int k = y * SX + x;
                double u = a[k];
                double sum = a[k - 1] + a[k + 1] + a[k - SX] + a[k + SX];
                double r = fabs(u) <= 2.0 ? (double)react32((float)u) : -0.1 * tanh(u) + 0.05 * sin(u);
                b[k] = fma(cu, u, fma(cn, sum, dt * r));
            }
        __syncthreads();
    }
    if (x < T || x >= SX - T || x0 + x >= W) return;
    const double* r = buf[T & 1];
    for (int y = ty; y < SY; y += R)
        if (y >= T && y < SY - T && y0 + y < hi) dst[(i64)wrap(y0 + y, H) * W + x0 + x] = r[y * SX + x];
}

// react32 for |u| <= WARM. Above 2 the values are large, so FP32 tanh and sin are accurate enough.
const double WARM = 4.0;
__device__ __forceinline__ float react_warm(float u) {
    return fabsf(u) <= 2.0f ? react32(u) : fmaf(-0.1f, tanhf(u), 0.05f * sinf(u));
}

// The grid stays in FP64. During one pass a tile keeps its start values u0 and only the change since
// then, v = u - u0, in FP32:
//     v' = v + dt * (0.2 * (lap(u0) + lap(v)) + react(u0 + v))
// v is small compared with u0, so its rounding is small too. lap(u0) is computed once in FP64.
// Tiles with a value above WARM do the same steps in FP64 instead.
template <int T, int SX, int SY, int THR>
__global__ void delta_kernel(const double* __restrict__ src, double* __restrict__ dst, int H, int W, double dt,
                             int lo, int hi, int allow32) {
    const int R = THR / SX, C = SY / R, CELLS = SX * SY, BX_ = SX - 2 * T, BY_ = SY - 2 * T;
    __shared__ double a[2 * CELLS];          // two FP64 grids, or four FP32 grids
    float* f = (float*)a;
    const float *c0 = f + 2 * CELLS, *uf = f + 3 * CELLS;
    const int x = threadIdx.x % SX, ty = threadIdx.x / SX;
    const int x0 = blockIdx.x * BX_ - T, y0 = lo + blockIdx.y * BY_ - T;
    const int gx = wrap(x0 + x, W);
    int hot = !allow32;
    for (int y = ty; y < SY; y += R) {
        double u = src[(i64)wrap(y0 + y, H) * W + gx];
        a[y * SX + x] = u;
        hot |= !(fabs(u) <= WARM);
    }
    const bool outside = x < T || x >= SX - T || x0 + x >= W;
    if (__syncthreads_or(hot)) {
        const double cu = 1.0 - 0.8 * dt, cn = 0.2 * dt;
        for (int s = 1; s <= T; ++s) {
            const double* p = a + ((s - 1) & 1) * CELLS;
            double* q = a + (s & 1) * CELLS;
            if (x >= s && x < SX - s)
                for (int y = ty; y < SY; y += R) {
                    if (y < s || y >= SY - s) continue;
                    int k = y * SX + x;
                    double u = p[k], sum = p[k - 1] + p[k + 1] + p[k - SX] + p[k + SX];
                    double r = fabs(u) <= 2.0 ? (double)react32((float)u) : -0.1 * tanh(u) + 0.05 * sin(u);
                    q[k] = fma(cu, u, fma(cn, sum, dt * r));
                }
            __syncthreads();
        }
        if (outside) return;
        const double* p = a + (T & 1) * CELLS;
        for (int y = ty; y < SY; y += R)
            if (y >= T && y < SY - T && y0 + y < hi) dst[(i64)wrap(y0 + y, H) * W + x0 + x] = p[y * SX + x];
        return;
    }
    const float dtf = (float)dt, cn = (float)(0.2 * dt), cv = (float)(1.0 - 0.8 * dt);
    float low[C];                            // u0 - (float)u0
    for (int y = ty, i = 0; y < SY; y += R, ++i) {
        int k = y * SX + x;
        double u = a[k], l = 0;
        if (x >= 1 && x < SX - 1 && y >= 1 && y < SY - 1) l = a[k - 1] + a[k + 1] + a[k - SX] + a[k + SX] - 4.0 * u;
        float h = (float)u;
        low[i] = (float)(u - (double)h);
        f[3 * CELLS + k] = h;
        f[2 * CELLS + k] = cn * (float)l;
    }
    __syncthreads();
    for (int y = ty; y < SY; y += R) f[y * SX + x] = 0;
    __syncthreads();
    for (int s = 1; s <= T; ++s) {
        const float* p = f + ((s - 1) & 1) * CELLS;
        float* q = f + (s & 1) * CELLS;
        if (x >= s && x < SX - s)
            for (int y = ty; y < SY; y += R) {
                if (y < s || y >= SY - s) continue;
                int k = y * SX + x;
                float v = p[k], sum = (p[k - 1] + p[k + 1]) + (p[k - SX] + p[k + SX]);
                q[k] = fmaf(cv, v, fmaf(cn, sum, fmaf(dtf, react_warm(uf[k] + v), c0[k])));
            }
        __syncthreads();
    }
    if (outside) return;
    const float* p = f + (T & 1) * CELLS;
    for (int y = ty, i = 0; y < SY; y += R, ++i)
        if (y >= T && y < SY - T && y0 + y < hi) {
            int k = y * SX + x;
            dst[(i64)wrap(y0 + y, H) * W + x0 + x] = (double)uf[k] + ((double)low[i] + (double)p[k]);
        }
}

// One step straight from GPU memory, for comparison.
__global__ void direct_kernel(const double* __restrict__ src, double* __restrict__ dst, int H, int W, double dt) {
    int c = blockIdx.x * 128 + threadIdx.x, r = blockIdx.y;
    if (c >= W) return;
    const double cu = 1.0 - 0.8 * dt, cn = 0.2 * dt;
    i64 row = (i64)r * W;
    double u = src[row + c];
    double sum = src[row + (c == 0 ? W - 1 : c - 1)] + src[row + (c == W - 1 ? 0 : c + 1)] +
                 src[(i64)(r == 0 ? H - 1 : r - 1) * W + c] + src[(i64)(r == H - 1 ? 0 : r + 1) * W + c];
    double q = fabs(u) <= 2.0 ? (double)react32((float)u) : -0.1 * tanh(u) + 0.05 * sin(u);
    dst[row + c] = fma(cu, u, fma(cn, sum, dt * q));
}

// ---------------------------------------------------------------- packed transfers
// Grid values are sent as 32-bit fixed point in chunks of CHN values. Rounding changes a value by at
// most 2^-31 on the way in (|u| < 2) and 2^-30 on the way out (|u| < 4). A chunk with a larger value
// is sent as plain FP64 instead.
__global__ void unpack(const int* __restrict__ q, const int* __restrict__ raw, double* __restrict__ g, i64 n, i64 first) {
    i64 i = first + (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !raw[i / CHN]) g[i] = q[i] * (1.0 / IN_ONE);
}

__global__ void pack(const double* __restrict__ g, int* __restrict__ q, int* __restrict__ raw, i64 n, i64 first) {
    i64 i = first + (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double u = g[i];
    if (!(fabs(u) < OUT_MAX - 1e-6)) { raw[i / CHN] = 1; q[i] = 0; }
    else q[i] = (int)rint(u * OUT_ONE);
}

// ---------------------------------------------------------------- host side
struct Buf {  // grows when needed, never shrinks
    void* p = nullptr; size_t cap = 0; bool host = false;
    int need(size_t bytes) {
        if (bytes <= cap) return 0;
        if (p) { if (host) CU(cudaFreeHost(p)); else CU(cudaFree(p)); p = nullptr; cap = 0; }
        if (host) CU(cudaHostAlloc(&p, bytes, cudaHostAllocDefault)); else CU(cudaMalloc(&p, bytes));
        cap = bytes;
        return 0;
    }
    double* d() const { return (double*)p; }
};
static Buf h_small, h_grid, h_scalar, dP, dP1, dM, dC, dQ, dS, dU, dE, dMx, dNorm, dG[2], h_pack, h_raw, dPack, dRaw, dTot, h_pack2, h_raw2, dPack2, dRaw2;
static cudaStream_t s_main, s_up, s_down;
static cublasHandle_t blas;
static bool ready = false;
static double g_link = 0;  // GB/s from the GPU to the CPU
static int ROWS = 1024, g_diff = 0, g_prof = 0, g_sum = 0, g_group = 1, g_band = 288;
static int g_pack = -1;  // bit 0: pack the upload, bit 1: pack the download, -1: decide from the link speed
static double g_ms[8];  // copy_in, setup, scores, exp, sum, energy, diffusion, copy_out
static double g_t0;
static void mark(int k) {
    if (!g_prof) return;
    cudaStreamSynchronize(s_up); cudaStreamSynchronize(s_main);
    double t = omp_get_wtime();
    if (k >= 0) g_ms[k] += (t - g_t0) * 1e3;
    g_t0 = t;
}

static unsigned blocks(i64 n, int per) { return (unsigned)((n + per - 1) / per); }

static int setup() {
    if (ready) return 0;
    h_small.host = h_grid.host = h_scalar.host = h_pack.host = h_raw.host = h_pack2.host = h_raw2.host = true;
    CU(cudaStreamCreate(&s_main));
    CU(cudaStreamCreate(&s_up));
    CU(cudaStreamCreate(&s_down));
    BL(cublasCreate(&blas));
    BL(cublasSetStream(blas, s_main));
    // Time a 4 MB copy back from the GPU. The two V100 PCIe cards differ by 4x here.
    void *a = nullptr, *b = nullptr;
    const size_t len = (size_t)4 << 20;
    CU(cudaMalloc(&a, len));
    CU(cudaHostAlloc(&b, len, cudaHostAllocDefault));
    for (int k = 0; k < 3; ++k) {
        CU(cudaStreamSynchronize(s_main));
        double t = omp_get_wtime();
        CU(cudaMemcpyAsync(b, a, len, cudaMemcpyDeviceToHost, s_main));
        CU(cudaStreamSynchronize(s_main));
        g_link = std::max(g_link, len / (omp_get_wtime() - t) / 1e9);
    }
    CU(cudaFree(a));
    CU(cudaFreeHost(b));
    ready = true;
    return 0;
}

static int attention(int N, int D) {
    double one = 1.0, zero = 0.0, scale = 1.0 / sqrt((double)D);
    if (dQ.need((size_t)N * D * 8) || dP1.need((size_t)N * (D + 1) * 8) || dE.need((size_t)N * 8) ||
        dS.need((size_t)N * std::min(N, ROWS) * 8) || dU.need((size_t)ROWS * (D + 1) * 8) || dMx.need(ROWS * 8) || dTot.need(ROWS * 8) ||
        dNorm.need((size_t)2 * N * 8) || h_scalar.need(4 * 8)) return -1;
    double *P = dP.d(), *Q = dQ.d(), *S = dS.d(), *E = dE.d();
    if (g_sum) add_ones_t<<<blocks((i64)N * (D + 1), 256), 256, 0, s_main>>>(P, dP1.d(), N, D);
    else add_ones<<<blocks((i64)N * (D + 1), 256), 256, 0, s_main>>>(P, dP1.d(), N, D);
    // Row-major P is column-major P^T, and the same for M, so this is (P M)^T = M^T P^T.
    BL(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, D, N, D, &one, dM.d(), D, P, D, &zero, Q, D));
    // |score| <= |q| |p| / sqrt(D). If that is under 600, exp() is safe without subtracting the max.
    row_norm2<<<blocks(N, 256), 256, 0, s_main>>>(Q, dNorm.d(), N, D);
    row_norm2<<<blocks(N, 256), 256, 0, s_main>>>(P, dNorm.d() + N, N, D);
    int iq, ip;
    BL(cublasIdamax(blas, N, dNorm.d(), 1, &iq));
    BL(cublasIdamax(blas, N, dNorm.d() + N, 1, &ip));
    CU(cudaMemcpyAsync(h_scalar.d(), dNorm.d() + iq - 1, 8, cudaMemcpyDeviceToHost, s_main));
    CU(cudaMemcpyAsync(h_scalar.d() + 1, dNorm.d() + N + ip - 1, 8, cudaMemcpyDeviceToHost, s_main));
    CU(cudaStreamSynchronize(s_main));
    mark(1);
    int shift = !(sqrt(h_scalar.d()[0]) * sqrt(h_scalar.d()[1]) * scale < 600.0);
    for (int r0 = 0; r0 < N; r0 += ROWS) {
        int b = std::min(ROWS, N - r0);
        // g_sum == 2 keeps one column per key, the others one column per query.
        const bool by_row = g_sum != 2;
        if (g_sum >= 3) {
            BL(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, b, D, &scale, P, D, Q + (i64)r0 * D, D, &zero, S, N));
            mark(2);
            if (shift) row_max<<<b, 256, 0, s_main>>>(S, dMx.d(), N, N, 1);
            exp_total<<<b, 256, 0, s_main>>>(S, dMx.d(), dTot.d(), N, shift);
            mark(3);
            if (g_sum == 3) BL(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, D, b, N, &one, P, D, S, N, &zero, dU.d(), D));
            else BL(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, b, D, N, &one, S, N, dP1.d(), N, &zero, dU.d(), b));
            mark(4);
            row_energy2<<<blocks(b, 256), 256, 0, s_main>>>(dU.d(), dTot.d(), E + r0, b, D, g_sum == 3 ? D : 1, g_sum == 3 ? 1 : b);
            mark(5);
            continue;
        }
        if (by_row) BL(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, b, D, &scale, P, D, Q + (i64)r0 * D, D, &zero, S, N));
        else BL(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, b, N, D, &scale, Q + (i64)r0 * D, D, P, D, &zero, S, b));
        mark(2);
        if (shift) row_max<<<b, 256, 0, s_main>>>(S, dMx.d(), N, by_row ? N : 1, by_row ? 1 : b);
        exp_scores<<<blocks((i64)N * b, 256), 256, 0, s_main>>>(S, dMx.d(), N, b, shift, by_row);
        mark(3);
        if (g_sum == 0) BL(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, D + 1, b, N, &one, dP1.d(), D + 1, S, N, &zero, dU.d(), D + 1));
        if (g_sum == 1) BL(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, b, D + 1, N, &one, S, N, dP1.d(), N, &zero, dU.d(), b));
        if (g_sum == 2) BL(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, b, D + 1, N, &one, S, b, dP1.d(), N, &zero, dU.d(), b));
        mark(4);
        row_energy<<<blocks(b, 256), 256, 0, s_main>>>(dU.d(), E + r0, b, D, g_sum ? 1 : D + 1, g_sum ? b : 1);
        mark(5);
    }
    CU(cudaGetLastError());
    return 0;
}

// All pairs of queries [q0, q0 + nq) and keys [k0, k0 + nk): add to the weighted sums and totals.
static int pairs(int D, int q0, int nq, int k0, int nk, double scale) {
    if (!nq || !nk) return 0;
    double one = 1.0, zero = 0.0, *P = dP.d() + (i64)k0 * D, *S = dS.d();
    BL(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, nk, nq, D, &scale, P, D, dQ.d() + (i64)q0 * D, D, &zero, S, nk));
    exp_total_add<<<nq, 256, 0, s_main>>>(S, dTot.d() + q0, nk);
    BL(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, D, nq, nk, &one, P, D, S, nk, &one, dU.d() + (i64)q0 * D, D));
    return 0;
}

// Send the small inputs and do attention at the same time. P is cut into parts. When a part has arrived,
// the GPU does every new pair of particles that is now possible: all queries so far with the new keys,
// then the new queries with the older keys.
// This needs |score| < 600 so that exp() is safe. |score| <= |M| * max|p|^2 / sqrt(D), which is checked
// while copying. |M| is at most the Frobenius norm of M, or the square root of that of M M^T, which is
// a much closer limit but takes longer. If it fails, everything is redone by attention().
static int send_and_attend(const double* P, const double* M, const i64* coords, int N, int D) {
    const size_t bP = (size_t)N * D * 8, bM = (size_t)D * D * 8, bC = (size_t)N * 16;
    char* h = (char*)h_small.p;
    const int parts = std::max(1, std::min(g_group, N / 512));
    const int size = (N + parts - 1) / parts;
    bool stream = !g_prof && g_group > 0;
    memcpy(h + bP, M, bM); memcpy(h + bP + bM, coords, bC);
    CU(cudaMemcpyAsync(dM.p, h + bP, bM, cudaMemcpyHostToDevice, s_main));
    double m2 = 0, p2 = 0, scale = 1.0 / sqrt((double)D), one = 1.0, zero = 0.0;
    for (int i = 0; i < D * D; ++i) m2 += M[i] * M[i];
    double most = sqrt(m2);   // an upper limit for |M|
    bool sharp = false;
    if (stream) {
        if (dQ.need(bP) || dE.need((size_t)N * 8) || dS.need((size_t)N * size * 8) || dU.need(bP) || dTot.need((size_t)N * 8)) return -1;
        CU(cudaMemsetAsync(dU.p, 0, bP, s_main));
        CU(cudaMemsetAsync(dTot.p, 0, (size_t)N * 8, s_main));
    }
    for (int k0 = 0; k0 < N; k0 += size) {
        const int nk = std::min(size, N - k0);
        const size_t at = (size_t)k0 * D * 8, len = (size_t)nk * D * 8;
        p2 = std::max(p2, copy_norm(P + (i64)k0 * D, (double*)(h + at), nk, D));
        CU(cudaMemcpyAsync((char*)dP.p + at, h + at, len, cudaMemcpyHostToDevice, s_up));
        cudaEvent_t e;
        CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        CU(cudaEventRecord(e, s_up));
        CU(cudaStreamWaitEvent(s_main, e, 0));
        CU(cudaEventDestroy(e));
        if (stream && !sharp && !(most * p2 * scale < 600.0)) { most = sqrt(gram_norm((double*)(h + bP), D)); sharp = true; }
        if (!(most * p2 * scale < 600.0)) stream = false;
        if (!stream) continue;
        BL(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, D, nk, D, &one, dM.d(), D, dP.d() + (i64)k0 * D, D, &zero, dQ.d() + (i64)k0 * D, D));
        if (pairs(D, 0, k0 + nk, k0, nk, scale) || pairs(D, k0, nk, 0, k0, scale)) return -1;
    }
    CU(cudaMemcpyAsync(dC.p, h + bP + bM, bC, cudaMemcpyHostToDevice, s_main));
    if (g_prof) return 0;
    if (!stream) return attention(N, D);
    row_energy2<<<blocks(N, 256), 256, 0, s_main>>>(dU.d(), dTot.d(), dE.d(), N, D, D, 1);
    CU(cudaGetLastError());
    return 0;
}

template <int T> static void pass(int& cur, int H, int W, double dt) {
    steps_kernel<T><<<dim3(blocks(W, BX), blocks(H, BY)), THREADS, 0, s_main>>>(dG[cur].d(), dG[1 - cur].d(), H, W, dt);
    cur = 1 - cur;
}

template <int T, int SX, int SY, int THR> static void tile_rows(int from, int H, int W, double dt, int lo, int hi) {
    if (hi <= lo) return;
    tile_kernel<T, SX, SY, THR><<<dim3(blocks(W, SX - 2 * T), blocks(hi - lo, SY - 2 * T)), THR, 0, s_main>>>(dG[from].d(), dG[1 - from].d(), H, W, dt, lo, hi);
}
template <int T, int SX, int SY, int THR> static void tile(int& cur, int H, int W, double dt) {
    tile_rows<T, SX, SY, THR>(cur, H, W, dt, 0, H);
    cur = 1 - cur;
}

template <int T, int SX, int SY, int THR> static void delta_rows(int from, int H, int W, double dt, int lo, int hi) {
    if (hi <= lo) return;
    int allow32 = fabs(dt) <= 0.1;
    delta_kernel<T, SX, SY, THR><<<dim3(blocks(W, SX - 2 * T), blocks(hi - lo, SY - 2 * T)), THR, 0, s_main>>>(dG[from].d(), dG[1 - from].d(), H, W, dt, lo, hi, allow32);
}
template <int SX, int SY, int THR> static void delta_pass(int t, int from, int H, int W, double dt, int lo, int hi) {
    if (t == 1) delta_rows<1, SX, SY, THR>(from, H, W, dt, lo, hi);
    if (t == 2) delta_rows<2, SX, SY, THR>(from, H, W, dt, lo, hi);
    if (t == 3) delta_rows<3, SX, SY, THR>(from, H, W, dt, lo, hi);
    if (t == 4) delta_rows<4, SX, SY, THR>(from, H, W, dt, lo, hi);
    if (t == 5) delta_rows<5, SX, SY, THR>(from, H, W, dt, lo, hi);
    if (t == 6) delta_rows<6, SX, SY, THR>(from, H, W, dt, lo, hi);
    if (t == 7) delta_rows<7, SX, SY, THR>(from, H, W, dt, lo, hi);
    if (t == 8) delta_rows<8, SX, SY, THR>(from, H, W, dt, lo, hi);
}

// Steps per pass, smallest first (see pipeline).
static std::vector<int> pass_sizes(int steps) {
    std::vector<int> p;
    if (g_diff >= 20) {
        int most = g_diff % 10;
        if (steps % most) p.push_back(steps % most);
        for (int k = steps / most; k; --k) p.push_back(most);
        return p;
    }
    for (int s = steps; s;) { int t = s >= 6 ? 6 : s >= 4 ? 4 : s >= 2 ? 2 : 1; p.push_back(t); s -= t; }
    std::reverse(p.begin(), p.end());
    return p;
}

// One pass of t steps over a range of rows. g_diff = 10 * tile shape + most steps per pass.
static void pass_rows(int t, int from, int H, int W, double dt, int lo, int hi) {
    if (g_diff / 10 == 2) return delta_pass<64, 48, 512>(t, from, H, W, dt, lo, hi);
    if (g_diff / 10 == 3) return delta_pass<64, 48, 256>(t, from, H, W, dt, lo, hi);
    if (g_diff / 10 == 4) return delta_pass<64, 48, 1024>(t, from, H, W, dt, lo, hi);
    if (g_diff / 10 == 5) return delta_pass<64, 48, 768>(t, from, H, W, dt, lo, hi);
    if (g_diff / 10 == 6) return delta_pass<32, 64, 512>(t, from, H, W, dt, lo, hi);
    if (t == 6) tile_rows<6, 64, 48, 512>(from, H, W, dt, lo, hi);
    if (t == 4) tile_rows<4, 64, 48, 512>(from, H, W, dt, lo, hi);
    if (t == 2) tile_rows<2, 64, 36, 256>(from, H, W, dt, lo, hi);
    if (t == 1) tile_rows<1, 64, 34, 256>(from, H, W, dt, lo, hi);
}

// Do all steps with version g_diff. FP32 reaction only when its total error stays far below 1e-6.
static void diffuse(int& cur, int H, int W, int steps, double dt) {
    int v = steps * fabs(dt) <= 16.0 ? g_diff : 0;
    if (v >= 20) {
        for (int t : pass_sizes(steps)) { pass_rows(t, cur, H, W, dt, 0, H); cur = 1 - cur; }
        return;
    }
    if (v == 1)
        for (; steps; --steps) {
            direct_kernel<<<dim3(blocks(W, 128), H), 128, 0, s_main>>>(dG[cur].d(), dG[1 - cur].d(), H, W, dt);
            cur = 1 - cur;
        }
    if (v == 2) { for (; steps >= 4; steps -= 4) tile<4, 64, 40, 256>(cur, H, W, dt); }
    if (v == 3) { for (; steps >= 4; steps -= 4) tile<4, 64, 48, 256>(cur, H, W, dt); }
    if (v == 4) { for (; steps >= 6; steps -= 6) tile<6, 64, 48, 256>(cur, H, W, dt); }
    if (v == 5) { for (; steps >= 8; steps -= 8) tile<8, 64, 48, 256>(cur, H, W, dt); }
    if (v == 6) { for (; steps >= 4; steps -= 4) tile<4, 64, 48, 512>(cur, H, W, dt); }
    if (v == 7) { for (; steps >= 3; steps -= 3) tile<3, 64, 48, 256>(cur, H, W, dt); }
    if (v == 8) { for (; steps >= 6; steps -= 6) tile<6, 64, 48, 512>(cur, H, W, dt); }
    if (v == 9) { for (; steps >= 6; steps -= 6) tile<6, 64, 48, 1024>(cur, H, W, dt); }
    if (v == 10) { for (; steps >= 8; steps -= 8) tile<8, 64, 48, 1024>(cur, H, W, dt); }
    if (v == 11) { for (; steps >= 5; steps -= 5) tile<5, 64, 48, 1024>(cur, H, W, dt); }
    if (v == 12) { for (; steps >= 6; steps -= 6) tile<6, 64, 48, 768>(cur, H, W, dt); }
    if (v == 13) { for (; steps >= 8; steps -= 8) tile<8, 64, 48, 512>(cur, H, W, dt); }
    if (v >= 2) {
        for (; steps >= 4; steps -= 4) tile<4, 64, 48, 512>(cur, H, W, dt);
        for (; steps >= 2; steps -= 2) tile<2, 64, 36, 256>(cur, H, W, dt);
        for (; steps; --steps) tile<1, 64, 34, 256>(cur, H, W, dt);
    }
    for (; steps >= 4; steps -= 4) pass<4>(cur, H, W, dt);
    if (steps >= 2) { pass<2>(cur, H, W, dt); steps -= 2; }
    if (steps) pass<1>(cur, H, W, dt);
}

extern "C" void lf_tune(int diff, int rows, int prof, int packed, int sum, int group, int band) {
    g_band = band; g_diff = diff; ROWS = rows; g_prof = prof; g_pack = packed; g_sum = sum; g_group = group;
}
extern "C" double lf_link() { return g_link; }
extern "C" void lf_times(double* out) { for (int i = 0; i < 8; ++i) { out[i] = g_ms[i]; g_ms[i] = 0; } }
// Send the grid back packed, and let the CPU threads unpack each group as soon as it arrives.
static int download_packed(const double* g, double* out, i64 n, int threads) {
    int chunks = (int)((n + CHN - 1) / CHN), bad = 0, next = 0;
    int *raw = (int*)h_raw.p, *q = (int*)h_pack.p;
    CU(cudaMemsetAsync(dRaw.p, 0, chunks * sizeof(int), s_main));
    pack<<<blocks(n, 256), 256, 0, s_main>>>(g, (int*)dPack.p, (int*)dRaw.p, n, 0);
    CU(cudaMemcpyAsync(raw, dRaw.p, chunks * sizeof(int), cudaMemcpyDeviceToHost, s_main));
    CU(cudaStreamSynchronize(s_main));
    const int per = 4, groups = (chunks + per - 1) / per;
    static cudaEvent_t* ev = nullptr;
    static int have = 0;
    if (groups > have) {
        ev = (cudaEvent_t*)realloc(ev, groups * sizeof(cudaEvent_t));
        for (; have < groups; ++have) CU(cudaEventCreateWithFlags(&ev[have], cudaEventDisableTiming));
    }
    for (int k = 0; k < groups; ++k) {
        i64 a = (i64)k * per * CHN, len = std::min((i64)per * CHN, n - a);
        CU(cudaMemcpyAsync(q + a, (int*)dPack.p + a, len * sizeof(int), cudaMemcpyDeviceToHost, s_main));
        for (int c = k * per; c < std::min(chunks, (k + 1) * per); ++c)
            if (raw[c]) CU(cudaMemcpyAsync(out + (i64)c * CHN, g + (i64)c * CHN, std::min((i64)CHN, n - (i64)c * CHN) * 8, cudaMemcpyDeviceToHost, s_main));
        CU(cudaEventRecord(ev[k], s_main));
    }
#pragma omp parallel num_threads(threads) reduction(| : bad)
    for (;;) {
        int k;
#pragma omp atomic capture
        k = next++;
        if (k >= groups) break;
        bad |= cudaEventSynchronize(ev[k]) != cudaSuccess;
        for (int c = k * per; c < std::min(chunks, (k + 1) * per); ++c)
            if (!raw[c]) unpack_host(q + (i64)c * CHN, out + (i64)c * CHN, (int)std::min((i64)CHN, n - (i64)c * CHN));
    }
    if (bad) { snprintf(g_err, sizeof g_err, "download failed"); return -1; }
    return 0;
}

// ---------------------------------------------------------------- pipeline
// Upload, diffusion and download overlap. The grid is cut into bands of rows. As soon as a band has
// arrived, all steps are done on it, moving its row range up by one row per step:
//     after s steps, band b covers rows [start(b) - s, start(b+1) - s).
// So a band needs only itself and rows the band before it has already finished. The first band shrinks
// from both sides, and a last wedge [H - s, H + s) closes the periodic grid. With two buffers no
// value is overwritten while it is still needed. Finished rows are downloaded at once.
static inline void spin() { __asm__ __volatile__("pause"); }

struct Pipe {
    const double *P, *M; const i64* coords;
    const double *grid; double *out; int N, D, H, W, steps, threads, mode; double dt;
    i64 cells; int chunks;
    std::vector<int> start, passes;           // first row of each band, steps of each pass
    std::vector<std::atomic<int>> left;       // chunks of each band not uploaded yet
    std::vector<int> band_of;                 // the band that needs each chunk first
    std::atomic<int> next{0}, bad{0};
    struct Run { int c0, c1; };               // chunks [c0, c1) on their way back
    std::vector<Run> runs; std::vector<cudaEvent_t> ev;
    std::atomic<int> sent{0}, closed{0}, take{0};
    std::vector<char> gone;
};

static bool upload_one(Pipe& p) {
    int c = p.next.fetch_add(1);
    if (c >= p.chunks) return false;
    i64 a = (i64)c * CHN;
    int n = (int)std::min((i64)CHN, p.cells - a);
    bool fits = (p.mode & 1) && pack_host(p.grid + a, (int*)h_pack.p + a, n);
    ((int*)h_raw.p)[c] = !fits;
    cudaError_t e;
    if (fits) e = cudaMemcpyAsync((int*)dPack.p + a, (int*)h_pack.p + a, n * sizeof(int), cudaMemcpyHostToDevice, s_up);
    else {
        memcpy(h_grid.d() + a, p.grid + a, n * sizeof(double));
        e = cudaMemcpyAsync(dG[0].d() + a, h_grid.d() + a, n * sizeof(double), cudaMemcpyHostToDevice, s_up);
    }
    if (e != cudaSuccess) p.bad = 1;
    p.left[p.band_of[c]].fetch_sub(1);
    return true;
}

// Send back every finished chunk that has not been sent. Rows [lo, hi) are finished.
static int send_back(Pipe& p, int from, i64 lo, i64 hi, bool all) {
    int c = 0;
    while (c < p.chunks) {
        auto ok = [&](int k) {
            return !p.gone[k] && (all || ((i64)k * CHN >= lo * p.W && std::min((i64)(k + 1) * CHN, p.cells) <= hi * p.W));
        };
        if (!ok(c)) { ++c; continue; }
        int e = c;
        while (e < p.chunks && e - c < 8 && ok(e)) p.gone[e++] = 1;
        i64 a = (i64)c * CHN, n = std::min((i64)e * CHN, p.cells) - a;
        const double* g = dG[from].d();
        if (p.mode & 2) pack<<<blocks(n, 256), 256, 0, s_main>>>(g, (int*)dPack2.p, (int*)dRaw2.p, a + n, a);
        int k = (int)p.runs.size();
        if ((size_t)(2 * k + 2) > p.ev.size()) { snprintf(g_err, sizeof g_err, "too many runs"); return -1; }
        CU(cudaEventRecord(p.ev[2 * k], s_main));
        CU(cudaStreamWaitEvent(s_down, p.ev[2 * k], 0));
        if (p.mode & 2) {
            CU(cudaMemcpyAsync((int*)h_pack2.p + a, (int*)dPack2.p + a, n * sizeof(int), cudaMemcpyDeviceToHost, s_down));
            CU(cudaMemcpyAsync((int*)h_raw2.p + c, (int*)dRaw2.p + c, (e - c) * sizeof(int), cudaMemcpyDeviceToHost, s_down));
        } else CU(cudaMemcpyAsync(p.out + a, g + a, n * sizeof(double), cudaMemcpyDeviceToHost, s_down));
        CU(cudaEventRecord(p.ev[2 * k + 1], s_down));
        p.runs.push_back({c, e});
        p.sent.store(k + 1);
        c = e;
    }
    return 0;
}

// Thread 0: attention, then every band as soon as its rows have arrived.
static int drive(Pipe& p) {
    if (send_and_attend(p.P, p.M, p.coords, p.N, p.D)) return -1;
    const int K = (int)p.start.size() - 1;
    int c0 = 0, last = p.passes.size() & 1;
    cudaEvent_t up;
    CU(cudaEventCreateWithFlags(&up, cudaEventDisableTiming));
    for (int b = 0; b <= K; ++b) {
        if (b < K) {
            while (p.left[b].load() > 0) if (!upload_one(p)) { if (p.bad) return -1; spin(); }
            int c1 = c0;
            while (c1 < p.chunks && p.band_of[c1] == b) ++c1;
            if ((p.mode & 1) && c1 > c0) {
                i64 a = (i64)c0 * CHN, e = std::min((i64)c1 * CHN, p.cells);
                CU(cudaMemcpyAsync((int*)dRaw.p + c0, (int*)h_raw.p + c0, (c1 - c0) * sizeof(int), cudaMemcpyHostToDevice, s_up));
                unpack<<<blocks(e - a, 256), 256, 0, s_up>>>((const int*)dPack.p, (const int*)dRaw.p, dG[0].d(), e, a);
            }
            c0 = c1;
            CU(cudaEventRecord(up, s_up));
            CU(cudaStreamWaitEvent(s_main, up, 0));
            deposit_rows<<<blocks(p.N, 256), 256, 0, s_main>>>((const i64*)dC.p, dE.d(), dG[0].d(), p.N, p.W, p.start[b], p.start[b + 1]);
        }
        int s = 0, from = 0;
        for (int t : p.passes) {
            s += t;
            int lo = b == 0 ? s : p.start[std::min(b, K)] - s, hi = b == K ? p.H + s : p.start[b + 1] - s;
            pass_rows(t, from, p.H, p.W, p.dt, lo, hi);
            from = 1 - from;
        }
        CU(cudaGetLastError());
        if (send_back(p, last, p.steps, b < K ? p.start[b + 1] - p.steps : p.H - p.steps, b == K)) return -1;
    }
    CU(cudaEventDestroy(up));
    return 0;
}

static void receive(Pipe& p) {
    if (!(p.mode & 2)) return;
    for (;;) {
        int k = p.take.fetch_add(1);
        while (p.sent.load() <= k) { if (p.closed.load()) { if (p.sent.load() <= k) return; break; } spin(); }
        if (cudaEventSynchronize(p.ev[2 * k + 1]) != cudaSuccess) { p.bad = 1; return; }
        Pipe::Run r = p.runs[k];
        for (int c = r.c0; c < r.c1; ++c)
            if (!((int*)h_raw2.p)[c]) {
                i64 a = (i64)c * CHN;
                unpack_host((int*)h_pack2.p + a, p.out + a, (int)std::min((i64)CHN, p.cells - a));
            }
    }
}

// Returns 1 if the grid is not suitable, so the plain version should be used.
static int pipeline(const double* P, const double* M, const i64* coords, const double* grid, double* out, int N, int D, int H, int W, int steps, double dt, int threads, int mode) {
    const int band = g_band, first = 2 * steps + 64;
    if (!band || g_prof || !steps || W < 2 || H < first + band || steps * fabs(dt) > 16.0) return 1;
    Pipe p;
    p.P = P; p.M = M; p.coords = coords; p.grid = grid; p.out = out; p.N = N; p.D = D; p.H = H; p.W = W; p.steps = steps; p.dt = dt; p.threads = threads; p.mode = mode;
    p.cells = (i64)H * W; p.chunks = (int)((p.cells + CHN - 1) / CHN);
    p.start.push_back(0);
    for (int r = std::max(first, band); r + band / 2 < H; r += band) p.start.push_back(r);
    p.start.push_back(H);
    const int K = (int)p.start.size() - 1;
    // Smallest passes first. Band b reads t rows below its range, and the band before it has already
    // written its next pass there. That is only safe if the next pass is not shorter than this one.
    p.passes = pass_sizes(steps);
    p.left = std::vector<std::atomic<int>>(K);
    for (auto& x : p.left) x = 0;
    p.band_of.resize(p.chunks);
    for (int c = 0, b = 0; c < p.chunks; ++c) {
        while ((i64)p.start[b + 1] * W <= (i64)c * CHN) ++b;
        p.band_of[c] = b; ++p.left[b];
    }
    p.gone.assign(p.chunks, 0);
    size_t nc = p.chunks * sizeof(int);
    if (h_raw.need(nc) || dRaw.need(nc) || h_pack.need(p.cells * 4) || dPack.need(p.cells * 4)) return -1;
    if ((mode & 2) && (h_raw2.need(nc) || dRaw2.need(nc) || h_pack2.need(p.cells * 4) || dPack2.need(p.cells * 4))) return -1;
    static std::vector<cudaEvent_t> events;
    while (events.size() < (size_t)2 * p.chunks + 2) {
        cudaEvent_t e;
        CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        events.push_back(e);
    }
    p.ev = events;
    p.runs.reserve(p.chunks + 1);   // never moves, so other threads can read finished entries
    if (mode & 2) CU(cudaMemsetAsync(dRaw2.p, 0, nc, s_main));
    int dev = 0;
    CU(cudaGetDevice(&dev));
#pragma omp parallel num_threads(threads)
    {
        if (omp_get_thread_num() == 0) { if (drive(p)) p.bad = 1; p.closed = 1; }
        else { if (cudaSetDevice(dev) != cudaSuccess) p.bad = 1; while (upload_one(p)) {} }
        receive(p);
    }
    CU(cudaDeviceSynchronize());
    if (p.bad) { if (!g_err[0]) snprintf(g_err, sizeof g_err, "pipeline failed"); return -1; }
    if (mode & 2) {   // chunks with large values come back as FP64
        const double* g = dG[p.passes.size() & 1].d();
        for (int c = 0; c < p.chunks; ++c)
            if (((int*)h_raw2.p)[c]) {
                i64 a = (i64)c * CHN;
                CU(cudaMemcpyAsync(out + a, g + a, std::min((i64)CHN, p.cells - a) * 8, cudaMemcpyDeviceToHost, s_down));
            }
        CU(cudaStreamSynchronize(s_down));
    }
    return 0;
}

extern "C" const char* lf_error() { return g_err; }

extern "C" void* lf_alloc(size_t bytes) {
    void* p = nullptr;
    return cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess ? p : nullptr;
}
extern "C" void lf_free(void* p) { cudaFreeHost(p); }

// out_grid and out_energy must come from lf_alloc.
extern "C" int lf_solve(const double* P, const double* M, const double* grid, const i64* coords, int N, int D, int H,
                        int W, int steps, double dt, int threads, double* out_grid, double* out_energy) {
    g_err[0] = 0;
    if (setup()) return -1;
    size_t bP = (size_t)N * D * 8, bM = (size_t)D * D * 8, bC = (size_t)N * 16, bG = (size_t)H * W * 8;
    if (h_small.need(bP + bM + bC) || h_grid.need(bG) || dP.need(bP) || dM.need(bM) || dC.need(bC) ||
        dG[0].need(bG) || dG[1].need(bG)) return -1;
    int bad = 0, dev = 0;
    CU(cudaGetDevice(&dev));
    const size_t CH = (size_t)CHN * 8;
    const i64 cells = (i64)H * W;
    const int mode = cells < 65536 ? 0 : g_pack >= 0 ? g_pack : g_link < 8.0 ? 3 : 1;
    const bool packed = mode & 1;
    if (mode) {
        size_t nc = (size_t)((cells + CHN - 1) / CHN) * sizeof(int);
        if (h_pack.need(cells * 4) || dPack.need(cells * 4) || h_raw.need(nc) || dRaw.need(nc)) return -1;
    }
    if (cells >= 65536 && g_band && !g_prof) {
        int r = pipeline(P, M, coords, grid, out_grid, N, D, H, W, steps, dt, threads, mode);
        if (r < 0) { cudaDeviceSynchronize(); return -1; }
        if (r == 0) {
            CU(cudaMemcpyAsync(out_energy, dE.p, (size_t)N * 8, cudaMemcpyDeviceToHost, s_main));
            CU(cudaStreamSynchronize(s_main));
            return 0;
        }
    }
    // Thread 0 sends the small inputs and starts attention, then helps the others with the grid.
    // Chunks are handed out with an atomic counter, so no thread waits for another.
    mark(-1);
    int next = 0, chunks = (int)((bG + CH - 1) / CH);
#pragma omp parallel num_threads(threads) reduction(| : bad)
    {
        if (omp_get_thread_num() == 0) {
            bad |= send_and_attend(P, M, coords, N, D) != 0;
        } else {
            bad |= cudaSetDevice(dev) != cudaSuccess;
        }
        for (;;) {
            int g;
#pragma omp atomic capture
            g = next++;
            int c0 = g, c1 = std::min(chunks, c0 + 1);
            if (c0 >= chunks) break;
            size_t off = (size_t)c0 * CH, len = std::min((size_t)c1 * CH, bG) - off;
            if (!packed) {
                memcpy((char*)h_grid.p + off, (const char*)grid + off, len);
                bad |= cudaMemcpyAsync((char*)dG[0].p + off, (char*)h_grid.p + off, len, cudaMemcpyHostToDevice, s_up) != cudaSuccess;
                continue;
            }
            int* raw = (int*)h_raw.p;
            int fit = 0;
            for (int c = c0; c < c1; ++c) {
                i64 a = (i64)c * CHN;
                int n = (int)std::min((i64)CHN, cells - a);
                raw[c] = !pack_host(grid + a, (int*)h_pack.p + a, n);
                if (!raw[c]) { ++fit; continue; }
                memcpy(h_grid.d() + a, grid + a, n * 8);
                bad |= cudaMemcpyAsync(dG[0].d() + a, h_grid.d() + a, n * 8, cudaMemcpyHostToDevice, s_up) != cudaSuccess;
            }
            if (fit) bad |= cudaMemcpyAsync((char*)dPack.p + off / 2, (char*)h_pack.p + off / 2, len / 2, cudaMemcpyHostToDevice, s_up) != cudaSuccess;
        }
    }
    if (bad) { if (!g_err[0]) snprintf(g_err, sizeof g_err, "upload failed"); cudaDeviceSynchronize(); return -1; }
    if (packed) {
        CU(cudaMemcpyAsync(dRaw.p, h_raw.p, chunks * sizeof(int), cudaMemcpyHostToDevice, s_up));
        unpack<<<blocks(cells, 256), 256, 0, s_up>>>((const int*)dPack.p, (const int*)dRaw.p, dG[0].d(), cells, 0);
    }
    if (g_prof) { mark(0); if (attention(N, D)) return -1; }
    cudaEvent_t up;
    CU(cudaEventCreateWithFlags(&up, cudaEventDisableTiming));
    CU(cudaEventRecord(up, s_up));
    CU(cudaStreamWaitEvent(s_main, up, 0));
    CU(cudaEventDestroy(up));

    CU(cudaMemcpyAsync(out_energy, dE.p, (size_t)N * 8, cudaMemcpyDeviceToHost, s_main));
    deposit<<<blocks(N, 256), 256, 0, s_main>>>(( const i64*)dC.p, dE.d(), dG[0].d(), N, W);
    int cur = 0;
    diffuse(cur, H, W, steps, dt);
    mark(6);
    CU(cudaGetLastError());
    if (mode & 2) { if (download_packed(dG[cur].d(), out_grid, cells, threads)) return -1; }
    else CU(cudaMemcpyAsync(out_grid, dG[cur].p, bG, cudaMemcpyDeviceToHost, s_main));
    CU(cudaStreamSynchronize(s_main));
    mark(7);
    return 0;
}
