// LegacyFlow in CUDA, FP64 throughout.
//   1. Worker threads copy the grid into pinned memory and upload it while the GPU does attention.
//   2. Attention runs in blocks of query rows, so the full N x N matrix is never stored.
//   3. Diffusion does up to 4 steps per pass over the grid.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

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

__global__ void row_norm2(const double* __restrict__ X, double* __restrict__ out, int N, int D) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    double s = 0;
    for (int d = 0; d < D; ++d) { double v = X[(i64)n * D + d]; s += v * v; }
    out[n] = s;
}

// Largest score of each query. Only needed when exp(score) could overflow.
__global__ void row_max(const double* __restrict__ S, double* __restrict__ mx, int N, int rows) {
    __shared__ double part[256];
    int r = blockIdx.x, t = threadIdx.x;
    double m = -INFINITY;
    for (int j = t; j < N; j += 256) m = fmax(m, S[(i64)r * N + j]);
    part[t] = m;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
        if (t < h) part[t] = fmax(part[t], part[t + h]);
        __syncthreads();
    }
    if (t == 0) mx[r] = part[0];
}

__global__ void exp_scores(double* __restrict__ S, const double* __restrict__ mx, int N, int rows, int shift) {
    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (i64)N * rows) return;
    S[i] = exp(shift ? S[i] - mx[i / N] : S[i]);
}

__global__ void row_energy(const double* __restrict__ U, double* __restrict__ E, int rows, int D) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const double* u = U + (i64)r * (D + 1);
    double w = 1.0 / u[D], s = 0;
    for (int d = 0; d < D; ++d) { double v = u[d] * w; s += v * v; }
    E[r] = s;
}

__global__ void deposit(const i64* __restrict__ c, const double* __restrict__ E, double* grid, int N, int W) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N) atomicAdd(&grid[c[2 * n] * W + c[2 * n + 1]], E[n]);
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
static Buf h_small, h_grid, h_scalar, dP, dP1, dM, dC, dQ, dS, dU, dE, dMx, dNorm, dG[2];
static cudaStream_t s_main, s_up;
static cublasHandle_t blas;
static bool ready = false;
const int ROWS = 1024;

static unsigned blocks(i64 n, int per) { return (unsigned)((n + per - 1) / per); }

static int setup() {
    if (ready) return 0;
    h_small.host = h_grid.host = h_scalar.host = true;
    CU(cudaStreamCreate(&s_main));
    CU(cudaStreamCreate(&s_up));
    BL(cublasCreate(&blas));
    BL(cublasSetStream(blas, s_main));
    ready = true;
    return 0;
}

static int attention(int N, int D) {
    double one = 1.0, zero = 0.0, scale = 1.0 / sqrt((double)D);
    if (dQ.need((size_t)N * D * 8) || dP1.need((size_t)N * (D + 1) * 8) || dE.need((size_t)N * 8) ||
        dS.need((size_t)N * ROWS * 8) || dU.need((size_t)ROWS * (D + 1) * 8) || dMx.need(ROWS * 8) ||
        dNorm.need((size_t)2 * N * 8) || h_scalar.need(4 * 8)) return -1;
    double *P = dP.d(), *Q = dQ.d(), *S = dS.d(), *E = dE.d();
    add_ones<<<blocks((i64)N * (D + 1), 256), 256, 0, s_main>>>(P, dP1.d(), N, D);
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
    int shift = !(sqrt(h_scalar.d()[0]) * sqrt(h_scalar.d()[1]) * scale < 600.0);
    for (int r0 = 0; r0 < N; r0 += ROWS) {
        int b = std::min(ROWS, N - r0);
        BL(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, b, D, &scale, P, D, Q + (i64)r0 * D, D, &zero, S, N));
        if (shift) row_max<<<b, 256, 0, s_main>>>(S, dMx.d(), N, b);
        exp_scores<<<blocks((i64)N * b, 256), 256, 0, s_main>>>(S, dMx.d(), N, b, shift);
        BL(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, D + 1, b, N, &one, dP1.d(), D + 1, S, N, &zero, dU.d(), D + 1));
        row_energy<<<blocks(b, 256), 256, 0, s_main>>>(dU.d(), E + r0, b, D);
    }
    CU(cudaGetLastError());
    return 0;
}

template <int T> static void pass(int& cur, int H, int W, double dt) {
    steps_kernel<T><<<dim3(blocks(W, BX), blocks(H, BY)), THREADS, 0, s_main>>>(dG[cur].d(), dG[1 - cur].d(), H, W, dt);
    cur = 1 - cur;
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
    char* h = (char*)h_small.p;
    int bad = 0, dev = 0;
    CU(cudaGetDevice(&dev));
    const size_t CH = (size_t)512 << 10;
    // Thread 0 sends the small inputs and starts attention, then helps the others with the grid.
    // Chunks are handed out with an atomic counter, so no thread waits for another.
    int next = 0, chunks = (int)((bG + CH - 1) / CH);
#pragma omp parallel num_threads(threads) reduction(| : bad)
    {
        if (omp_get_thread_num() == 0) {
            memcpy(h, P, bP); memcpy(h + bP, M, bM); memcpy(h + bP + bM, coords, bC);
            bad |= cudaMemcpyAsync(dP.p, h, bP, cudaMemcpyHostToDevice, s_main) != cudaSuccess;
            bad |= cudaMemcpyAsync(dM.p, h + bP, bM, cudaMemcpyHostToDevice, s_main) != cudaSuccess;
            bad |= cudaMemcpyAsync(dC.p, h + bP + bM, bC, cudaMemcpyHostToDevice, s_main) != cudaSuccess;
            bad |= attention(N, D) != 0;
        } else {
            bad |= cudaSetDevice(dev) != cudaSuccess;
        }
        for (;;) {
            int c;
#pragma omp atomic capture
            c = next++;
            if (c >= chunks) break;
            size_t off = (size_t)c * CH, len = std::min(CH, bG - off);
            memcpy((char*)h_grid.p + off, (const char*)grid + off, len);
            bad |= cudaMemcpyAsync((char*)dG[0].p + off, (char*)h_grid.p + off, len, cudaMemcpyHostToDevice, s_up) != cudaSuccess;
        }
    }
    if (bad) { if (!g_err[0]) snprintf(g_err, sizeof g_err, "upload failed"); cudaDeviceSynchronize(); return -1; }
    cudaEvent_t up;
    CU(cudaEventCreateWithFlags(&up, cudaEventDisableTiming));
    CU(cudaEventRecord(up, s_up));
    CU(cudaStreamWaitEvent(s_main, up, 0));
    CU(cudaEventDestroy(up));

    CU(cudaMemcpyAsync(out_energy, dE.p, (size_t)N * 8, cudaMemcpyDeviceToHost, s_main));
    deposit<<<blocks(N, 256), 256, 0, s_main>>>(( const i64*)dC.p, dE.d(), dG[0].d(), N, W);
    int cur = 0;
    for (; steps >= 4; steps -= 4) pass<4>(cur, H, W, dt);
    if (steps >= 2) { pass<2>(cur, H, W, dt); steps -= 2; }
    if (steps) pass<1>(cur, H, W, dt);
    CU(cudaGetLastError());
    CU(cudaMemcpyAsync(out_grid, dG[cur].p, bG, cudaMemcpyDeviceToHost, s_main));
    CU(cudaStreamSynchronize(s_main));
    return 0;
}
