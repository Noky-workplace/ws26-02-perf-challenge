// One combined pass per step: each cell reads 5 values and writes 1.
// Always read from `src` and write to `dst`, then swap the two grids.
#include <cuda_runtime.h>

__global__ void step_kernel(const double* __restrict__ src, double* __restrict__ dst,
                            int H, int W, double dt) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)H * W) return;
    int r = (int)(i / W), c = (int)(i % W);
    double x = src[i];
    double up    = src[(long long)(r == 0 ? H - 1 : r - 1) * W + c];
    double down  = src[(long long)(r == H - 1 ? 0 : r + 1) * W + c];
    double left  = src[(long long)r * W + (c == 0 ? W - 1 : c - 1)];
    double right = src[(long long)r * W + (c == W - 1 ? 0 : c + 1)];
    double lap = up + down + left + right - 4.0 * x;
    dst[i] = x + dt * (0.2 * lap - 0.1 * tanh(x) + 0.05 * sin(x));
}

// Returns 0 if the answer is in `a`, 1 if it is in `b`, or minus the CUDA error code.
extern "C" int diffuse(double* a, double* b, int H, int W, int steps, double dt) {
    const int block = 256;
    unsigned n_blocks = (unsigned)(((long long)H * W + block - 1) / block);
    double *src = a, *dst = b;
    for (int s = 0; s < steps; ++s) {
        step_kernel<<<n_blocks, block>>>(src, dst, H, W, dt);
        double* t = src; src = dst; dst = t;
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return -(int)err;
    return steps % 2;
}
