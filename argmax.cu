#include <cuda_runtime.h>
#include <stdio.h>

#define THREADS 256


__device__ bool better(const float* input, int b, int a) {
    if (b == -1) return false;
    if (a == -1) return true;
    return input[b] > input[a] || (input[b] == input[a] && b < a);
}

__global__ void argmax_kernel(const float* input, int* block_idxs, int N) {
    __shared__ int s[THREADS];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    s[tid] = (idx < N) ? idx : -1;   
    __syncthreads();

    for (int i = blockDim.x / 2; i > 0; i >>= 1) {
        if (tid < i && better(input, s[tid + i], s[tid])) {
            s[tid] = s[tid + i];
        }
        __syncthreads();
    }

    if (tid == 0) block_idxs[blockIdx.x] = s[0];
}


__global__ void argmax_finalize_kernel(const float* input, const int* block_idxs,
                                       int* result, int M) {
    __shared__ int s[THREADS];
    int tid = threadIdx.x;

    int best = -1;
    for (int i = tid; i < M; i += blockDim.x) {
        if (better(input, block_idxs[i], best)) best = block_idxs[i];
    }
    s[tid] = best;
    __syncthreads();

    for (int i = blockDim.x / 2; i > 0; i >>= 1) {
        if (tid < i && better(input, s[tid + i], s[tid])) {
            s[tid] = s[tid + i];
        }
        __syncthreads();
    }

    if (tid == 0) *result = s[0];
}

void solve(const float* input, int* result, int N) {
    if (N <= 0) return;

    int blocks = (N + THREADS - 1) / THREADS;

    int* block_idxs;
    cudaMalloc(&block_idxs, blocks * sizeof(int));

    argmax_kernel<<<blocks, THREADS>>>(input, block_idxs, N);
    argmax_finalize_kernel<<<1, THREADS>>>(input, block_idxs, result, blocks);
    cudaDeviceSynchronize();

    cudaFree(block_idxs);
}

int main() {

    float h_input[] = {2.5f, 8.1f, 3.2f, 9.4f, 1.7f};
    int N = 5;

    float* d_input;
    int* d_result;
    cudaMalloc(&d_input, N * sizeof(float));
    cudaMalloc(&d_result, sizeof(int));
    cudaMemcpy(d_input, h_input, N * sizeof(float), cudaMemcpyHostToDevice);

    solve(d_input, d_result, N);

    int h_result;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    printf("Argmax index: %d (value: %.1f)\n", h_result, h_input[h_result]);

    cudaFree(d_input);
    cudaFree(d_result);
    return 0;
}
