#include <cuda_runtime.h>
#include <float.h>
#include <stdio.h>

#define THREADS 256

__global__ void reduce_max(const float* input, float* mx, int N)
{
    __shared__ float s[THREADS];
    int tid = threadIdx.x;

    float local_max = -FLT_MAX;
    for (int i = tid; i < N; i += blockDim.x)
        local_max = fmaxf(local_max, input[i]);
    s[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            s[tid] = fmaxf(s[tid], s[tid + stride]);
        __syncthreads();
    }

    if (tid == 0) *mx = s[0];
}

__global__ void exp_and_sum(const float* input, float* output,
                            const float* mx, float* sum, int N)
{
    __shared__ float s[THREADS];
    int tid = threadIdx.x;

    float m = *mx;
    float local = 0.0f;
    for (int i = tid; i < N; i += blockDim.x)
    {
        float e = expf(input[i] - m);
        output[i] = e;
        local += e;
    }
    s[tid] = local;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1)
    {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }

    if (tid == 0) *sum = s[0];
}

__global__ void normalize(float* output, const float* sum, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) output[i] /= *sum;
}

extern "C" void solve(const float* input, float* output, int N)
{
    float *mx, *sum;
    cudaMalloc(&mx, sizeof(float));
    cudaMalloc(&sum, sizeof(float));

    reduce_max<<<1, THREADS>>>(input, mx, N);
    exp_and_sum<<<1, THREADS>>>(input, output, mx, sum, N);

    int blocks = (N + THREADS - 1) / THREADS;
    normalize<<<blocks, THREADS>>>(output, sum, N);

    cudaDeviceSynchronize();
    cudaFree(mx);
    cudaFree(sum);
}

int main()
{
    const int N = 8;
    float h_in[N] = {1, 2, 3, 4, 5, 6, 7, 8};
    float h_out[N];

    cudaFree(0);

    float *d_in, *d_out;
    cudaMalloc(&d_in, N * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(float));
    cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice);

    for (int i = 0; i < 3; i++)
        solve(d_in, d_out, N);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    solve(d_in, d_out, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost);

    float total = 0;
    for (int i = 0; i < N; i++)
    {
        printf("%f\n", h_out[i]);
        total += h_out[i];
    }
    printf("sum = %f\n", total);
    printf("time = %f ms\n", ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}