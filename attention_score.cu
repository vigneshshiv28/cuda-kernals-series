#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void scores_kernel(const float* Q, const float* K, float* scores, int N, int D) {
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    int r = blockDim.y * blockIdx.y + threadIdx.y;
    float s = 0.0f;
    if (r < N && c < N)
    {
        for (int i = 0; i < D; i++)
        {
            s += Q[r * D + i] * K[c * D + i];
        }

        s = float(s) / float(sqrtf(D));
        scores[r * N + c] = s;
    }
}

__global__ void softmax_rows_kernel(float* scores, int N) {
    __shared__ float s[256];

    int idx = blockIdx.x;
    int tid = threadIdx.x;

    float mx = -FLT_MAX;
    for (int i = tid; i < N; i += blockDim.x)
    {
        mx = fmaxf(mx, scores[idx * N + i]);
    }

    s[tid] = mx;
    __syncthreads();

    for (int i = blockDim.x >> 1; i > 0; i >>= 1)
    {
        if (tid < i)
        {
            s[tid] = fmaxf(s[tid], s[tid + i]);
        }
        __syncthreads();
    }

    float mx_score = s[0];
    __syncthreads();                

    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x)
    {
        sum += expf(scores[idx * N + i] - mx_score);
    }

    s[tid] = sum;
    __syncthreads();

    for (int i = blockDim.x >> 1; i > 0; i >>= 1)
    {
        if (tid < i)
        {
            s[tid] = s[tid] + s[tid + i];
        }
        __syncthreads();
    }

    float ep = s[0];

    for (int i = tid; i < N; i += blockDim.x)
    {
        scores[idx * N + i] = expf(scores[idx * N + i] - mx_score) / ep;
    }
}

__global__ void av_kernel(const float* attn, const float* V, float* output, int N, int D) {
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    int r = blockDim.y * blockIdx.y + threadIdx.y;

    if (c < D && r < N)
    {
        float sum = 0.0f;
        for (int i = 0; i < N; i++)
        {
            sum += attn[r * N + i] * V[i * D + c];
        }
        output[r * D + c] = sum;
    }
}

extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int N, int D) {
    float* scores;
    cudaMalloc(&scores, (size_t)N * N * sizeof(float));

    dim3 sThreads(16, 16);
    dim3 sBlocks((N + 15) / 16, (N + 15) / 16);
    scores_kernel<<<sBlocks, sThreads>>>(Q, K, scores, N, D);

    softmax_rows_kernel<<<N, 256>>>(scores, N);

    dim3 oThreads(16, 16);
    dim3 oBlocks((D + 15) / 16, (N + 15) / 16);
    av_kernel<<<oBlocks, oThreads>>>(scores, V, output, N, D);

    cudaDeviceSynchronize();
    cudaFree(scores);
}

int main()
{
    const int N = 100, D = 41;

    float* h_Q   = (float*)malloc(N * D * sizeof(float));
    float* h_K   = (float*)malloc(N * D * sizeof(float));
    float* h_V   = (float*)malloc(N * D * sizeof(float));
    float* h_out = (float*)malloc(N * D * sizeof(float));
    float* h_ref = (float*)malloc(N * D * sizeof(float));
    float* h_row = (float*)malloc(N * sizeof(float));

    for (int i = 0; i < N * D; i++) h_Q[i] = (float)((i % 7) - 3);
    for (int i = 0; i < N * D; i++) h_K[i] = (float)((i % 5) - 2);
    for (int i = 0; i < N * D; i++) h_V[i] = (float)(i % 11) * 0.1f;

    cudaFree(0);

    float *d_Q, *d_K, *d_V, *d_out;
    cudaMalloc(&d_Q,   N * D * sizeof(float));
    cudaMalloc(&d_K,   N * D * sizeof(float));
    cudaMalloc(&d_V,   N * D * sizeof(float));
    cudaMalloc(&d_out, N * D * sizeof(float));
    cudaMemcpy(d_Q, h_Q, N * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, N * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, N * D * sizeof(float), cudaMemcpyHostToDevice);

    for (int i = 0; i < 3; i++)
        solve(d_Q, d_K, d_V, d_out, N, D);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    solve(d_Q, d_K, d_V, d_out, N, D);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(h_out, d_out, N * D * sizeof(float), cudaMemcpyDeviceToHost);

    for (int r = 0; r < N; r++)
    {
        float mx = -FLT_MAX;
        for (int c = 0; c < N; c++)
        {
            float s = 0.0f;
            for (int i = 0; i < D; i++)
                s += h_Q[r * D + i] * h_K[c * D + i];
            h_row[c] = s / sqrtf((float)D);
            mx = fmaxf(mx, h_row[c]);
        }

        float sum = 0.0f;
        for (int c = 0; c < N; c++)
        {
            h_row[c] = expf(h_row[c] - mx);
            sum += h_row[c];
        }

        for (int c = 0; c < D; c++)
        {
            float o = 0.0f;
            for (int i = 0; i < N; i++)
                o += (h_row[i] / sum) * h_V[i * D + c];
            h_ref[r * D + c] = o;
        }
    }

    float max_err = 0.0f;
    for (int i = 0; i < N * D; i++)
        max_err = fmaxf(max_err, fabsf(h_out[i] - h_ref[i]));

    printf("output size = %d x %d\n", N, D);
    printf("out[0][0..3] = %f %f %f %f\n", h_out[0], h_out[1], h_out[2], h_out[3]);
    printf("max error = %e  (%s)\n", max_err, max_err < 1e-3f ? "PASS" : "FAIL");
    printf("time = %f ms  (includes cudaMalloc/cudaFree of the N x N scores)\n", ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_out);
    free(h_Q);
    free(h_K);
    free(h_V);
    free(h_out);
    free(h_ref);
    free(h_row);
    return 0;
}