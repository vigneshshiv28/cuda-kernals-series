#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void conv2d_kernel(const float* input, const float* kernel, float* output,
                              int H, int W, int kH, int kW)
{
    int c = blockDim.x * blockIdx.x + threadIdx.x;   
    int r = blockDim.y * blockIdx.y + threadIdx.y;   

    int outH = H - kH + 1;
    int outW = W - kW + 1;

    if (c < outW && r < outH)
    {
        float p = 0.0f;
        for (int i = 0; i < kH; i++)
            for (int j = 0; j < kW; j++)
                p += input[(r + i) * W + (c + j)] * kernel[i * kW + j];

        output[r * outW + c] = p;                    
    }
}

extern "C" void solve(const float* input, const float* kernel, float* output,
                      int H, int W, int kH, int kW)
{
    int outH = H - kH + 1;
    int outW = W - kW + 1;
    dim3 threads(16, 16);
    dim3 blocks((outW + 15) / 16, (outH + 15) / 16);
    conv2d_kernel<<<blocks, threads>>>(input, kernel, output, H, W, kH, kW);
    cudaDeviceSynchronize();
}

int main()
{
    
    const int H = 70, W = 50, kH = 3, kW = 5;
    const int outH = H - kH + 1;
    const int outW = W - kW + 1;

    float* h_in  = (float*)malloc(H * W * sizeof(float));
    float* h_k   = (float*)malloc(kH * kW * sizeof(float));
    float* h_out = (float*)malloc(outH * outW * sizeof(float));
    float* h_ref = (float*)malloc(outH * outW * sizeof(float));

    for (int i = 0; i < H * W; i++)   h_in[i] = (float)(i % 7) * 0.5f;
    for (int i = 0; i < kH * kW; i++) h_k[i]  = (float)(i % 5) * 0.25f;

    cudaFree(0);

    float *d_in, *d_k, *d_out;
    cudaMalloc(&d_in,  H * W * sizeof(float));
    cudaMalloc(&d_k,   kH * kW * sizeof(float));
    cudaMalloc(&d_out, outH * outW * sizeof(float));
    cudaMemcpy(d_in, h_in, H * W * sizeof(float),   cudaMemcpyHostToDevice);
    cudaMemcpy(d_k,  h_k,  kH * kW * sizeof(float), cudaMemcpyHostToDevice);

 
    for (int i = 0; i < 3; i++)
        solve(d_in, d_k, d_out, H, W, kH, kW);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    solve(d_in, d_k, d_out, H, W, kH, kW);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(h_out, d_out, outH * outW * sizeof(float), cudaMemcpyDeviceToHost);

    for (int r = 0; r < outH; r++)
        for (int c = 0; c < outW; c++)
        {
            float s = 0.0f;
            for (int i = 0; i < kH; i++)
                for (int j = 0; j < kW; j++)
                    s += h_in[(r + i) * W + (c + j)] * h_k[i * kW + j];
            h_ref[r * outW + c] = s;
        }

    float max_err = 0.0f;
    for (int i = 0; i < outH * outW; i++)
        max_err = fmaxf(max_err, fabsf(h_out[i] - h_ref[i]));

    printf("output size = %d x %d\n", outH, outW);
    printf("out[0][0..3] = %f %f %f %f\n", h_out[0], h_out[1], h_out[2], h_out[3]);
    printf("max error = %e  (%s)\n", max_err, max_err < 1e-3f ? "PASS" : "FAIL");
    printf("time = %f ms\n", ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_in);
    cudaFree(d_k);
    cudaFree(d_out);
    free(h_in);
    free(h_k);
    free(h_out);
    free(h_ref);
    return 0;
}