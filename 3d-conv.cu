#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void conv3d_kernel(const float* input, const float* kernel, float* output,
                              int D, int H, int W, int kD, int kH, int kW)
{
    int a = blockDim.y * blockIdx.y + threadIdx.y;   // output row
    int b = blockDim.x * blockIdx.x + threadIdx.x;   // output column
    int c = blockDim.z * blockIdx.z + threadIdx.z;   // output depth (slice)
    int outD = D - kD + 1;
    int outH = H - kH + 1;
    int outW = W - kW + 1;

    float p = 0.0f;
    if (a < outH && b < outW && c < outD)
    {
        for (int i = 0; i < kH; i++)
        {
            for (int j = 0; j < kW; j++)
            {
                for (int k = 0; k < kD; k++)
                {
                    p += input[((c + k) * H + (a + i)) * W + (b + j)]
                       * kernel[(k * kH + i) * kW + j];
                }
            }
        }
        output[(c * outH + a) * outW + b] = p;
    }
}

extern "C" void solve(const float* input, const float* kernel, float* output,
                      int D, int H, int W, int kD, int kH, int kW)
{
    int outD = D - kD + 1;
    int outH = H - kH + 1;
    int outW = W - kW + 1;
    dim3 threads(8, 8, 8);
    dim3 blocks((outW + 7) / 8, (outH + 7) / 8, (outD + 7) / 8);
    conv3d_kernel<<<blocks, threads>>>(input, kernel, output, D, H, W, kD, kH, kW);
    cudaDeviceSynchronize();
}

int main()
{
    const int D = 20, H = 30, W = 40;
    const int kD = 3, kH = 4, kW = 5;
    const int outD = D - kD + 1, outH = H - kH + 1, outW = W - kW + 1;

    size_t nIn  = (size_t)D * H * W;
    size_t nK   = (size_t)kD * kH * kW;
    size_t nOut = (size_t)outD * outH * outW;

    float* h_in  = (float*)malloc(nIn * sizeof(float));
    float* h_k   = (float*)malloc(nK * sizeof(float));
    float* h_out = (float*)malloc(nOut * sizeof(float));
    float* h_ref = (float*)malloc(nOut * sizeof(float));

    for (size_t i = 0; i < nIn; i++) h_in[i] = (float)(i % 7) * 0.5f;
    for (size_t i = 0; i < nK; i++)  h_k[i]  = (float)(i % 5) * 0.25f;

    cudaFree(0);

    float *d_in, *d_k, *d_out;
    cudaMalloc(&d_in,  nIn * sizeof(float));
    cudaMalloc(&d_k,   nK * sizeof(float));
    cudaMalloc(&d_out, nOut * sizeof(float));
    cudaMemcpy(d_in, h_in, nIn * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k,  h_k,  nK * sizeof(float),  cudaMemcpyHostToDevice);

    for (int i = 0; i < 3; i++)
        solve(d_in, d_k, d_out, D, H, W, kD, kH, kW);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    solve(d_in, d_k, d_out, D, H, W, kD, kH, kW);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(h_out, d_out, nOut * sizeof(float), cudaMemcpyDeviceToHost);

    for (int z = 0; z < outD; z++)
        for (int y = 0; y < outH; y++)
            for (int x = 0; x < outW; x++)
            {
                float s = 0.0f;
                for (int k = 0; k < kD; k++)
                    for (int i = 0; i < kH; i++)
                        for (int j = 0; j < kW; j++)
                            s += h_in[((z + k) * H + (y + i)) * W + (x + j)]
                               * h_k[(k * kH + i) * kW + j];
                h_ref[(z * outH + y) * outW + x] = s;
            }

    float max_err = 0.0f;
    for (size_t i = 0; i < nOut; i++)
        max_err = fmaxf(max_err, fabsf(h_out[i] - h_ref[i]));

    printf("output size = %d x %d x %d\n", outD, outH, outW);
    printf("out[0][0][0..3] = %f %f %f %f\n", h_out[0], h_out[1], h_out[2], h_out[3]);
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