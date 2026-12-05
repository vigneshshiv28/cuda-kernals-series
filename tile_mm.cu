#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define TILE_DIM 16

__global__ void tiled_matmul_kernel(const float* A, const float* B, float* C,
                                    int M, int N, int K)
{
    __shared__ float rowTile[TILE_DIM][TILE_DIM];   
    __shared__ float colTile[TILE_DIM][TILE_DIM];   

    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int idy = blockIdx.y * TILE_DIM + ty;           
    int idx = blockIdx.x * TILE_DIM + tx;           

    float sum = 0.0f;
    int numTiles = (K + TILE_DIM - 1) / TILE_DIM;

    for (int t = 0; t < numTiles; t++)
    {
        int aCol = t * TILE_DIM + tx;               

       
        rowTile[ty][tx] = (idy < M && aCol < K) ? A[idy * K + aCol] : 0.0f;
        colTile[ty][tx] = (bRow < K && idx < N) ? B[bRow * N + idx] : 0.0f;

        __syncthreads();                            

        for (int i = 0; i < TILE_DIM; i++)
            sum += rowTile[ty][i] * colTile[i][tx];

        __syncthreads();                            /
    }

    if (idy < M && idx < N)
        C[idy * N + idx] = sum;
}

extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K)
{
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);
    tiled_matmul_kernel<<<blocks, threads>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}

int main()
{
    const int M = 70, N = 50, K = 90;

    float* h_A   = (float*)malloc(M * K * sizeof(float));
    float* h_B   = (float*)malloc(K * N * sizeof(float));
    float* h_C   = (float*)malloc(M * N * sizeof(float));
    float* h_ref = (float*)malloc(M * N * sizeof(float));

    for (int i = 0; i < M * K; i++) h_A[i] = (float)(i % 7) * 0.5f;
    for (int i = 0; i < K * N; i++) h_B[i] = (float)(i % 5) * 0.25f;

    cudaFree(0);

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * K * sizeof(float));
    cudaMalloc(&d_B, K * N * sizeof(float));
    cudaMalloc(&d_C, M * N * sizeof(float));
    cudaMemcpy(d_A, h_A, M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, K * N * sizeof(float), cudaMemcpyHostToDevice);

    
    for (int i = 0; i < 3; i++)
        solve(d_A, d_B, d_C, M, N, K);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    solve(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(h_C, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);

   
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
        {
            float s = 0.0f;
            for (int k = 0; k < K; k++)
                s += h_A[i * K + k] * h_B[k * N + j];
            h_ref[i * N + j] = s;
        }

    float max_err = 0.0f;
    for (int i = 0; i < M * N; i++)
        max_err = fmaxf(max_err, fabsf(h_C[i] - h_ref[i]));

    printf("C[0][0..3] = %f %f %f %f\n", h_C[0], h_C[1], h_C[2], h_C[3]);
    printf("max error = %e  (%s)\n", max_err, max_err < 1e-3f ? "PASS" : "FAIL");
    printf("time = %f ms\n", ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);
    free(h_ref);
    return 0;
}