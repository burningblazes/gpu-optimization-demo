#include <stdio.h>
#include <math.h>
#include <cuda_runtime.h>

extern __global__ void partial_reduction0(const int N, float *x_reduced, const float *x);
extern __global__ void partial_reduction(const int N, float *x_reduced, const float *x);
extern __global__ void partial_reduction_opt(const int N, float *x_reduced, const float *x);

#define BLOCKSIZE 128 

int main(int argc, char * argv[]) {
    int N = pow(2,22);
    if (argc > 1) {
        N = atoi(argv[1]);
    }

    int blockSize = BLOCKSIZE;
    int numBlocks = (N + blockSize - 1) / blockSize;

    float *x = new float[N];
    for (int i = 0; i < N; ++i) {
        x[i] = 1.f;
    }

    float *x_reduced = new float[numBlocks];
    float *d_x, *d_x_reduced;
    cudaMalloc((void **)&d_x, N * sizeof(float));
    cudaMalloc((void **)&d_x_reduced, numBlocks * sizeof(float));
    cudaMemcpy(d_x, x, N * sizeof(float), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Version 1
    cudaMemcpy(d_x_reduced, x_reduced, numBlocks * sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(start, 0);
    for (int i = 0; i < 10; ++i) {
        partial_reduction <<< numBlocks, blockSize >>> (N, d_x_reduced, d_x);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float milliseconds1 = 0;
    cudaEventElapsedTime(&milliseconds1, start, stop);
    printf("Version 1: %6.3f ms.\n", milliseconds1);

    // Version 2
    cudaMemcpy(d_x_reduced, x_reduced, numBlocks * sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(start, 0);
    for (int i = 0; i < 10; ++i) {
        partial_reduction_opt <<< numBlocks, blockSize >>> (N, d_x_reduced, d_x);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float milliseconds2 = 0;
    cudaEventElapsedTime(&milliseconds2, start, stop);
    printf("Version 2: %6.3f ms.\n", milliseconds2);

    // Version 0
    cudaMemcpy(d_x_reduced, x_reduced, numBlocks * sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(start, 0);
    for (int i = 0; i < 10; ++i) {
        partial_reduction0 <<< numBlocks, blockSize >>> (N, d_x_reduced, d_x);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float milliseconds0 = 0;
    cudaEventElapsedTime(&milliseconds0, start, stop);
    printf("Version 0: %6.3f ms.\n", milliseconds0);

    cudaFree(d_x);
    cudaFree(d_x_reduced);
    delete[] x;
    delete[] x_reduced;

    return 0;
}