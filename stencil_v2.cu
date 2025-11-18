#include <stdio.h>
#include <math.h>
#include <cuda_runtime.h>

#define BLOCKSIZE 128


__global__ void stencil(const int N, const float alpha, float *y, const float *x) {
    __shared__ float s_x[BLOCKSIZE + 2]; 

    int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int localIdx = threadIdx.x + 1;  

    if (globalIdx < N) {
        s_x[localIdx] = x[globalIdx];
    }

    if (threadIdx.x == 0) {
        if (globalIdx != 0) {
            s_x[0] = x[globalIdx - 1];  
        } else {
            s_x[0] = x[0];
        }
    }
    if (threadIdx.x == blockDim.x - 1) {
        if (globalIdx != N - 1) {
            s_x[localIdx + 1] = x[globalIdx + 1];  
        } else {
            s_x[localIdx + 1] = x[N - 1];
        }
    }

    __syncthreads();

    if (globalIdx < N) {
        float xM1 = s_x[localIdx - 1];
        float xP1 = s_x[localIdx + 1];
        y[globalIdx] = alpha * (2 * s_x[localIdx] - xP1 - xM1);
    }
}

int main(int argc, char * argv[]) {
    int N = 4096;
    if (argc > 1) {
        N = atoi(argv[1]);
    }

    int blockSize = BLOCKSIZE;
    float alpha = 1.0f;
    int numBlocks = (N + blockSize - 1) / blockSize;

    printf("N = %d, blockSize = %d, numBlocks = %d\n", N, blockSize, numBlocks);

    float *x = new float[N], *y = new float[N];
    for (int i = 0; i < N; ++i) {
        x[i] = 1.f;
    }

    float *d_x, *d_y;
    cudaMalloc((void **)&d_x, N * sizeof(float));
    cudaMalloc((void **)&d_y, N * sizeof(float));

    cudaMemcpy(d_x, x, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, y, N * sizeof(float), cudaMemcpyHostToDevice);

    stencil<<<numBlocks, blockSize>>>(N, alpha, d_y, d_x);

    cudaMemcpy(y, d_y, N * sizeof(float), cudaMemcpyDeviceToHost);

    bool correct = true;
    for (int i = 0; i < N; ++i) {
        if (fabs(y[i]) > 1e-5) {  
            correct = false;
            break;
        }
    }
    printf("%s\n", correct ? "Pass" : "Fail");

    int num_trials = 10;
    float time;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    for (int i = 0; i < num_trials; ++i) {
        stencil<<<numBlocks, blockSize>>>(N, alpha, d_y, d_x);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time, start, stop);

    printf("v2 runtime: %6.2f ms.\n", time);

    cudaFree(d_x);
    cudaFree(d_y);
    delete[] x;
    delete[] y;

    return 0;
}
