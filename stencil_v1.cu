#include <stdio.h>
#include <math.h>
#include <cuda_runtime.h>
#include <vector>

#define BLOCKSIZE 32
#define ALPHA 1.0f

__global__ void stencil(int N, float alpha, float *y, const float *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float xM1 = (i == 0) ? x[1] : x[i - 1];
        float xP1 = (i == N - 1) ? x[N - 2] : x[i + 1];
        y[i] = alpha * (2 * x[i] - xP1 - xM1);
    }
}

int main(int argc, char *argv[]) {
    int N = (argc > 1) ? atoi(argv[1]) : 4096;
    std::vector<float> x(N, 1.0f), y(N, 0.0f);

    float *d_x, *d_y;
    size_t size = N * sizeof(float);
    cudaMalloc(&d_x, size);
    cudaMalloc(&d_y, size);
    cudaMemcpy(d_x, x.data(), size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, y.data(), size, cudaMemcpyHostToDevice);

    int numBlocks = (N + BLOCKSIZE - 1) / BLOCKSIZE;
    stencil<<<numBlocks, BLOCKSIZE>>>(N, ALPHA, d_y, d_x);
    cudaMemcpy(y.data(), d_y, size, cudaMemcpyDeviceToHost);

    bool is_correct = true;
    for (int i = 0; i < N && is_correct; ++i) {
        if (y[i] != 0) is_correct = false;
    }
    printf("%s\n", is_correct ? "Pass" : "Fail");

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < 10; ++i) {
        stencil<<<numBlocks, BLOCKSIZE>>>(N, ALPHA, d_y, d_x);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float time = 0;
    cudaEventElapsedTime(&time, start, stop);
    printf("v1 time: %6.2f ms.\n", time);

    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}
