#include <stdio.h>
#include <math.h>
#include <cassert>
#include <cuda_runtime.h>

#define BLOCKSIZE 32
#define TM 1

__global__ void matmul(int N, const float *A, const float *B, float *C) {
  
  const int cRow = blockIdx.x;
  const int cCol = blockIdx.y;

  __shared__ float s_A[BLOCKSIZE * BLOCKSIZE];
  __shared__ float s_B[BLOCKSIZE * BLOCKSIZE];

  const int numThreadsBlocktile = BLOCKSIZE * BLOCKSIZE / (TM * TM);
  assert(numThreadsBlocktile == blockDim.x);

  const int threadCol = threadIdx.x % BLOCKSIZE;
  const int threadRow = threadIdx.x / BLOCKSIZE;
  const int stride = numThreadsBlocktile / BLOCKSIZE;

  A += cRow * BLOCKSIZE * N;                    
  B += cCol * BLOCKSIZE;                       
  C += cRow * BLOCKSIZE * N + cCol * BLOCKSIZE; 

  float threadResults[TM*TM] = {0.0};
  float regM[TM] = {0.0};
  float regN[TM] = {0.0};

  for (int blkIdx = 0; blkIdx < N; blkIdx += BLOCKSIZE) {

    s_A[threadRow * BLOCKSIZE + threadCol] = A[threadRow * N + threadCol];
    s_B[threadRow * BLOCKSIZE + threadCol] = B[threadRow * N + threadCol];

    for (int loadOffset = 0; loadOffset < BLOCKSIZE; loadOffset += stride) {
      s_A[(threadRow + loadOffset) * BLOCKSIZE + threadCol] = A[(threadRow + loadOffset) * N + threadCol];
      s_B[(threadRow + loadOffset) * BLOCKSIZE + threadCol] = B[(threadRow + loadOffset) * N + threadCol];
    }

    __syncthreads();

    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    for (int dotIdx = 0; dotIdx < BLOCKSIZE; ++dotIdx) {

        for (uint i = 0; i < TM; ++i) {
            regM[i] = s_A[(threadRow * TM + i) * BLOCKSIZE + dotIdx];
        }
        for (uint i = 0; i < TM; ++i) {
            regN[i] = s_B[dotIdx * BLOCKSIZE + threadCol * TM + i];
        }
        for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
            for (uint resIdxN = 0; resIdxN < TM; ++resIdxN) {
            threadResults[resIdxM * TM + resIdxN] +=
                regM[resIdxM] * regN[resIdxN];
            }
        }


    }

    __syncthreads();
  }

  for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
    for (uint resIdxN = 0; resIdxN < TM; ++resIdxN) {
      C[(threadRow * TM + resIdxM) * N + threadCol * TM + resIdxN] +=
        threadResults[resIdxM * TM + resIdxN];
    }
  }
}

int main(int argc, char * argv[]){

  int N = 4096;
  if (argc > 1){
    N = atoi(argv[1]);
  }

  float * A = new float[N * N];
  float * B = new float[N * N];
  float * C = new float[N * N];

  for (int i = 0; i < N * N; ++i){
    A[i] = 0.f;
    B[i] = 0.f;
    C[i] = 0.f;
  }
  for (int i = 0; i < N; ++i){
    A[i + i * N] = 1.f; 
    B[i + i * N] = 1.f; 
  }

  float * d_A;
  float * d_B;
  float * d_C;
  int size = N * N * sizeof(float);
  cudaMalloc((void **) &d_A, size);
  cudaMalloc((void **) &d_B, size);
  cudaMalloc((void **) &d_C, size);
  
  cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_C, C, size, cudaMemcpyHostToDevice);

  int numBlocks = (N + BLOCKSIZE - 1) / BLOCKSIZE; 
  printf("N = %d, numBlocks * blockSize = %d\n", N, numBlocks * BLOCKSIZE);
  dim3 gridDims(numBlocks, numBlocks);
  dim3 blockDims(BLOCKSIZE * BLOCKSIZE);
  matmul <<< gridDims, blockDims >>> (N, d_A, d_B, d_C);

  cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);
  
  float error = 0.f;
  for (int i = 0; i < N; ++i){
    for (int j = 0; j < N; ++j){
      float Cij = 0.f;
      if (i==j){
	Cij = 1.f;
      }
      float diff = C[j + i * N] - Cij;
      error += fabs(diff);
    }
  }
  printf("error = %f\n", error);

#if 1
  int num_trials = 10;
  float time;
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start, 0);

  for (int i = 0; i < num_trials; ++i){
    matmul <<< gridDims, blockDims >>> (N, d_A, d_B, d_C);
  }

  cudaEventRecord(stop, 0);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&time, start, stop);
  
  printf("Time to run kernel 10x: %6.2f ms.\n", time);
  
#endif

  return 0;
}
