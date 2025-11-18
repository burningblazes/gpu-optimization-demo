#include <cuda_runtime.h>

#define BLOCKSIZE 128 
//Version 0 kernel
__global__ void partial_reduction0(const int N, float *x_reduced, const float *x){
  
  __shared__ float s_x[BLOCKSIZE];

  const int i = blockDim.x * 2*blockIdx.x + threadIdx.x;
  const int tid = threadIdx.x;
  
  s_x[tid] = 0.f;
  if (i < N){
    s_x[tid] = x[i] + x[i + blockDim.x];
  }

  int alive = blockDim.x;
  int s = 1;
  while (alive > 1){
    __syncthreads(); 
    if (tid % (2*s) == 0){
      s_x[tid] += s_x[tid + s];
    }
    s *= 2;
    alive /= 2; 
  }


  if (tid==0){
    x_reduced[blockIdx.x] = s_x[0];
  }
}

// Version 1 Kernel
__global__ void partial_reduction(const int N, float *x_reduced, const float *x){
  
  __shared__ float s_x[BLOCKSIZE];
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  const int tid = threadIdx.x;

  if (i < N){
    s_x[tid] = x[i];
  }

  int alive = blockDim.x;
  
  while (alive > 1){
    __syncthreads(); 
    alive /= 2; 
    if (tid < alive){
      s_x[tid] += s_x[tid + alive];
    }
  }

  if (tid==0){
    x_reduced[blockIdx.x] = s_x[0];
  }
}

// Version 2 Kernel
__global__ void partial_reduction_opt(const int N, float *x_reduced, const float *x){
    __shared__ float s_x[BLOCKSIZE];

    int i = blockDim.x * 2 * blockIdx.x + threadIdx.x;
    int tid = threadIdx.x;

    s_x[tid] = 0.f;
    if (i < N) {
        s_x[tid] = x[i];
        if (i + blockDim.x < N) {
            s_x[tid] += x[i + blockDim.x];
        }
    }

    int alive = blockDim.x;
  
    while (alive > 1){
        __syncthreads(); 
        alive /= 2; 
        if (tid < alive){
            s_x[tid] += s_x[tid + alive];
        }
    }

    if (tid == 0) {
        x_reduced[blockIdx.x] = s_x[0];
    }
}
