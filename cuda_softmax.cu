#include <cuda_runtime.h>
#include <cfloat>

__device__ float atomicMaxFloat(float* addr, float val) {
    int* int_addr = (int*) addr;
    int old = *int_addr, assumed;
    do {
        assumed = old;
        old = atomicCAS(int_addr, assumed,
                        __float_as_int(fmaxf(val, __int_as_float(assumed))));
    } while (assumed != old);
    return __int_as_float(old);
}

// First-pass kernel: compute sum per block
__global__ void expsum_kernel_block(const float* input, const float* max, float* partial, int N) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < N) ? __expf(input[i] - *max) : 0;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = sdata[0];
}

// Second-pass kernel: reduce the block sums
__global__ void expsum_kernel_final(float* partial, float* exp_sum, int num_blocks) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x)
        sum += partial[i];
    __shared__ float sdata[256]; // assuming <=256 threads
    int tid = threadIdx.x;
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) *exp_sum = sdata[0];
}

// softmax kernel unchanged
__global__ void softmax_kernel(const float* input, const float* max, const float* exp_sum, float* output, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N)
        output[i] = __expf(input[i] - *max) / *exp_sum;
}

__global__ void compute_max(const float* input, float* max, int N) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < N) ? input[i] : -FLT_MAX;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }
    if (tid == 0) atomicMaxFloat(max, sdata[0]);
}

extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    float* max;
    cudaMalloc(&max, sizeof(float));
    float h_min = -FLT_MAX;
    cudaMemcpy(max, &h_min, sizeof(float), cudaMemcpyHostToDevice);
    float* exp_sum;
    cudaMalloc(&exp_sum, sizeof(float));
    cudaMemset(exp_sum, 0, sizeof(float));
    // Allocate partial sums
    float* partial;
    cudaMalloc(&partial, blocksPerGrid * sizeof(float));
    // Compute max
    compute_max<<<blocksPerGrid, threadsPerBlock, threadsPerBlock * sizeof(float)>>>(input, max, N);
    // First-pass exponential sum per block
    expsum_kernel_block<<<blocksPerGrid, threadsPerBlock, threadsPerBlock * sizeof(float)>>>(input, max, partial, N);
    // Second-pass reduce block sums
    expsum_kernel_final<<<1, threadsPerBlock>>>(partial, exp_sum, blocksPerGrid);
    // Softmax
    softmax_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, max, exp_sum, output, N);
    cudaFree(max);
    cudaFree(exp_sum);
    cudaFree(partial);
    cudaDeviceSynchronize();
}

