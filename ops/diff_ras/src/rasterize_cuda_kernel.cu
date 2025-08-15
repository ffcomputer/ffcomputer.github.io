#include <ATen/ATen.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include "rasterize_cuda.h"

const int CUDA_NUM_THREADS = 1024;

inline int GET_BLOCKS(const int N){
  return (N + CUDA_NUM_THREADS - 1) / CUDA_NUM_THREADS;
}

// for the older gpus atomicAdd with double arguments does not exist
#if  __CUDA_ARCH__ < 600 and defined(__CUDA_ARCH__)
static __inline__ __device__ double atomicAdd(double* address, double val) {
    unsigned long long int* address_as_ull = (unsigned long long int*)address;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
                __double_as_longlong(val + __longlong_as_double(assumed)));
    // Note: uses integer comparison to avoid hang in case of NaN (since NaN != NaN) } while (assumed != old);
    } while (assumed != old);
    return __longlong_as_double(old);
}
#endif

#define GET_DIRECT_4d(data, x0, x1, x2, x3, sd0, sd1, sd2, sd3)         \
  ((data)[(x0) * (sd0) + (x1) * (sd1) + (x2) * (sd2) + (x3) * (sd3)])

#define ADD_ATOMIC_4d(data, x0, x1, x2, x3, sd0, sd1, sd2, sd3, v)        \
  atomicAdd( data + (x0) * (sd0) + (x1) * (sd1) + (x2) * (sd2) + (x3) * (sd3), v )
#define ADD_ATOMIC_5d(data, x0, x1, x2, x3, x4, sd0, sd1, sd2, sd3, sd4, v) \
  atomicAdd( data + (x0) * (sd0) + (x1) * (sd1) + (x2) * (sd2) + (x3) * (sd3) + (x4)*(sd4), v )
#define SET_DIRECT_4d(data, x0, x1, x2, x3, sd0, sd1, sd2, sd3, v)        \
  ((data)[(x0) * (sd0) + (x1) * (sd1) + (x2) * (sd2) + (x3) * (sd3)]) = v

#define GET_DIRECT_3d(data, x0, x1, x2, sd0, sd1, sd2) \
  ((data)[(x0) * (sd0) + (x1) * (sd1) + (x2) * (sd2)])

#define SET_DIRECT_3d(data, x0, x1, x2, sd0, sd1, sd2, v)        \
  ((data)[(x0) * (sd0) + (x1) * (sd1) + (x2) * (sd2) ]) = v

#define GET_DIRECT_5d(data, x0, x1, x2, x3, x4, stride0, stride1, stride2, stride3, stride4) \
  ((data)[(x0)*(stride0)+(x1)*(stride1)+(x2)*(stride2)+(x3)*(stride3)+(x4)*(stride4)])

#define SET_DIRECT_5d(data, x0, x1, x2, x3, x4, stride0, stride1, stride2, stride3, stride4, value) \
  ((data)[(x0)*(stride0)+(x1)*(stride1)+(x2)*(stride2)+(x3)*(stride3)+(x4)*(stride4)] = (value))

#define CUDA_KERNEL_LOOP(i, n) \
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x)


const int MODE_BOUNDARY = 0;
const int MODE_MASK = 1;
const int MODE_HARD_MASK = 2;

template <typename scalar_t>
__global__ void inside_outside_cuda_kernel(
        const scalar_t* __restrict__ vertices,
        int batch_size,
        int number_vertices,
        scalar_t* rasterized,
        int height,
        int width) {
    // 1-D array of 1-D blocks.
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch_size * width * height) {
        return;
    }
    
    const int w = width;
    const int h = height;
    const int nv = number_vertices;

    // batch index.
    const int bi = i / (w * h);

    // pixel number (linear index)
    const int pn = i % (w * h);
    const int yp = pn / w;
    const int xp = pn % w;

    // cast a ray: William Randolph Franklin.
    int j = 0;
    int vertex_base = bi * nv * 2;
    scalar_t c = 0;
    for (int vn = 0, j = nv - 1; vn < nv; j = vn++) {
      scalar_t from_x = vertices[vertex_base + vn * 2];
      scalar_t from_y = vertices[vertex_base + vn * 2 + 1];
      scalar_t to_x = vertices[vertex_base + j * 2];
      scalar_t to_y = vertices[vertex_base + j * 2 + 1];
      
      if (((from_y > yp) != (to_y > yp)) && (xp < (to_x - from_x) * (yp - from_y) / (to_y - from_y) + from_x)) {
        c = !c;
      }
    }

    rasterized[i] = c == 0 ? -1.0 : 1.0;
}

template <typename scalar_t>
__global__ void forward_rasterize_cuda_kernel(
  const scalar_t* __restrict__ vertices,
  int batch_size,
  int number_vertices,
  scalar_t* rasterized,
  int* contribution_map,
  int height,
  int width,
  float inv_smoothness,
  int mode
) {
    // extern __shared__ float vertices_shared[];

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * width * height) {
      return;
    }

    const int w = width;
    const int h = height;
    const int nv = number_vertices;

    // Compute batch and pixel indices
    const int bi = idx / (w * h);
    const int pn = idx % (w * h);
    const int yp = pn / w;
    const int xp = pn % w;

    // Load vertices into shared memory
    // int vertex_base = bi * nv * 2;
    // for (int v = threadIdx.x; v < nv * 2; v += blockDim.x) {
    //   vertices_shared[v] = vertices[vertex_base + v];
    // }
    // __syncthreads();

    scalar_t min_dist = 2147483647;
    int vertex_base = bi * nv * 2;
    int closest_vertex = 0;

    #pragma unroll
    for (int j = 0; j < nv; ++j) {
      int p1_idx = j * 2;
      int p2_idx = ((j + 1) % nv) * 2;

      // scalar_t p1_x = vertices_shared[p1_idx];
      // scalar_t p1_y = vertices_shared[p1_idx + 1];
      // scalar_t p2_x = vertices_shared[p2_idx];
      // scalar_t p2_y = vertices_shared[p2_idx + 1];

      scalar_t p1_x = vertices[vertex_base + p1_idx];
      scalar_t p1_y = vertices[vertex_base + p1_idx + 1];
      scalar_t p2_x = vertices[vertex_base + p2_idx];
      scalar_t p2_y = vertices[vertex_base + p2_idx + 1];

      scalar_t dx = p2_x - p1_x;
      scalar_t dy = p2_y - p1_y;
      scalar_t len_sq = dx * dx + dy * dy + 1e-6f;

      scalar_t t = ((static_cast<scalar_t>(xp) - p1_x) * dx + (static_cast<scalar_t>(yp) - p1_y) * dy) / len_sq;
      t = max(0.0f, min(1.0f, t));

      scalar_t proj_x = t * dx + p1_x;
      scalar_t proj_y = t * dy + p1_y;

      scalar_t dist = (static_cast<scalar_t>(xp) - proj_x) * (static_cast<scalar_t>(xp) - proj_x) +
                      (static_cast<scalar_t>(yp) - proj_y) * (static_cast<scalar_t>(yp) - proj_y);

      if (dist < min_dist) {
          min_dist = dist;
          closest_vertex = j;
      }
    }

    scalar_t contribution;
    switch (mode) {
      case MODE_MASK:
        contribution = 1.0f / (1.0f + exp(-rasterized[idx] * min_dist / inv_smoothness));
        break;
      case MODE_HARD_MASK:
        contribution = (rasterized[idx] < 0.0f) ? 0.0f : 1.0f;
        break;
      default:
        contribution = exp(-min_dist / inv_smoothness);
        break;
    }

    rasterized[idx] = contribution;
    contribution_map[idx] = closest_vertex;
}

template <typename scalar_t>
__global__ void backward_rasterize_cuda_kernel(
  const scalar_t* __restrict__ vertices,
  const scalar_t* __restrict__ rasterized,
  const int* __restrict__ contribution_map,
  const scalar_t* __restrict__ grad_output,
  scalar_t* grad_vertices,
  int batch_size,
  int number_vertices,
  int width,
  int height,
  float inv_smoothness
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch_size * width * height) {
      return;
    }

    const int w = width;
    const int h = height;
    const int nv = number_vertices;

    // batch index.
    const int bi = i / (w * h);

    // pixel number (linear index)
    const int pn = i % (w * h);
    const int yp = pn / w;
    const int xp = pn % w;

    // produce dR/dv.
    int vn = contribution_map[i];
    int from_index = vn;
    int to_index = (vn + 1) % nv;
    int vertex_base = bi * nv * 2;

    scalar_t from_x = vertices[vertex_base + from_index * 2];
    scalar_t from_y = vertices[vertex_base + from_index * 2 + 1];
    scalar_t to_x = vertices[vertex_base + to_index * 2];
    scalar_t to_y = vertices[vertex_base + to_index * 2 + 1];

    scalar_t x2_sub_x1 = to_x - from_x;
    scalar_t y2_sub_y1 = to_y - from_y;
    scalar_t square_segment_length = x2_sub_x1 * x2_sub_x1 + y2_sub_y1 * y2_sub_y1 + 1e-6f;

    scalar_t x_sub_x1 = xp - from_x;
    scalar_t y_sub_y1 = yp - from_y;
    scalar_t x_sub_x2 = xp - to_x;
    scalar_t y_sub_y2 = yp - to_y;

    scalar_t dot_num = (x_sub_x1 * x2_sub_x1 + y_sub_y1 * y2_sub_y1);
    scalar_t dot = dot_num / square_segment_length;
    scalar_t x_proj = xp - (from_x + dot * x2_sub_x1);
    scalar_t y_proj = yp - (from_y + dot * y2_sub_y1);

    scalar_t grad_x1 = 0.0;
    scalar_t grad_y1 = 0.0;
    scalar_t grad_x2 = 0.0;
    scalar_t grad_y2 = 0.0;

    scalar_t in_out = rasterized[i] >= 0.5 ? 1.0 : -1.0;

    if (dot < 0) {
      grad_x1 = in_out * rasterized[i] * (1.0 - rasterized[i]) * -2 * x_sub_x1 / inv_smoothness;
      grad_y1 = in_out * rasterized[i] * (1.0 - rasterized[i]) * -2 * y_sub_y1 / inv_smoothness;
    } else if (dot > 1) {
      grad_x2 = in_out * rasterized[i] * (1.0 - rasterized[i]) * -2 * x_sub_x2 / inv_smoothness;
      grad_y2 = in_out * rasterized[i] * (1.0 - rasterized[i]) * -2 * y_sub_y2 / inv_smoothness;
    } else {
      scalar_t ss_x1 = -2.0 * x2_sub_x1;
      scalar_t ss_x2 = 2.0 * x2_sub_x1;
      scalar_t ss_y1 = -2.0 * y2_sub_y1;
      scalar_t ss_y2 = 2.0 * y2_sub_y1;

      scalar_t dot_x1 = ((-x2_sub_x1 - x_sub_x1) - dot * ss_x1) / square_segment_length;
      scalar_t dot_x2 = (x_sub_x1 - dot * ss_x2) / (square_segment_length);
      scalar_t dot_y1 = ((-y2_sub_y1 - y_sub_y1) - dot * ss_y1) / square_segment_length;
      scalar_t dot_y2 = (y_sub_y1 - dot * ss_y2) / square_segment_length;

      scalar_t x_proj_x1 = -1 - dot_x1 * x2_sub_x1 + dot;
      scalar_t x_proj_x2 = -(dot_x2 * x2_sub_x1 + dot);
      scalar_t y_proj_y1 = -1 - dot_y1 * y2_sub_y1 + dot;
      scalar_t y_proj_y2 = -(dot_y2 * y2_sub_y1 + dot);

      scalar_t y_proj_x1 = -dot_x1 * y2_sub_y1;
      scalar_t y_proj_x2 = -dot_x2 * y2_sub_y1;
      scalar_t x_proj_y1 = -dot_y1 * x2_sub_x1;
      scalar_t x_proj_y2 = -dot_y2 * x2_sub_x1;

      grad_x1 = in_out * rasterized[i] * (1.0 - rasterized[i]) * (2.0 * x_proj * x_proj_x1 + 2.0 * y_proj * y_proj_x1) / inv_smoothness;
      grad_x2 = in_out * rasterized[i] * (1.0 - rasterized[i]) * (2.0 * x_proj * x_proj_x2 + 2.0 * y_proj * y_proj_x2) / inv_smoothness;
      grad_y1 = in_out * rasterized[i] * (1.0 - rasterized[i]) * (2.0 * x_proj * x_proj_y1 + 2.0 * y_proj * y_proj_y1) / inv_smoothness;
      grad_y2 = in_out * rasterized[i] * (1.0 - rasterized[i]) * (2.0 * x_proj * x_proj_y2 + 2.0 * y_proj * y_proj_y2) / inv_smoothness;
    }

    grad_x1 *= grad_output[i];
    grad_x2 *= grad_output[i];
    grad_y1 *= grad_output[i];
    grad_y2 *= grad_output[i];

    atomicAdd(grad_vertices + bi * nv * 2 + from_index * 2, grad_x1);
    atomicAdd(grad_vertices + bi * nv * 2 + from_index * 2 + 1, grad_y1);
    atomicAdd(grad_vertices + bi * nv * 2 + to_index * 2, grad_x2);
    atomicAdd(grad_vertices + bi * nv * 2 + to_index * 2 + 1, grad_y2);
}

std::vector<at::Tensor> forward_rasterize_cuda(
        at::Tensor vertices,
        at::Tensor rasterized,
        at::Tensor contribution_map,
        int width,
        int height,
        float inv_smoothness,
        int mode) {
    const auto batch_size = vertices.size(0);
    const auto number_vertices = vertices.size(1);
    const int threads = 512;

    // each block processes some 512 sized chunk of the output image.
    const dim3 blocks ((batch_size * width * height - 1) / threads + 1);

    if ((mode == MODE_MASK) || (mode == MODE_HARD_MASK)) {
      // determine whether each point is inside or outside.
      AT_DISPATCH_FLOATING_TYPES(vertices.type(), "inside_outside_cuda", ([&] {
            inside_outside_cuda_kernel<scalar_t><<<blocks, threads>>>(
              vertices.data<scalar_t>(),
              batch_size,
              number_vertices,
              rasterized.data<scalar_t>(),
              height,
              width);
          }));
    }

    if (mode != MODE_HARD_MASK) {
        AT_DISPATCH_FLOATING_TYPES(vertices.type(), "forward_rasterize_cuda", ([&] {
        forward_rasterize_cuda_kernel<scalar_t><<<blocks, threads>>>(
            vertices.data<scalar_t>(),
	          batch_size,
            number_vertices,
            rasterized.data<scalar_t>(),
            contribution_map.data<int>(),
            height,
            width,
            inv_smoothness,
            mode);
        }));
     }

    cudaError_t err = cudaGetLastError();
    err = cudaGetLastError();
    if (err != cudaSuccess) 
        printf("Error in forward_rasterize: %s\n", cudaGetErrorString(err));

    return { rasterized, contribution_map };
}

at::Tensor backward_rasterize_cuda(
        at::Tensor vertices,
        at::Tensor rasterized,
        at::Tensor contribution_map,
        at::Tensor grad_output,
        at::Tensor grad_vertices,
        int width,
        int height,
        float inv_smoothness,
        int mode) {
    const auto batch_size = vertices.size(0);
    const auto number_vertices = vertices.size(1);
    const int threads = 512;
    const dim3 blocks ((batch_size * width * height - 1) / threads + 1);

    AT_DISPATCH_FLOATING_TYPES(vertices.type(), "backward_rasterize_cuda", ([&] {
      backward_rasterize_cuda_kernel<scalar_t><<<blocks, threads>>>(
          vertices.data<scalar_t>(),
          rasterized.data<scalar_t>(),
          contribution_map.data<int>(),
          grad_output.data<scalar_t>(),
          grad_vertices.data<scalar_t>(),
          batch_size,
          number_vertices,
          width,
          height,
          inv_smoothness);
      }));

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) 
        printf("Error in backward_rasterize: %s\n", cudaGetErrorString(err));

    return grad_vertices;
}
