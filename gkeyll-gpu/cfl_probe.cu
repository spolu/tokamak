// Standalone diagnostic. No time evolution or changes to the measured library.
#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cub/cub.cuh>
extern "C" {
#include <gkyl_array_reduce.h>
}

static void check(cudaError_t result)
{
  if (result != cudaSuccess) {
    fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
    exit(2);
  }
}

// Finite scalar FP64 inputs, one positive-volume Miller subrange. The only
// writer per block is thread zero. Kernel completion orders the two passes.
constexpr int threads = 256;
using Block = cub::BlockReduce<double, threads>;

__global__ static void partial_max(const double *data, gkyl_range r, double *blocks)
{
  __shared__ Block::TempStorage scratch;
  long i = blockIdx.x * blockDim.x + threadIdx.x;
  double value = -DBL_MAX;
  if (i < r.volume) {
    int idx[GKYL_MAX_DIM];
    gkyl_sub_range_inv_idx(&r, i, idx);
    value = data[gkyl_range_idx(&r, idx)];
  }
  double peak = Block(scratch).Reduce(value, cub::Max());
  if (threadIdx.x == 0) blocks[blockIdx.x] = peak;
}

__global__ static void final_max(const double *blocks, int count, double *out)
{
  __shared__ Block::TempStorage scratch;
  double value = -DBL_MAX;
  for (int i = threadIdx.x; i < count; i += blockDim.x)
    value = fmax(value, blocks[i]);
  double peak = Block(scratch).Reduce(value, cub::Max());
  if (threadIdx.x == 0) *out = peak;
}

static bool probe(bool host_only, const char *name, const int *cells, long spike, double peak)
{
  const int lo[] = {1,1,1,1,1}, ghost_lo[] = {0,0,0,1,1};
  int ghost_hi[] = {cells[0]+1,cells[1]+1,cells[2]+1,cells[3],cells[4]};
  gkyl_range padded, local;
  gkyl_range_init(&padded, 5, ghost_lo, ghost_hi);
  gkyl_sub_range_init(&local, &padded, lo, cells);
  if (spike < 0) spike = local.volume - 1;
  auto *host = gkyl_array_new(GKYL_DOUBLE, 1, padded.volume);
  double *data = static_cast<double *>(host->data);
  std::fill_n(data, padded.volume, 1.e30); // ghosts must never win
  gkyl_range_iter it;
  gkyl_range_iter_init(&it, &local);
  long count = 0;
  while (gkyl_range_iter_next(&it)) {
    data[gkyl_range_idx(&local, it.idx)] = count == spike ? peak : peak - 1 - count % 17;
    ++count;
  }
  double cpu;
  gkyl_array_reduce_range(&cpu, host, GKYL_MAX, &local);
  if (count != local.volume || cpu != peak) exit(3);
  // Check the GPU indexing formula independently against the CPU iterator.
  for (long i = 0; i < count; ++i) {
    int idx[GKYL_MAX_DIM];
    gkyl_sub_range_inv_idx(&local, i, idx);
    if (data[gkyl_range_idx(&local, idx)] != (i == spike ? peak : peak - 1 - i % 17)) exit(4);
  }
  if (host_only) {
    printf("%s: %ld cells, CPU and indexing OK\n", name, count);
    gkyl_array_release(host);
    return true;
  }

  auto *gpu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, padded.volume);
  gkyl_array_copy(gpu, host);
  int n = (count + threads - 1) / threads;
  double *blocks, *out;
  check(cudaMalloc(&blocks, n * sizeof(double)));
  check(cudaMalloc(&out, sizeof(double)));
  constexpr int repeats = 32;
  int stock_errors = 0, two_pass_errors = 0;
  for (int i = 0; i < repeats; ++i) {
    double stock, two_pass;
    // Same device buffer on every invocation. Poison each destination first.
    check(cudaMemset(out, 0xff, sizeof(double)));
    gkyl_array_reduce_range(out, gpu, GKYL_MAX, &local);
    check(cudaGetLastError());
    check(cudaMemcpy(&stock, out, sizeof(double), cudaMemcpyDeviceToHost));
    check(cudaMemset(out, 0xff, sizeof(double)));
    partial_max<<<n, threads>>>(static_cast<const double *>(gpu->data), local, blocks);
    check(cudaGetLastError());
    final_max<<<1, threads>>>(blocks, n, out);
    check(cudaGetLastError());
    check(cudaMemcpy(&two_pass, out, sizeof(double), cudaMemcpyDeviceToHost));
    stock_errors += memcmp(&stock, &cpu, sizeof(double)) != 0;
    two_pass_errors += memcmp(&two_pass, &cpu, sizeof(double)) != 0;
  }
  printf("%s: %ld cells, %d repetitions, stock mismatches %d, two-pass mismatches %d\n",
    name, count, repeats, stock_errors, two_pass_errors);
  check(cudaFree(out));
  check(cudaFree(blocks));
  gkyl_array_release(gpu);
  gkyl_array_release(host);
  return !stock_errors && !two_pass_errors;
}

int main(int argc, char **argv)
{
  bool host = argc == 2 && !strcmp(argv[1], "--host");
  if (!host && (argc != 2 || strcmp(argv[1], "--gpu"))) return 64;
  const int phase[] = {36,24,16,12,8}, tail[] = {7,5,3,3,5};
  bool ok = probe(host, "first", phase, 0, 100.);
  ok &= probe(host, "middle", phase, 36*24*16*12*8 / 2, 100.);
  ok &= probe(host, "last", phase, -1, 100.);
  ok &= probe(host, "negative-tail", tail, -1, -2.);
  return ok ? 0 : 1;
}
