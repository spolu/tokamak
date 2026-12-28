// Audit only. Compare the entire additive output, including padding. Require
// finite FP64 values, exact bit equality and at least one changed coefficient.
__global__ static void miller_compare(const unsigned long long *before,
  const unsigned long long *ref, const unsigned long long *out, size_t n, unsigned *status)
{
  unsigned flags = 0;
  const unsigned long long exponent = 0x7ff0000000000000ULL;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const auto a = before[i], b = ref[i];
    if ((a & exponent) == exponent || (b & exponent) == exponent || b != out[i]) flags |= 2;
    if (a != b && ((a | b) << 1)) flags |= 1;
  }
  if (__any_sync(0xffffffff, flags & 2) && !(threadIdx.x % 32)) atomicOr(status, 2u);
  if (__any_sync(0xffffffff, flags & 1) && !(threadIdx.x % 32)) atomicOr(status, 1u);
}

extern "C" int miller_audit(const gkyl_array *before, const gkyl_array *ref, const gkyl_array *out)
{
  using Bits = const unsigned long long *;
  unsigned *device = nullptr, result = 0;
  if (cudaMalloc(&device, sizeof result) != cudaSuccess) return 0;
  if (cudaMemset(device, 0, sizeof result) != cudaSuccess) return 0;
  miller_compare<<<1024, 256>>>(static_cast<Bits>(before->data), static_cast<Bits>(ref->data),
    static_cast<Bits>(out->data), before->size * before->ncomp, device);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpy(&result, device, sizeof result, cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
  return cudaFree(device) == cudaSuccess && result == 1;
}
