// Single-process, single-host-thread benchmark only. Both modes use the same cubin.
static int bench_grid;
static long bench_flux_calls;
extern "C" long bench_launch_mode(int mode)
{
  bench_grid = mode;
  return bench_flux_calls;
}
