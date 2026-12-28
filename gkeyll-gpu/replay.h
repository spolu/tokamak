// Optional standalone operator screen. Never include in scored solver runs.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <gkyl_array.h>

extern int miller_diffusion_replay(const struct gkyl_hyper_dg *, const struct gkyl_range *,
  const struct gkyl_array *, struct gkyl_array *, struct gkyl_array *, int);

// Compare all FP64 bits, including padding. Verify the operation did work.
static long replay_changed(const struct gkyl_array *input, const struct gkyl_array *ref,
  const struct gkyl_array *test)
{
  const size_t n = ref->ncomp*ref->size, chunk = 1u << 18;
  double *a = malloc(3*chunk*sizeof(double));
  if (!a) abort();
  double *b = a+chunk, *c = b+chunk;
  long changed = 0;
  for (size_t i = 0; i < n; i += chunk) {
    size_t count = n-i < chunk ? n-i : chunk, bytes = count*sizeof(double);
    gkyl_cu_memcpy(a, (const double *)input->data+i, bytes, GKYL_CU_MEMCPY_D2H);
    gkyl_cu_memcpy(b, (const double *)ref->data+i, bytes, GKYL_CU_MEMCPY_D2H);
    gkyl_cu_memcpy(c, (const double *)test->data+i, bytes, GKYL_CU_MEMCPY_D2H);
    if (memcmp(b, c, bytes)) return -1;
    for (size_t k = 0; k < count; ++k) {
      if (!isfinite(a[k]) || !isfinite(b[k])) return -1;
      changed += a[k] != b[k];
    }
  }
  free(a);
  return changed;
}

static void screen_diffusion(struct gkyl_dg_updater_collisions *lbo,
  const struct gkyl_range *r, const struct gkyl_array *f,
  const struct gkyl_array *rate, const struct gkyl_array *rhs)
{
  static const struct gkyl_dg_updater_collisions *seen[2];
  static int count;
  for (int i = 0; i < count; ++i) if (seen[i] == lbo) return;
  if (count == 2 || !lbo->use_gpu || r->volume != 1327104 || rhs->ncomp != 48 ||
      rate->ncomp != 1 || rhs->elemsz != 8 || rate->elemsz != 8) abort();
  const int species = count++;
  seen[species] = lbo;
  const int threads[] = {0, 64, 128, 256};
  struct gkyl_array *out[4], *cfl[4];
  double times[8][4];
  for (int k = 0; k < 4; ++k) {
    out[k] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 48, rhs->size);
    cfl[k] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, rate->size);
  }
  // One warmup each. Rotate order; perform exactly two cycles. Copy the
  // same additive RHS and CFL (including drag) before each timed invocation.
  for (int rep = -1; rep < 8; ++rep) {
    for (int j = 0; j < 4; ++j) {
      int k = (j+rep+4)%4;
      gkyl_array_copy(out[k], rhs);
      gkyl_array_copy(cfl[k], rate);
      struct timespec begin = gkyl_wall_clock();
      if (k == 0) gkyl_hyper_dg_advance(lbo->diff, r, f, cfl[k], out[k]);
      else if (!miller_diffusion_replay(lbo->diff, r, f, cfl[k], out[k], threads[k])) abort();
      double elapsed = gkyl_time_diff_now_sec(begin);
      if (cudaGetLastError() != cudaSuccess || !(elapsed > 0.)) abort();
      if (rep >= 0) times[rep][k] = elapsed;
    }
  }
  for (int k = 1; k < 4; ++k) {
    long nrhs = replay_changed(rhs, out[0], out[k]);
    long ncfl = replay_changed(rate, cfl[0], cfl[k]);
    printf("DIFF check %d %d %ld %ld\n", species, threads[k], nrhs, ncfl);
    fflush(stdout);
    if (nrhs <= 0 || ncfl <= 0) abort();
  }
  for (int rep = 0; rep < 8; ++rep)
    printf("DIFF seconds %d %d %.12g %.12g %.12g %.12g\n", species, rep,
      times[rep][0], times[rep][1], times[rep][2], times[rep][3]);
  fflush(stdout);
  for (int k = 0; k < 4; ++k) {
    gkyl_array_release(out[k]);
    gkyl_array_release(cfl[k]);
  }
}
