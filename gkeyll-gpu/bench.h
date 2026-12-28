#include <stdint.h>
#include <string.h>
#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_dg_updater_lbo_gyrokinetic.h>
#include <nvtx3/nvToolsExt.h>

extern long bench_launch_mode(int mode);

// Compare all FP64 bits, including upper ghost faces, without a second 1 GB host copy.
static int same_finite(const struct gkyl_array *a, const struct gkyl_array *b)
{
  const size_t chunk = 1u << 18;
  uint64_t *x = malloc(2 * chunk * sizeof *x), *y;
  if (!x || a->size != b->size || a->ncomp != b->ncomp || a->elemsz != 8 || b->elemsz != 8)
    return 0;
  y = x + chunk;
  const size_t size = a->size * a->ncomp;
  int ok = 1, nonzero = 0;
  for (size_t i = 0; i < size && ok; i += chunk) {
    size_t n = size-i < chunk ? size-i : chunk;
    gkyl_cu_memcpy(x, (const double *)a->data + i, n*8, GKYL_CU_MEMCPY_D2H);
    gkyl_cu_memcpy(y, (const double *)b->data + i, n*8, GKYL_CU_MEMCPY_D2H);
    if (memcmp(x, y, n*8)) ok = 0;
    for (size_t j = 0; j < n; ++j) {
      if (((x[j] >> 52) & 0x7ff) == 0x7ff) ok = 0;
      if (x[j] << 1) nonzero = 1;
    }
  }
  free(x);
  return ok && nonzero;
}

static int replay_flux(gkyl_gyrokinetic_app *app, int i)
{
  struct gk_species *s = &app->species[i];
  struct gk_collisionless *op = &s->collisionless;
  if (s->local.volume != 1327104 || s->f->ncomp != 48 || op->flux_surf->ncomp != 88)
    return 0;
  struct gkyl_array *flux[2], *cfl[2];
  double elapsed[2] = {0};
  for (int k = 0; k < 2; k++) {
    flux[k] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 88, op->flux_surf->size);
    cfl[k] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, s->cflrate->size);
  }
  // One warmup pair, then four alternating pairs on identical inputs. No solver mutation.
  long initial = bench_launch_mode(0);
  for (int r = 0; r < 5; r++) {
    for (int j = 0; j < 2; j++) {
      int k = (j+r) % 2;
      bench_launch_mode(k);
      gkyl_array_clear(flux[k], 0.0);
      gkyl_array_clear(cfl[k], 0.0);
      struct timespec begin = gkyl_wall_clock();
      gkyl_gk_collisionless_flux_surf(op->surf_flux_op, &app->local, &s->local,
        &app->local_ext, &s->local_ext, s->gyro_phi, s->f, flux[k], cfl[k]);
      double secs = gkyl_time_diff_now_sec(begin);
      if (r) elapsed[k] += secs;
      if (cudaGetLastError() != cudaSuccess) return 0;
    }
  }
  int ok = bench_launch_mode(0) - initial == 10 && same_finite(flux[0], flux[1])
    && same_finite(cfl[0], cfl[1]);
  for (int k = 0; k < 2; k++) {
    gkyl_array_release(flux[k]);
    gkyl_array_release(cfl[k]);
  }
  printf("PILOT replay %d %d %.9g %.9g\n", i, ok, elapsed[0]/4, elapsed[1]/4);
  return ok;
}

struct sample {
  struct gkyl_gyrokinetic_stat st;
  double drag[2], diff[2];
  long launches;
};

static struct sample snapshot(gkyl_gyrokinetic_app *app, int mode)
{
  struct sample a = { .st = gkyl_gyrokinetic_app_stat(app), .launches = bench_launch_mode(mode) };
  for (int i = 0; i < 2; ++i) {
    struct gkyl_dg_updater_lbo_gyrokinetic_tm tm =
      gkyl_dg_updater_lbo_gyrokinetic_get_tm(app->species[i].lbo.coll_slvr);
    a.drag[i] = tm.drag_tm;
    a.diff[i] = tm.diff_tm;
  }
  return a;
}

static void report(const struct sample *a, const struct sample *b)
{
#define DELTA(field) (b->st.field - a->st.field)
  printf("PILOT counters %ld %ld %ld %ld %ld\n", DELTA(nup), DELTA(nfeuler),
    DELTA(nstage_2_fail), DELTA(nstage_3_fail), b->launches - a->launches);
  printf("PILOT timers %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g\n",
    DELTA(time_loop_tm), DELTA(species_coll_tm), DELTA(species_collisionless_tm),
    DELTA(species_src_tm), DELTA(species_coll_mom_tm), DELTA(field_tm),
    DELTA(fwd_euler_step_f_tm), DELTA(time_stepper_arithmetic_tm),
    b->drag[0]-a->drag[0], b->diff[0]-a->diff[0], b->drag[1]-a->drag[1], b->diff[1]-a->diff[1]);
#undef DELTA
}
