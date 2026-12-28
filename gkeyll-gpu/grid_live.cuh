// Included after the instrumented launch helper. One process and host thread.
extern "C" int miller_audit(const gkyl_array *, const gkyl_array *, const gkyl_array *);
static int live_mode;
static long small_calls, shadow_calls;
static gkyl_array *reference[2], *zeros[2];

extern "C" void grid_begin(int mode)
{
  if (live_mode || mode < 20 || mode > 22) abort();
  live_mode = mode;
}

extern "C" void grid_report(void)
{
  printf("PILOT grids %d %ld %ld\n", live_mode, small_calls, shadow_calls);
  if (live_mode == 22) {
    for (int i = 0; i < 2; ++i) {
      gkyl_array_release(reference[i]);
      gkyl_array_release(zeros[i]);
    }
  }
}

void gkyl_gk_collisionless_flux_surf_cu(struct gkyl_gk_collisionless_flux *up,
  const gkyl_range *conf, const gkyl_range *phase, const gkyl_range *conf_ext,
  const gkyl_range *phase_ext, const gkyl_array *phi, const gkyl_array *fin,
  gkyl_array *flux, gkyl_array *cfl)
{
  ++bench_flux_calls;
  if (live_mode && bench_grid != (live_mode != 20)) abort();
  if (live_mode && bench_grid) ++small_calls;
  gkyl_array *out[] = {flux, cfl};
  if (live_mode == 22) {
    for (int i = 0; i < 2; ++i) {
      const auto *a = out[i];
      if (!reference[i]) {
        reference[i] = gkyl_array_cu_dev_new(GKYL_DOUBLE, a->ncomp, a->size);
        zeros[i] = gkyl_array_cu_dev_new(GKYL_DOUBLE, a->ncomp, a->size);
        gkyl_array_clear(zeros[i], 0.);
      }
      if (a->type != GKYL_DOUBLE || reference[i]->size != a->size ||
          reference[i]->ncomp != a->ncomp) abort();
      gkyl_array_copy(reference[i], a);
    }
    launch_flux(0, up, conf, phase, conf_ext, phase_ext, phi, fin, reference[0], reference[1]);
  }
  launch_flux(bench_grid, up, conf, phase, conf_ext, phase_ext, phi, fin, flux, cfl);
  if (live_mode == 22) {
    // Flux faces can be overwritten, not incremented. Test nonzero output,
    // not a change from the previous call on a potentially repeated state.
    for (int i = 0; i < 2; ++i) {
      if (!miller_audit(zeros[i], reference[i], out[i])) {
        fprintf(stderr, "Grid parity failure: call=%ld array=%d\n", small_calls, i);
        abort();
      }
    }
    ++shadow_calls;
  }
}
