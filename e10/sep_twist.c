/* Standalone E10-SEP test: apply the pinned Gkeyll twist-shift on a single
 * periodic ghost plane. No plasma evolution. Binary stdin and stdout. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <gkyl_bc_twistshift.h>
#include <gkyl_rect_decomp.h>

enum { NX = 12, NY = 24 };
static void shift(double t, const double *x, double *out, void *ctx) {
  /* P1 nodal shift projection evaluates the callback at radial edges. */
  int i = (int) lround(x[0]*300);
  if (i < 0 || i > NX || fabs(x[0]*300-i) > 1e-8) abort();
  out[0] = ((const double *)ctx)[i];
}

int main(int argc, char **argv) {
  if (argc != 4) return 1;
  int ndim = atoi(argv[1]), edge = atoi(argv[2]), count = atoi(argv[3]);
  if ((ndim != 3 && ndim != 5) || (edge != 0 && edge != 1) || count < 1 || count > 200) return 2;
  const double ly = 0.18426927174562848;
  const double lower[] = {0, -0.5*ly, -M_PI+5e-11, -1, 0};
  const double upper[] = {0.1200000000000001, 0.5*ly, M_PI-5e-11, 1, 1};
  /* Two velocity cells exercise distinct columns, with the original 48
   * coefficients per cell. The translation acts independently in velocity. */
  const int cells[] = {36, NY, 16, 2, 1}, ghost[] = {1,1,1,0,0};
  struct gkyl_rect_grid grid;
  struct gkyl_basis basis;
  struct gkyl_range ext, local, update;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  if (ndim == 3) gkyl_cart_modal_serendip(&basis, 3, 1);
  else gkyl_cart_modal_gkhybrid(&basis, 3, 2);
  gkyl_create_grid_ranges(&grid, ghost, &ext, &local);
  int lo[] = {1,1,0,1,1}, hi[] = {NX,NY,17,2,1};
  gkyl_sub_range_init(&update, &ext, lo, hi);
  double samples[NX+1];
  if (fread(samples, sizeof(double), NX+1, stdin) != NX+1) return 3;
  struct gkyl_bc_twistshift_inp inp = {
    .bc_dir = 2, .shift_dir = 1, .shear_dir = 0,
    .edge = edge ? GKYL_UPPER_EDGE : GKYL_LOWER_EDGE, .cdim = 3,
    .bcdir_ext_update_r = update, .num_ghost = ghost,
    .basis = basis, .grid = grid, .shift_func = shift,
    .shift_func_ctx = samples, .use_gpu = false,
  };
  struct gkyl_bc_twistshift *op = gkyl_bc_twistshift_new(&inp);
  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, ext.volume);
  const size_t n = basis.num_basis;
  for (int t = 0; t < count; t++) {
    for (int pass = 0; pass <= 1; pass++) {
      if (pass) gkyl_bc_twistshift_advance(op, a, a);
      for (int i = 1; i <= NX; i++) for (int j = 1; j <= NY; j++)
        for (int v = 1; v <= (ndim == 3 ? 1 : 2); v++) {
          const int idx[] = {i,j,edge ? 17 : 0,v,1};
          double *p = gkyl_array_fetch(a, gkyl_range_idx(&update, idx));
          size_t done = pass ? fwrite(p, sizeof(double), n, stdout) : fread(p, sizeof(double), n, stdin);
          if (done != n) return 4;
        }
    }
  }
  gkyl_array_release(a);
  gkyl_bc_twistshift_release(op);
  return fgetc(stdin) == EOF && fflush(stdout) == 0 ? 0 : 5;
}
