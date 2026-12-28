/* No app initialization, field advance or time integration. Use the original
 * solver's compiled hybrid basis and moment kernels on decoded MPI data. */
#include <math.h>
#include <stddef.h>
#include <gkyl_basis_gkhyb_kernels.h>
#include <gkyl_mom_gyrokinetic_kernels.h>

void x0_moments(size_t cells, const double *f, const double *vmap,
  const double *bmag, double mass, double dv, double dmu, double *out)
{
  const double dxv[5] = {0, 0, 0, dv, dmu};
  for (size_t c = 0; c < cells; ++c) {
    double *v = out + 48*c;
    for (int k = 0; k < 48; ++k) v[k] = 0.;
    const double *b = bmag + 8*c;
    for (int j = 0; j < 96; ++j) {
      const double *p = f + 48*(96*c+j), *u = vmap + 4*j;
      gyrokinetic_M0_3x2v_ser_p1(dxv, u, mass, b, p, v);
      gyrokinetic_M1_3x2v_ser_p1(dxv, u, mass, b, p, v+8);
      gyrokinetic_M2_par_3x2v_ser_p1(dxv, u, mass, b, p, v+16);
      gyrokinetic_M2_perp_3x2v_ser_p1(dxv, u, mass, b, p, v+24);
      gyrokinetic_M3_par_3x2v_ser_p1(dxv, u, mass, b, p, v+32);
      gyrokinetic_M3_perp_3x2v_ser_p1(dxv, u, mass, b, p, v+40);
    }
  }
}

void x0_minimum(size_t cells, const double *f, double *out)
{
  double table[16][3][48];
  for (int j = 0; j < 16; ++j) {
    double z[5] = {j&1 ? 1. : -1., j&2 ? 1. : -1., j&4 ? 1. : -1., 0., j&8 ? 1. : -1.};
    for (int k = 0; k < 3; ++k) {
      z[3] = k - 1.;
      eval_3x2v_gkhyb_p1(z, table[j][k]);
    }
  }
  for (size_t i = 0; i < cells; ++i) {
    double best = INFINITY;
    for (int j = 0; j < 16; ++j) {
      double y[3] = {0., 0., 0.};
      for (int k = 0; k < 3; ++k)
        for (int m = 0; m < 48; ++m)
          y[k] += table[j][k][m]*f[48*i+m];
      const double a = .5*(y[0]+y[2])-y[1], b = .5*(y[2]-y[0]);
      best = fmin(best, fmin(y[0], y[2]));
      if (a > 0. && fabs(b) < 2.*a)
        best = fmin(best, y[1]-.25*b*b/a);
    }
    out[i] = best;
  }
}
