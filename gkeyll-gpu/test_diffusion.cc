// Synthetic host comparison with the pinned, unmodified generic DG driver.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
extern "C" {
#include <gkyl_dg_lbo_gyrokinetic_diff.h>
#include <gkyl_dg_lbo_gyrokinetic_diff_priv.h>
}
#include "diffusion.cuh"

#ifdef NDEBUG
#error "This test requires assertions"
#endif

static double *row(gkyl_array *a, long i)
{
  return static_cast<double *>(gkyl_array_fetch(a, i));
}

int main()
{
  // Two x planes, full y/z and velocity extents. Different strides for phase
  // arrays, map Jacobian and velocity coordinates. Check ghost canaries too.
  const int lo[] = {2, 1, -3, 1, 1}, hi[] = {3, 24, 12, 12, 8};
  auto padded = [&](int start, int ndim, int pad) {
    gkyl_range parent, sub;
    int a[5], b[5];
    for (int i = 0; i < ndim; ++i) {
      a[i] = lo[start+i]-pad;
      b[i] = hi[start+i]+pad;
    }
    gkyl_range_init(&parent, ndim, a, b);
    gkyl_sub_range_init(&sub, &parent, lo+start, hi+start);
    return sub;
  };
  const gkyl_range r = padded(0, 5, 1);
  std::vector<gkyl_array *> owned;
  auto array = [&](const gkyl_range &range, int nc) {
    const long n = gkyl_range_idx(&range, range.upper) + 2;
    auto *a = gkyl_array_new(GKYL_DOUBLE, nc, n);
    for (long i = 0; i < n*nc; ++i) row(a, 0)[i] = 0.25 + (i*37 % 251)/512.;
    owned.push_back(a);
    return a;
  };
  gkyl_velocity_map map = {};
  map.local = padded(0, 5, 2);
  map.local_vel = padded(3, 2, 3);
  map.vmap = array(map.local_vel, 4);
  map.vmap_prime = array(map.local_vel, 2);
  map.jacobvel = array(map.local, 1);
  gk_geometry geo = {};
  dg_lbo_gyrokinetic_diff op = {};
  op.cdim = 3; op.pdim = 5; op.num_cbasis = 8; op.mass = 1.75;
  op.vparMax = 4.; op.vparMaxSq = 16.; op.skip_cell_thresh = 0.375;
  op.vel_map = &map; op.gk_geom = &geo;
  op.conf_range = padded(0, 3, 1);
  geo.geo_int.bmag_inv = array(op.conf_range, 8);
  auto *nu = array(op.conf_range, 8), *prim = array(op.conf_range, 16);
  auto *m2 = array(op.conf_range, 8);
  op.auxfields = {nu, prim, m2};
  op.eqn.vol_term = kernel_lbo_gyrokinetic_diff_vol_3x2v_ser_p1;
  op.eqn.surf_term = surf;
  op.eqn.boundary_surf_term = boundary_surf;
  op.surf[0] = lbo_gyrokinetic_diff_mapped_surfvpar_3x2v_ser_p1;
  op.surf[1] = lbo_gyrokinetic_diff_mapped_surfmu_3x2v_ser_p1;
  op.boundary_surf[0] = lbo_gyrokinetic_diff_mapped_boundary_surfvpar_3x2v_ser_p1;
  op.boundary_surf[1] = lbo_gyrokinetic_diff_mapped_boundary_surfmu_3x2v_ser_p1;
  for (size_t i = 0; i < nu->size; ++i) {
    if (i%13 == 0) row(prim, i)[0] = -4.*row(nu, i)[0];
    if (i%13 == 1) row(prim, i)[8] = 0.;
    if (i%13 == 2) row(prim, i)[8] = 16.*row(nu, i)[0];
    if (i%13 == 3) row(m2, i)[0] = -1.;
  }
  gkyl_hyper_dg up = {};
  up.ndim = up.grid.ndim = 5; up.num_basis = 48; up.num_up_dirs = 2;
  up.update_vol_term = 1; up.equation = &op.eqn;
  for (int i = 0; i < 5; ++i) up.grid.dx[i] = (i+1)*0.125;
  for (int d : {3, 4}) {
    up.update_dirs[d-3] = d;
    up.zero_flux_flags[d] = up.zero_flux_flags[d+5] = 1;
  }
  auto *f = array(r, 48), *a = array(r, 48), *b = array(r, 48);
  auto *ca = array(r, 1), *cb = array(r, 1);
  for (size_t i = 0; i < f->size; ++i) {
    if (i%41 < 12) row(f, i)[0] = 0.;
    if (i%17 == 0) row(f, i)[0] = -0.375;
  }
  gkyl_hyper_dg_advance(&up, &r, f, ca, a);
  for (int vel = 0; vel < 96; ++vel)
    for (int conf = 0; conf < 2*24*16; ++conf)
      miller::advance(&up, r, f, cb, b, conf, vel);
  auto compare = [](gkyl_array *ref, gkyl_array *test) {
    size_t changed = 0;
    for (size_t i = 0; i < ref->size*ref->ncomp; ++i) {
      const double *x = row(ref, 0)+i;
      assert(std::isfinite(*x) && !memcmp(x, row(test, 0)+i, sizeof(double)));
      changed += *x != 0.25 + (i*37 % 251)/512.;
    }
    assert(changed > 0);
    printf("%zu components: %zu changed values, bitwise host parity\n", ref->ncomp, changed);
  };
  compare(a, b);
  compare(ca, cb);
  for (auto *a : owned) gkyl_array_release(a);
}
