// Experimental 3x2v P1 mapped LBO diffusion ONLY. Include at the end of
// dg_lbo_gyrokinetic_diff_cu.cu. No automatic registration or solver dispatch.
#pragma once
extern "C" {
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_hyper_dg.h>
}

namespace miller {

GKYL_CU_D static inline const double *at(const gkyl_array *a, long i)
{
  return static_cast<const double *>(gkyl_array_cfetch(a, i));
}

// Each range has its own ghost padding: do not use the update stride for maps.
struct Cell {
  const dg_lbo_gyrokinetic_diff *op;
  const double *dx, *nu, *prim, *b, *fc, *vc, *vp, *jc;
  long phase, velocity, jacobian;
};

template<int dir>
GKYL_CU_D static inline double face(const Cell &c, const gkyl_range &r, int pos,
  const gkyl_array *f, double *out)
{
  static_assert(dir == 3 || dir == 4, "velocity directions only");
  const auto *map = c.op->vel_map;
  const long df = r.ac[dir+1], dv = map->local_vel.ac[dir-2], dj = map->local.ac[dir+1];
  const double threshold = c.op->skip_cell_thresh;
  const int edge = pos == r.lower[dir] ? -1 : (pos == r.upper[dir] ? 1 : 0);
  if (edge) {
    const double *fe = at(f, c.phase-edge*df);
    if (fabs(fe[0]) < threshold && fabs(c.fc[0]) < threshold) return 0.;
    const double *ve = at(map->vmap, c.velocity-edge*dv);
    const double *je = at(map->jacobvel, c.jacobian-edge*dj);
    if (dir == 3)
      return lbo_gyrokinetic_diff_mapped_boundary_surfvpar_3x2v_ser_p1(c.dx, ve, c.vc,
        c.vp, je, c.jc, c.op->mass, c.b, c.nu, c.prim, edge, fe, c.fc, out);
    return lbo_gyrokinetic_diff_mapped_boundary_surfmu_3x2v_ser_p1(c.dx, ve, c.vc,
      c.vp, je, c.jc, c.op->mass, c.b, c.nu, c.prim, edge, fe, c.fc, out);
  }
  const double *fl = at(f, c.phase-df), *fr = at(f, c.phase+df);
  if (fabs(fl[0]) < threshold && fabs(c.fc[0]) < threshold && fabs(fr[0]) < threshold) return 0.;
  const double *vl = at(map->vmap, c.velocity-dv), *vr = at(map->vmap, c.velocity+dv);
  const double *jl = at(map->jacobvel, c.jacobian-dj), *jr = at(map->jacobvel, c.jacobian+dj);
  if (dir == 3)
    return lbo_gyrokinetic_diff_mapped_surfvpar_3x2v_ser_p1(c.dx, vl, c.vc, vr,
      c.vp, jl, c.jc, jr, c.op->mass, c.b, c.nu, c.prim, fl, c.fc, fr, out);
  return lbo_gyrokinetic_diff_mapped_surfmu_3x2v_ser_p1(c.dx, vl, c.vc, vr,
    c.vp, jl, c.jc, jr, c.op->mass, c.b, c.nu, c.prim, fl, c.fc, fr, out);
}

// One velocity pair per block, one configuration cell per thread. All lanes
// take the same two boundary/interior branches except for stock skip tests.
GKYL_CU_D static inline void advance(const gkyl_hyper_dg *up, const gkyl_range &r,
  const gkyl_array *f, gkyl_array *cfl, gkyl_array *rhs, int conf, int velocity)
{
  const auto *op = container_of(up->equation, dg_lbo_gyrokinetic_diff, eqn);
  const auto *map = op->vel_map;
  const int x = r.lower[0] + conf / (24*16), y = r.lower[1] + conf / 16 % 24;
  const int z = r.lower[2] + conf % 16;
  const int v = r.lower[3] + velocity / 8, mu = r.lower[4] + velocity % 8;
  const long i = gkyl_ridx3(op->conf_range, x, y, z);
  const long p = gkyl_ridx5(r, x, y, z, v, mu);
  const double *nu = at(op->auxfields.nuSum, i), *prim = at(op->auxfields.nuPrimMomsSum, i);
  double *rate = static_cast<double *>(gkyl_array_fetch(cfl, p));
  // The same moment gate guards volume and both faces in the pinned operator.
  if (!(fabs(prim[0]/nu[0]) < op->vparMax && prim[8] > 0. &&
        prim[8]/nu[0] < op->vparMaxSq && at(op->auxfields.m2self, i)[0] > 0.)) {
    *rate += 0.;
    return;
  }
  const long a = gkyl_ridx2(map->local_vel, v, mu), j = gkyl_ridx5(map->local, x, y, z, v, mu);
  const Cell c = {op, up->grid.dx, nu, prim, at(op->gk_geom->geo_int.bmag_inv, i),
    at(f, p), at(map->vmap, a), at(map->vmap_prime, a), at(map->jacobvel, j), p, a, j};
  double *out = static_cast<double *>(gkyl_array_fetch(rhs, p));
  // Preserve additive CFL and RHS order. A skipped volume need not skip a face.
  *rate += fabs(c.fc[0]) < op->skip_cell_thresh ? 0. :
    lbo_gyrokinetic_diff_vol_3x2v_ser_p1(c.dx, c.vc, c.vp, op->mass, c.b, nu, prim, c.fc, out);
  *rate += face<3>(c, r, v, f, out);
  *rate += face<4>(c, r, mu, f, out);
}

#ifdef __CUDACC__
__global__ static void mapped_diffusion(const gkyl_hyper_dg *up, gkyl_range r,
  const gkyl_array *f, gkyl_array *cfl, gkyl_array *rhs)
{
  const int conf = blockIdx.x * blockDim.x + threadIdx.x;
  if (conf < 36*24*16) advance(up, r, f, cfl, rhs, conf, blockIdx.y);
}
#endif
} // namespace miller

#ifdef __CUDACC__
// Replay entry point. Pass only lbo->diff from the pinned LBO updater, never
// a drag/transport operator. Launch into independent copies of RHS and CFL.
extern "C" int miller_diffusion_replay(const gkyl_hyper_dg *up, const gkyl_range *r,
  const gkyl_array *f, gkyl_array *cfl, gkyl_array *rhs, int threads)
{
  const int shape[] = {36, 24, 16, 12, 8};
  if (!up->use_gpu || up->ndim != 5 || up->num_basis != 48 || !up->update_vol_term ||
      up->num_up_dirs != 2 || up->update_dirs[0] != 3 || up->update_dirs[1] != 4 ||
      r->ndim != 5 || f->ncomp != 48 || rhs->ncomp != 48 || cfl->ncomp != 1 ||
      (threads != 64 && threads != 128 && threads != 256)) return 0;
  const long last = gkyl_range_idx(r, r->upper);
  if (f->data == rhs->data || f->data == cfl->data || rhs->data == cfl->data ||
      gkyl_range_idx(r, r->lower) < 0 || last < 0) return 0;
  const gkyl_array *arrays[] = {f, rhs, cfl};
  for (const auto *a : arrays)
    if (a->type != GKYL_DOUBLE || !gkyl_array_is_cu_dev(a) || (size_t)last >= a->size) return 0;
  for (int d = 0; d < 5; ++d)
    if (gkyl_range_shape(r, d) != shape[d] ||
        (d >= 3 && !(up->zero_flux_flags[d] && up->zero_flux_flags[d+5]))) return 0;
  const auto *op = container_of(up->equation, dg_lbo_gyrokinetic_diff, eqn);
  if (op->cdim != 3 || op->pdim != 5 || op->num_cbasis != 8 || op->vel_map->is_identity) return 0;
  for (int d = 0; d < 5; ++d)
    if (r->lower[d] != op->vel_map->local.lower[d] || r->upper[d] != op->vel_map->local.upper[d])
      return 0;
  dim3 grid((36*24*16 + threads - 1)/threads, 12*8);
  miller::mapped_diffusion<<<grid, threads>>>(up->on_dev, *r, f->on_dev, cfl->on_dev, rhs->on_dev);
  return cudaGetLastError() == cudaSuccess;
}
#endif
