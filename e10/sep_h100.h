/* H100-02 mode 11, stock flux grids. This header goes in the observation
 * driver only. No edits to the archived SM90 library or its kernels. */
#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_dg_updater_collisions_priv.h>

extern long bench_launch_mode(int mode);
extern void miller_begin(int, const struct gkyl_dg_updater_collisions *,
  const struct gkyl_dg_updater_collisions *);
extern void miller_report(void);
extern int miller_diffusion_replay(const struct gkyl_hyper_dg *, const struct gkyl_range *,
  const struct gkyl_array *, struct gkyl_array *, struct gkyl_array *, int);
extern int miller_audit(const struct gkyl_array *, const struct gkyl_array *, const struct gkyl_array *);

/* Sample the distribution at each observation with the currently resident
 * collision coefficients. Neither additive scratch buffer is fed back. */
static int sep_compare(const struct gk_species *s)
{
  const struct gkyl_dg_updater_collisions *op = s->lbo.coll_slvr;
  if (!op || !op->use_gpu || s->local.volume != 1327104 ||
      s->f->ncomp != 48 || s->cflrate->ncomp != 1) return 0;
  struct gkyl_array *zero[2], *stock[2], *direct[2];
  const struct gkyl_array *shape[] = {s->f, s->cflrate};
  for (int j=0; j<2; ++j) {
    zero[j] = gkyl_array_cu_dev_new(GKYL_DOUBLE, shape[j]->ncomp, shape[j]->size);
    stock[j] = gkyl_array_cu_dev_new(GKYL_DOUBLE, shape[j]->ncomp, shape[j]->size);
    direct[j] = gkyl_array_cu_dev_new(GKYL_DOUBLE, shape[j]->ncomp, shape[j]->size);
    gkyl_array_clear(zero[j], 0.0);
    gkyl_array_copy(stock[j], zero[j]);
    gkyl_array_copy(direct[j], zero[j]);
  }
  gkyl_hyper_dg_advance(op->diff, &s->local, s->f, stock[1], stock[0]);
  int ok = miller_diffusion_replay(op->diff, &s->local, s->f, direct[1], direct[0], 128);
  for (int j=0; j<2; ++j) {
    ok = ok && miller_audit(zero[j], stock[j], direct[j]);
    gkyl_array_release(zero[j]);
    gkyl_array_release(stock[j]);
    gkyl_array_release(direct[j]);
  }
  return ok;
}
