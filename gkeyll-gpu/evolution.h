// Single-host-thread Miller benchmark. Modes 10/11: stock/direct, 12: shadow audit.
#include <stdio.h>
#include <stdlib.h>
#include <gkyl_array.h>

extern int miller_diffusion_replay(const struct gkyl_hyper_dg *, const struct gkyl_range *,
  const struct gkyl_array *, struct gkyl_array *, struct gkyl_array *, int);
extern int miller_audit(const struct gkyl_array *, const struct gkyl_array *, const struct gkyl_array *);

static struct {
  int mode;
  const struct gkyl_dg_updater_collisions *op[2];
  long total[2], direct[2], checked[2];
} evolution;

void miller_begin(int mode, const struct gkyl_dg_updater_collisions *e,
  const struct gkyl_dg_updater_collisions *i)
{
  if (evolution.mode || mode < 10 || mode > 12 || !e || !i || e == i) abort();
  evolution.mode = mode;
  evolution.op[0] = e;
  evolution.op[1] = i;
}

static void miller_advance(struct gkyl_dg_updater_collisions *lbo,
  const struct gkyl_range *r, const struct gkyl_array *f,
  struct gkyl_array *rate, struct gkyl_array *rhs)
{
  if (!evolution.mode) {
    gkyl_hyper_dg_advance(lbo->diff, r, f, rate, rhs);
    return;
  }
  const int s = lbo == evolution.op[0] ? 0 : 1;
  if (lbo != evolution.op[s] || !lbo->use_gpu) abort();
  ++evolution.total[s];
  if (evolution.mode == 10) {
    gkyl_hyper_dg_advance(lbo->diff, r, f, rate, rhs);
    return;
  }
  // In audit mode only, save the inputs and compute a generic reference.
  // In both direct modes the candidate writes the actual solver arrays.
  struct gkyl_array *in[2], *ref[2], *out[] = {rhs, rate};
  if (evolution.mode == 12) {
    for (int k = 0; k < 2; ++k) {
      in[k] = gkyl_array_cu_dev_new(GKYL_DOUBLE, out[k]->ncomp, out[k]->size);
      ref[k] = gkyl_array_cu_dev_new(GKYL_DOUBLE, out[k]->ncomp, out[k]->size);
      gkyl_array_copy(in[k], out[k]);
      gkyl_array_copy(ref[k], out[k]);
    }
    gkyl_hyper_dg_advance(lbo->diff, r, f, ref[1], ref[0]);
  }
  if (!miller_diffusion_replay(lbo->diff, r, f, rate, rhs, 128)) abort();
  ++evolution.direct[s];
  if (evolution.mode == 12) {
    for (int k = 0; k < 2; ++k) {
      if (!miller_audit(in[k], ref[k], out[k])) {
        fprintf(stderr, "Diffusion parity failure: species=%d call=%ld array=%d\n",
          s, evolution.total[s], k);
        abort();
      }
      gkyl_array_release(in[k]);
      gkyl_array_release(ref[k]);
    }
    ++evolution.checked[s];
  }
}

void miller_report(void)
{
  printf("PILOT diffusion %d %ld %ld %ld %ld %ld %ld\n", evolution.mode,
    evolution.total[0], evolution.total[1], evolution.direct[0], evolution.direct[1],
    evolution.checked[0], evolution.checked[1]);
}
