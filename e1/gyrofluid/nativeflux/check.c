// Host-only synthetic cross-check. Link with the pinned CPU library and generated headers.
#include "observe.c"
extern double dg_gyrokinetic_vol_3x2v_ser_p1(const double *, const double *, const double *,
                                             const double *, double, double, const double *,
                                             const double *, const double *, const double *,
                                             const double *, const double *, double *);

static double value(void) { return (double)rand() / RAND_MAX - .5; }
static void fill(double *v, int n) {
    for (int k = 0; k < n; k++)
        v[k] = value();
}
static double worst;
static void compare(double a, double b) {
    double e = fabs(a - b) / (1. + fabs(b));
    ensure(e < 1.e-11, "host comparison");
    worst = fmax(worst, e);
}
int main(void) {
    struct gkyl_dg_surf_geom g[4] = {0};
    struct gkyl_gk_dg_surf_geom k[4] = {0};
    double dx[] = {.13, .17, .24, .1, .2}, v[] = {.3, .5, .7, .1}, sq[] = {.4, .1, .05};
    for (int i = 0; i < 4; i++) {
        g[i].area_elem = 1. + value();
        k[i].bmag = 1. + value();
        k[i].Jc = 1. + value();
        k[i].B3 = value();
        k[i].normcurlbhat = value();
        fill(k[i].bhat.x, 3);
    }
    for (int test = 0; test < 100; test++) {
        double q = test % 2 ? 1. : -1., m = 1 + value(), b[8], phi[8], l[48], r[48], c[24], h[8],
               p[24];
        fill(b, 8);
        fill(phi, 8);
        fill(l, 48);
        fill(r, 48);
        fill(c, 24);
        fill(h, 8);
        fill(p, 24);
        double total[24], raw[24];
        Sites site;
        observed_x(NULL, dx, v, sq, q, m, g, k, b, NULL, NULL, phi, l, r, total, site.u, site.d,
                   site.central);
        gk_collisionless_flux_surfx_3x2v_ser_p1(NULL, dx, v, sq, q, m, g, k, b, NULL, NULL, phi, l,
                                                r, raw);
        for (int j = 0; j < 24; j++) {
            compare(total[j], raw[j]);
            compare(site.central[j] + site.u[j] * site.d[j], raw[j]);
        }
        double out[48] = {0}, vol[24] = {0}, a[8] = {0}, d[8] = {0};
        observed_volume(NULL, dx, v, sq, q, m, b, phi, c, h, p, l, vol);
        dg_gyrokinetic_vol_3x2v_ser_p1(NULL, dx, v, sq, q, m, b, phi, c, h, p, l, out);
        radial(dx, total, 1, a);
        radial(dx, total, 0, d);
        for (int j = 0; j < 8; j++) {
            compare(vol[j] + vol[8 + j] + vol[16 + j], out[slots[j]]);
            compare(a[j], (masks[j] & 1) ? d[j] : -d[j]);
            if (masks[j] & 1)
                compare(a[j], sqrt(3.) * a[j - 1 - (j >= 4 && j <= 5)]);
        }
    }
    printf("Host check passed %.12g %zu\n", worst, sizeof(Observation));
}
