// Diagnostic only. No replacement of GPU kernels or writes to solver arrays.
#include "observe.h"
#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_alloc.h>
// The upstream geometry struct header has no include guard. The private
// app header already included it through the collisionless flux declarations.
typedef double Surface(const double *, const double *, const double *, const double *,
                       const double *, const double *, const double *, double *);
extern Surface dg_gyrokinetic_surfx_3x2v_ser_p1, dg_gyrokinetic_surfy_3x2v_ser_p1,
    dg_gyrokinetic_surfz_3x2v_ser_p1;
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "face.inc"
#include "volume.inc"

enum { NY = 24, NZ = 16, NV = 96, NQ = 24, NMOD = 8, BATCH = 32, LIMIT = 1536 };
enum {
    STATE,
    TOTAL,
    COLLISIONLESS,
    WALL,
    FIRST,
    SECOND,
    YFACE,
    ZFACE,
    XVOL,
    YVOL,
    ZVOL,
    CENTRAL,
    JUMP,
    UNIFORM,
    BACKGROUND,
    PRODUCT,
    PHYSICAL,
    JSTATE = PHYSICAL,
    JTOTAL,
    JFIRST,
    JJUMP,
    JUNIFORM,
    JBACKGROUND,
    TERMS
};
static const int slots[] = {0, 1, 2, 3, 6, 7, 8, 16}, masks[] = {0, 1, 2, 4, 3, 5, 6, 7};
static const int raw_terms[] = {STATE, TOTAL, FIRST, JUMP, UNIFORM, BACKGROUND};
static const double norm = 2.e19, root8 = 2.8284271247461900976;
static int enabled, armed, pending, accepted, calls, rejected[4];
static long first_step, before_calls;
static double harmonic[NY][2], jac[2][NZ][NY][8];
static FILE *record, *times;

typedef struct {
    size_t width;
    long first, count;
    void *host;
} Span;

typedef struct {
    Span f, rhs, transport, flux, phi, vmap, sq;
    void (*original)(gkyl_gyrokinetic_app *, struct gk_species *, struct gk_collisionless *,
                     const struct gkyl_array *, struct gkyl_array *);
    int seen;
} Packet;
static Packet packets[2];
static Span bmag, inv, curl, field, geom, gkgeom, jacobian;

typedef struct {
    double q[TERMS][8];
} Cell;
typedef struct {
    double u[NQ], d[NQ], central[NQ], gpu[NQ];
} Sites;
typedef struct {
    double data[2][2][NZ][TERMS][8][2];
    // Squared error and reference norms for the radial nodal flux, followed
    // by the independent sum of velocity-integrated spatial terms vs native.
    double checks[2][4];
} Observation;
static Observation stage[3];
static Sites face_data[NZ][NV][NY];
static Cell cells[2][NZ][NY];
static double local_error[NZ][4];
static double clock_data[3][3];
_Static_assert(sizeof(Observation) == (2 * 2 * NZ * TERMS * 8 * 2 + 8) * sizeof(double),
               "unexpected padding");

static void ensure(int ok, const char *label) {
    if (!ok) {
        fprintf(stderr, "OBS_FAIL %s step=%d call=%d\n", label, accepted, calls);
        exit(75);
    }
}
static void save(FILE *f, const void *ptr, size_t bytes) {
    ensure(f && fwrite(ptr, 1, bytes, f) == bytes, "ledger write");
}
static void once(const char *file, const void *p, size_t bytes) {
    FILE *f = fopen(file, "wbx");
    save(f, p, bytes);
    ensure(!fclose(f), "close file");
}
static long loc(const struct gkyl_range *r, int x, int y, int z, int v) {
    int idx[] = {x + 1, y + 1, z + 1, v / 8 + 1, v % 8 + 1};
    return gkyl_range_idx(r, idx);
}
static void copy(Span *s, const struct gkyl_array *a) {
    ensure(a && a->esznc == s->width && s->first >= 0 && s->first + s->count <= (long)a->size,
           "copy range");
    const void *p = gkyl_array_cfetch(a, s->first);
    if (gkyl_array_is_cu_dev(a))
        gkyl_cu_memcpy(s->host, p, s->count * s->width, GKYL_CU_MEMCPY_D2H);
    else
        memcpy(s->host, p, s->count * s->width);
}
static void span(Span *s, const struct gkyl_array *a, long lo, long hi, size_t minimum, int read) {
    ensure(a && a->esznc >= minimum && lo >= 0 && lo <= hi && hi < (long)a->size &&
               hi - lo < 400000 && a->esznc < 4096,
           "array layout");
    s->first = lo;
    s->count = hi - lo + 1;
    s->width = a->esznc;
    s->host = malloc(s->count * s->width);
    ensure(s->host != NULL, "observer buffer");
    if (read)
        copy(s, a);
}
static const void *get(const Span *s, long at) {
    ensure(at >= s->first && at < s->first + s->count, "index");
    return (const char *)s->host + (at - s->first) * s->width;
}
static int parity(int i, int k) { return __builtin_parity((~i) & masks[k]) ? -1 : 1; }
static void geometry(gkyl_gyrokinetic_app *app) {
    const struct gk_geometry *g = app->gk_geom;
    const struct gkyl_range *r = &app->local;
    long lo = loc(r, 0, 0, 0, 0), hi = loc(r, 1, NY - 1, NZ - 1, 0);
    span(&bmag, g->geo_corn.bmag, lo, hi, 8 * sizeof(double), 1);
    span(&inv, g->geo_int.rtg33inv, lo, hi, 8 * sizeof(double), 1);
    span(&curl, g->geo_int.dualcurlbhatoverB, lo, hi, 24 * sizeof(double), 1);
    span(&field, g->geo_int.bioverJB, lo, hi, 24 * sizeof(double), 1);
    span(&jacobian, g->geo_int.jacobgeo, lo, hi, 8 * sizeof(double), 1);
    r = &app->dg_geom->range;
    span(&geom, app->dg_geom->surf_geom[0], loc(r, 1, 0, 0, 0), loc(r, 1, NY - 1, NZ - 1, 0),
         4 * sizeof(struct gkyl_dg_surf_geom), 1);
    r = &app->gk_dg_geom->range;
    span(&gkgeom, app->gk_dg_geom->surf_geom[0], loc(r, 1, 0, 0, 0), loc(r, 1, NY - 1, NZ - 1, 0),
         4 * sizeof(struct gkyl_gk_dg_surf_geom), 1);
    for (int y = 0; y < NY; y++) {
        double phase = -2 * acos(-1.) * 11 * y / NY;
        harmonic[y][0] = sqrt(2.) / NY * cos(phase);
        harmonic[y][1] = sqrt(2.) / NY * sin(phase);
        for (int x = 0; x < 2; x++)
            for (int z = 0; z < NZ; z++) {
                const double *j = get(&jacobian, loc(&app->local, x, y, z, 0));
                for (int i = 0; i < 8; i++) {
                    double gauss = 0, corner = 0;
                    for (int k = 0; k < 8; k++) {
                        double v = parity(i, k) * j[k] / root8;
                        gauss += v;
                        corner += v * pow(sqrt(3.), __builtin_popcount(masks[k]));
                    }
                    ensure(gauss > 0 && corner > 0, "configuration Jacobian");
                    jac[x][z][y][i] = gauss;
                }
            }
    }
}
static void collisionless(gkyl_gyrokinetic_app *app, struct gk_species *s,
                          struct gk_collisionless *c, const struct gkyl_array *f,
                          struct gkyl_array *rhs) {
    long index = s - app->species;
    ensure(index >= 0 && index < 2, "species index");
    Packet *p = &packets[index];
    p->original(app, s, c, f, rhs);
    copy(&p->transport, rhs);
    p->seen++;
}
void check_layout(gkyl_gyrokinetic_app *app) {
    const char *role = getenv("TCV_TRACE");
    ensure(role && (!strcmp(role, "0") || !strcmp(role, "1")), "role");
    enabled = role[0] == '1';
    ensure(app->use_gpu && app->num_species == 2 && !app->num_neut_species &&
               app->basis.num_basis == 8 && app->update_func == gyrokinetic_update_ssp_rk3,
           "native update");
    for (int i = 0; i < 2; i++) {
        struct gk_species *s = &app->species[i];
        Packet *p = &packets[i];
        ensure(!strcmp(s->info.name, i ? "ion" : "elc") && s->info.mass > 0 &&
                   (i ? s->info.charge > 0 : s->info.charge < 0),
               "species order");
        ensure(s->basis.num_basis == 48 &&
                   s->collisionless.collisionless_id == GKYL_GK_COLLISIONLESS_ES &&
                   s->collisionless.scale_fac < 0 && s->info.skip_cell_threshold <= 0,
               "collisionless setup");
        const struct gkyl_range *r = &s->local;
        int shape[] = {36, NY, NZ, 12, 8};
        for (int j = 0; j < 5; j++)
            ensure(r->lower[j] == 1 && r->upper[j] == shape[j], "local domain");
        ensure(s->f->ncomp == 48 && s->collisionless.flux_surf->ncomp == 88 &&
                   gkyl_array_is_cu_dev(s->f),
               "phase space layout");
        if (!enabled)
            continue;
        long lo = loc(r, 0, 0, 0, 0), hi = loc(r, 1, NY - 1, NZ - 1, NV - 1);
        span(&p->f, s->f, lo, hi, 48 * sizeof(double), 0);
        span(&p->rhs, s->f, lo, hi, 48 * sizeof(double), 0);
        span(&p->transport, s->f, lo, hi, 48 * sizeof(double), 0);
        span(&p->flux, s->collisionless.flux_surf, lo, loc(r, 2, NY, NZ, NV - 1),
             88 * sizeof(double), 0);
        span(&p->phi, s->gyro_phi, loc(&app->local, 0, 0, 0, 0),
             loc(&app->local, 1, NY - 1, NZ - 1, 0), 8 * sizeof(double), 0);
        span(&p->vmap, s->vel_map->vmap, 0, s->vel_map->vmap->size - 1, 4 * sizeof(double), 1);
        span(&p->sq, s->vel_map->vmap_sq, 0, s->vel_map->vmap_sq->size - 1, 3 * sizeof(double), 1);
    }
    if (enabled)
        geometry(app);
    printf("OBS_LAYOUT %d %zu\n", enabled, sizeof(Observation));
    fflush(stdout);
}

static const double *flux(const Packet *p, const struct gkyl_range *r, int x, int y, int z, int v) {
    return get(&p->flux, loc(r, x, y, z, v));
}
static void radial(const double *dx, const double *q, int right, double *out) {
    double h[48] = {0}, zero[24] = {0};
    dg_gyrokinetic_surfx_3x2v_ser_p1(NULL, dx, NULL, NULL, NULL, right ? zero : q, right ? q : zero,
                                     h);
    for (int k = 0; k < 8; k++)
        out[k] += h[slots[k]];
}
static void ring(gkyl_gyrokinetic_app *app, int species, int z) {
    struct gk_species *s = &app->species[species];
    Packet *p = &packets[species];
    const struct gkyl_range *r = &s->local;
    const double *dx = s->grid.dx;
    const double mass = s->info.mass, charge = s->info.charge;
    const double weight = acos(-1.) * dx[3] * dx[4] / (mass * norm * root8);
    double *err = local_error[z];
    for (int y = 0; y < NY; y++) {
        for (int x = 0; x < 2; x++) {
            Cell *c = &cells[x][z][y];
            long pos = loc(&app->local, x, y, z, 0);
            const double *phi = get(&p->phi, pos), *b = get(&bmag, pos);
            double lower[3][88] = {{0}}, upper[3][88] = {{0}};
            for (int v = 0; v < NV; v++) {
                long id = loc(r, x, y, z, v);
                int vi[] = {v / 8 + 1, v % 8 + 1};
                long vel = gkyl_range_idx(&s->vel_map->local_vel, vi);
                const double *a = get(&p->f, id), *rhs = get(&p->rhs, id),
                             *tr = get(&p->transport, id);
                const double *vm = get(&p->vmap, vel), *sq = get(&p->sq, vel);
                const double *low = get(&p->flux, id);
                const double *high[] = {flux(p, r, x + 1, y, z, v), flux(p, r, x, y + 1, z, v),
                                        flux(p, r, x, y, z + 1, v)};
                for (int d = 0; d < 3; d++)
                    for (int i = 24 * d; i < 24 * (d + 1); i++) {
                        lower[d][i] += low[i];
                        upper[d][i] += high[d][i];
                    }
                double vol[24] = {0};
                observed_volume(NULL, dx, vm, sq, charge, mass, b, phi, get(&curl, pos),
                                get(&inv, pos), get(&field, pos), a, vol);
                for (int k = 0; k < 8; k++) {
                    c->q[STATE][k] += a[slots[k]];
                    c->q[TOTAL][k] += rhs[slots[k]];
                    c->q[COLLISIONLESS][k] += tr[slots[k]];
                    for (int d = 0; d < 3; d++)
                        c->q[XVOL + d][k] += vol[d * 8 + k];
                }
                if (x == 1) {
                    Sites *node = &face_data[z][v][y];
                    double actual[24];
                    observed_x(NULL, dx, vm, sq, charge, mass,
                               get(&geom, loc(&app->dg_geom->range, 1, y, z, 0)),
                               get(&gkgeom, loc(&app->gk_dg_geom->range, 1, y, z, 0)), b, NULL,
                               NULL, phi, get(&p->f, loc(r, 0, y, z, v)), a, actual, node->u,
                               node->d, node->central);
                    for (int i = 0; i < NQ; i++) {
                        node->gpu[i] = low[i];
                        double e = actual[i] - low[i];
                        err[0] += e * e;
                        err[1] += low[i] * low[i];
                    }
                }
            }
            radial(dx, lower[0], 0, c->q[x ? FIRST : WALL]);
            radial(dx, upper[0], 1, c->q[x ? SECOND : FIRST]);
            double yy[48] = {0}, zz[48] = {0};
            dg_gyrokinetic_surfy_3x2v_ser_p1(NULL, dx, NULL, NULL, NULL, lower[1], upper[1], yy);
            dg_gyrokinetic_surfz_3x2v_ser_p1(NULL, dx, NULL, NULL, NULL, lower[2], upper[2], zz);
            for (int k = 0; k < 8; k++) {
                c->q[YFACE][k] = yy[slots[k]];
                c->q[ZFACE][k] = zz[slots[k]];
                double rest = c->q[COLLISIONLESS][k];
                for (int i = WALL; i <= ZVOL; i++)
                    rest -= c->q[i][k];
                err[2] += rest * rest;
                err[3] += c->q[COLLISIONLESS][k] * c->q[COLLISIONLESS][k];
            }
        }
    }
    // Average only over y, before summing velocity cells or quadrature sites.
    double parts[NY][5][NQ] = {0};
    for (int v = 0; v < NV; v++)
        for (int i = 0; i < NQ; i++) {
            Sites *a = face_data[z][v];
            double u = 0, d = 0;
            for (int y = 0; y < NY; y++) {
                u += a[y].u[i] - a[0].u[i];
                d += a[y].d[i] - a[0].d[i];
            }
            u = a[0].u[i] + u / NY;
            d = a[0].d[i] + d / NY;
            for (int y = 0; y < NY; y++) {
                double speed = a[y].u[i], jump = a[y].d[i];
                parts[y][0][i] += a[y].central[i];
                parts[y][1][i] += speed * jump;
                parts[y][2][i] += u * jump;
                parts[y][3][i] += (speed - u) * d;
                parts[y][4][i] += (speed - u) * (jump - d);
            }
        }
    for (int x = 0; x < 2; x++)
        for (int y = 0; y < NY; y++) {
            Cell *a = &cells[x][z][y];
            for (int k = 0; k < 5; k++)
                radial(dx, parts[y][k], !x, a->q[CENTRAL + k]);
            for (int k = 0; k < PHYSICAL; k++)
                for (int m = 0; m < 8; m++)
                    a->q[k][m] *= weight;
            for (int k = JSTATE; k < TERMS; k++)
                memcpy(a->q[k], a->q[raw_terms[k - JSTATE]], 8 * sizeof(double));
            // Tensor p1 weak Jacobian division is diagonal at Gauss sites when
            // all Jacobian corners are positive (checked before starting).
            for (int k = 0; k < PHYSICAL; k++) {
                double values[8] = {0};
                for (int l = 0; l < 8; l++)
                    for (int m = 0; m < 8; m++)
                        values[l] += parity(l, m) * a->q[k][m];
                for (int m = 0; m < 8; m++) {
                    double sum = 0;
                    for (int l = 0; l < 8; l++)
                        sum += parity(l, m) * values[l] / jac[x][z][y][l];
                    a->q[k][m] = sum / 8;
                }
            }
        }
}

static void capture(gkyl_gyrokinetic_app *app, int index, const struct gkyl_array *f,
                    const struct gkyl_array *rhs, Observation *obs) {
    Packet *p = &packets[index];
    ensure(p->seen == 1, "collisionless callback");
    p->seen = 0;
    copy(&p->f, f);
    copy(&p->rhs, rhs);
    copy(&p->flux, app->species[index].collisionless.flux_surf);
    copy(&p->phi, app->species[index].gyro_phi);
    memset(cells, 0, sizeof(cells));
    memset(local_error, 0, sizeof(local_error));
#pragma omp parallel for schedule(static)
    for (int z = 0; z < NZ; z++)
        ring(app, index, z);
    for (int z = 0; z < NZ; z++) {
        for (int k = 0; k < 4; k++)
            obs->checks[index][k] += local_error[z][k];
        for (int x = 0; x < 2; x++)
            for (int j = 0; j < TERMS; j++)
                for (int k = 0; k < 8; k++) {
                    double *v = obs->data[index][x][z][j][k];
                    for (int y = 1; y < NY; y++) {
                        double delta = cells[x][z][y].q[j][k] - cells[x][z][0].q[j][k];
                        for (int bit = 0; bit < 2; bit++)
                            v[bit] += harmonic[y][bit] * delta;
                    }
                }
    }
    if (!accepted && !pending) {
        char file[64];
        snprintf(file, sizeof(file), "sites%d.f64", index);
        // Replace the diagnostic of a declined first trial before it is committed.
        FILE *fout = fopen(file, "wb");
        save(fout, face_data[8], sizeof(face_data[8]));
        ensure(!fclose(fout), "face snapshot");
        snprintf(file, sizeof(file), "origin%d.f64", index);
        fout = fopen(file, "wb");
        save(fout, cells, sizeof(cells));
        ensure(!fclose(fout), "origin");
    }
}

static void sample_stage(gkyl_gyrokinetic_app *app, double t, double dt,
                         const struct gkyl_array *fin[], struct gkyl_array *fout[],
                         const struct gkyl_update_status *status) {
    ensure(armed && enabled && status->success && status->dt_actual > 0, "unexpected stage");
    if (fin[0] == app->species[0].f && pending) {
        ensure(pending == 2 || pending == 3, "discard order");
        rejected[pending]++;
        pending = 0;
    }
    ensure(pending < 3 && ((pending == 0) == (fin[0] == app->species[0].f)), "SSPRK order");
    memset(&stage[pending], 0, sizeof(Observation));
    for (int i = 0; i < 2; i++)
        capture(app, i, fin[i], fout[i], &stage[pending]);
    clock_data[pending][0] = t;
    clock_data[pending][1] = dt;
    clock_data[pending][2] = status->dt_actual;
    pending++;
    calls++;
}
#include "stages.inc"

void arm_trace(gkyl_gyrokinetic_app *app, long step) {
    if (!enabled || armed)
        return;
    ensure(app->tcurr >= 8.e-6 && app->tcurr < 8.1e-6, "clock");
    first_step = step;
    before_calls = app->stat.nfeuler;
    armed = 1;
    once("jac.f64", jac, sizeof(jac));
    for (int i = 0; i < 2; i++) {
        struct gk_species *s = &app->species[i];
        packets[i].original = s->collisionless.rhs_func;
        s->collisionless.rhs_func = collisionless;
        printf("OBS_SCALE %d %.17g %.17g %.17g\n", i, s->info.mass, s->grid.dx[3], s->grid.dx[4]);
    }
    app->update_func = observed_rk3;
    times = fopen("accepted.txt", "wx");
    ensure(times != NULL, "clocks");
    printf("OBS_ARM %ld %.17g %ld\n", step, app->tcurr, before_calls);
    fflush(stdout);
}
void commit_trace(gkyl_gyrokinetic_app *app, long step, struct gkyl_update_status status) {
    if (!enabled)
        return;
    ensure(armed && step == first_step + accepted && accepted < LIMIT && pending == 3 &&
               status.success && app->stat.nfeuler == before_calls + calls,
           "accepted order");
    if (accepted % BATCH == 0) {
        char name[64];
        snprintf(name, sizeof(name), "block%02d.f64", accepted / BATCH);
        record = fopen(name, "wbx");
        ensure(record != NULL, "open ledger");
    }
    save(record, stage, sizeof(stage));
    fprintf(times, "%ld %d %d %d %.17g %.17g", step, calls, rejected[2], rejected[3], app->tcurr,
            status.dt_actual);
    for (int j = 0; j < 3; j++)
        for (int k = 0; k < 3; k++)
            fprintf(times, " %.17g", clock_data[j][k]);
    fprintf(times, "\n");
    pending = 0;
    accepted++;
    if (accepted % BATCH == 0) {
        ensure(!fclose(record) && !fflush(times), "batch close");
        record = NULL;
        printf("OBS_BLOCK %d %d\n", accepted, calls);
        fflush(stdout);
    }
}
void finish_trace(gkyl_gyrokinetic_app *app) {
    if (!enabled)
        return;
    ensure(armed && !pending && accepted &&
               calls == 3 * accepted + 2 * rejected[2] + 3 * rejected[3] &&
               app->stat.nfeuler == before_calls + calls,
           "end counters");
    if (record)
        ensure(!fclose(record), "last block");
    ensure(!fclose(times), "close clocks");
    for (int i = 0; i < 2; i++)
        app->species[i].collisionless.rhs_func = packets[i].original;
    app->update_func = gyrokinetic_update_ssp_rk3;
    printf("OBS_END %d %d %d %d\n", accepted, calls, rejected[2], rejected[3]);
    fflush(stdout);
}
