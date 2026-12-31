// Spatial and temporal discretization of the D=3,4,5 reductions. The D=2
// control calls the original solver. Do not fork the twist or the field solve.
#pragma once
#define GF_TEST
#include "../four.cpp"
#include "basis.hpp"

namespace ladder {
// Return the conservative variables, not raw R20 in slot 2.
template <int D> Row<D> transported(const Row<D + 2> &f, double a, double l, double c, double b) {
    Row<D> flux;
    each<0, count(D)>([&](auto i) {
        constexpr int p = par(i), j = per(i);
        flux[i] = a * f[i] + l * f[id(p + 1, j)] + c * f[id(p + 2, j)] + b * f[id(p, j + 1)];
    });
    flux[2] = .5 * flux[2] + flux[3];
    return flux;
}

template <int D> Row<D> conserved_face(const Row<D + 2> &r) {
    Row<D> f;
    std::copy_n(r.begin(), f.size(), f.begin());
    f[2] = .5 * f[2] + f[3];
    return f;
}

// Same numerical viscosity as the four-moment control; an experimental penalty,
// not an upper bound on characteristic speeds of the higher-order equations.
inline double speed(V v, double a, double l, double c, double b) {
    return physical(v, a, l, c, b, 0, 0).max_speed;
}

// Continuum magnetic multiplier in the work of parallel *internal* energy.
// The mixed fourth moment R21 is an independent field starting at degree four.
template <int D> double magnetic_work(const Row<D + 2> &f, const Row<D> &z) {
    if constexpr (D >= 4)
        return f[id(2, 1)] - z[1] * f[id(1, 1)];
    return f[3] * z[2] + z[1] * (z[5] * z[0]);
}

struct Ledger {
    double injection = 0, losses = 0, charge_work = 0;
    void add(const Ledger &x, double w) {
        injection += w * x.injection;
        losses += w * x.losses;
        charge_work += w * x.charge_work;
    }
};

template <int D> struct System {
    Ledger current, cumulative;
    static_assert(D >= 2 && D <= 5);
    using R = Row<D>;
    using All = Grid<D>;
    static constexpr int width = count(D);
    Model field;
    Field common, control;
    All primitive_rows, slope_left, stage, rate;
    std::array<std::vector<Edge>, 3> faces;
    explicit System(const Geo &geometry)
        : field(geometry, .5, 1., true, true), common(2 * N), control(2 * N), primitive_rows(2 * N),
          slope_left(N), stage(2 * N), rate(2 * N) {
        field.input = 1.e6 / (p0 * cs);
        for (auto e : field.edges)
            faces[e.axis].push_back(e);
        for (int s = 0; s < 3; s++) {
            double sum = 0;
            for (const auto &g : geometry)
                sum += g.j * (s < 2 ? g.core[s] : g.recycle) * volume * Y;
            if (!(std::abs(sum - 1) < 1.e-12))
                throw std::runtime_error("source normalization");
        }
    }
    // Validate all stages, including the output of the final substep.
    void inspect(const All &f) {
        for (int i = 0; i < 2 * N; ++i) {
            common[i] = low(f[i]);
            auto z = decompose<D>(f[i]);
            if (!(z[0] > 0 && z[2] > 0 && z[3] > 0) ||
                !std::all_of(z.begin(), z.end(), [](double x) { return std::isfinite(x); }))
                throw Stop{i % N, i / N, low(z)};
            primitive_rows[i] = z;
        }
    }
    Budget totals(const All &f) {
        inspect(f);
        return field.totals(common);
    }
    void slopes(int s, int k) {
        const auto *v = primitive_rows.data() + s * N;
        for (int i = 0; i < N; ++i) {
            int x = i / (Y * Z), y = i % Y, z = (i / Y) % Z;
            if ((k == 0 && (!x || x + 1 == X)) || (k == 2 && (!z || z + 1 == Z))) {
                slope_left[i] = {};
                continue;
            }
            int a = k == 0 ? i - Y * Z : (k == 1 ? i + (y == 0 ? Y - 1 : -1) : i - Y);
            int b = k == 0 ? i + Y * Z : (k == 1 ? i + (y + 1 == Y ? 1 - Y : 1) : i + Y);
            for (int j = 0; j < width; ++j)
                slope_left[i][j] = .5 * limited(v[i][j] - v[a][j], v[b][j] - v[i][j]);
        }
    }
    void interior(int s, int k) {
        slopes(s, k);
        const double sign = s ? 1. : -1., r = velocity(s);
        const R *v = primitive_rows.data() + s * N;
        R *out = rate.data() + s * N;
        Work *work = field.work.data() + s * N;
        for (auto edge : faces[k]) {
            const int a = edge.a, b = edge.b;
            const auto &ga = field.g[a / Y], &gb = field.g[b / Y];
            double eflow = .5 * (field.drift[a].v[k] + field.drift[b].v[k]);
            double l = k == 2 ? .5 * r * (ga.line + gb.line) : 0;
            double c = sign * .5 * (ga.curv[k] + gb.curv[k]), d = sign * .5 * (ga.gb[k] + gb.gb[k]);
            R va, vb;
            for (int j = 0; j < width; ++j) {
                va[j] = v[a][j] + slope_left[a][j];
                vb[j] = v[b][j] - slope_left[b][j];
            }
            const auto A = complete<D>(va), B = complete<D>(vb);
            const R fa = transported<D>(A, eflow, l, c, d), fb = transported<D>(B, eflow, l, c, d);
            const R left = conserved_face<D>(A), right = conserved_face<D>(B);
            double wave = field.penalty[k] *
                          std::max(speed(low(va), eflow, l, c, d), speed(low(vb), eflow, l, c, d));
            R flux;
            const double ar = 2 * ga.b / (ga.b + gb.b), br = 2 * gb.b / (ga.b + gb.b);
            each<0, width>([&](auto i) {
                flux[i] = (fa[i] + fb[i] - wave * (right[i] - left[i])) * (.5 * edge.area);
                // w = mu B / m: transport R_pj / B^j across a single shared face.
                constexpr int j = per(i);
                out[a][i] -= flux[i] * (j == 0 ? 1. : j == 1 ? ar : ar * ar);
                out[b][i] += flux[i] * (j == 0 ? 1. : j == 1 ? br : br * br);
            });
            const double power = -.5 * sign * flux[0] * (field.phi[b] - field.phi[a]);
            out[a][2] += power;
            out[b][2] += power;
            work[a].electric += power;
            work[b].electric += power;
            work[a].magnetic -= (1 - ar) * flux[3];
            work[b].magnetic -= (br - 1) * flux[3];
        }
    }
    void local(int s, Budget &budget, Loss &core, Loss &wall) {
        double sign = s ? 1 : -1, r = velocity(s);
        for (int i = 0; i < N; ++i) {
            const int index = s * N + i, x = i / (Y * Z), z = (i / Y) % Z;
            const auto &h = field.g[i / Y];
            const auto &d = field.drift[i];
            const auto &a = primitive_rows[index];
            const auto f = complete<D>(a);
            const V v = low(a);
            R &q = rate[index];
            auto &w = field.work[index];
            // v acceleration; the magnetic moment factors were handled at faces.
            const double E = sign * r * h.line * field.dzphi[i], mirror = r * h.line * h.lz;
            auto force = [&](auto i0) {
                constexpr int p = par(i0), j = per(i0);
                if constexpr (p) {
                    return p * (E * f[id(p - 1, j)] + d.electric * f[i0] +
                                mirror * f[id(p - 1, j + 1)] + sign * d.magnetic * f[id(p, j + 1)]);
                } else
                    return 0.;
            };
            const double minus_force = force(std::integral_constant<int, 1>{});
            q[1] -= minus_force;
            each<4, width>([&](auto l) { q[l] -= force(l); });
            w.acceleration = v.m * minus_force;
            const double qt = a[5] * v.n;
            w.physical =
                -v.n * v.h * d.electric - mirror * qt - sign * magnetic_work<D>(f, a) * d.magnetic;
            if (x == 0 || x == X - 1) {
                double side = x ? 1 : -1;
                double c = std::max(0., side * sign * h.curv[0]);
                double b = std::max(0., side * sign * h.gb[0]);
                auto loss = transported<D>(f, 0, 0, c, b);
                Loss &sum = x ? wall : core;
                sum.n += volume * loss[0] / dx;
                sum.h += volume * loss[2] / dx;
                for (int j = 0; j < width; ++j)
                    q[j] -= loss[j] / dx;
                double debit = sign * loss[0] * field.phi[i] / dx;
                q[2] += debit;
                w.electric += debit;
            }
            if (x >= LCFS && (z == 0 || z + 1 == Z)) {
                double face_phi = field.planes.real[face(x, i % Y, z ? Z : 0)];
                auto loss = end_flux<D>(v, field.phi[i], face_phi, sign, z ? 1. : -1., r * h.line);
                wall.n += volume * loss[0] / dz;
                wall.h += volume * (loss[2] + sign * field.phi[i] * loss[0]) / dz;
                for (int j = 0; j < width; ++j)
                    q[j] -= loss[j] / dz;
            }
            double exchange = w.exchange(v);
            q[3] += exchange;
            budget.exchange[s] += volume * exchange;
            budget.absolute[s] += volume * std::abs(exchange);
            for (auto &value : q)
                value /= h.j;
        }
    }
    Budget higher(const All &f) {
        current = {};
        field.project(common);
        field.electric();
        std::fill(rate.begin(), rate.end(), R{});
        std::fill(field.work.begin(), field.work.end(), Work{});
        Loss core[2], wall[2];
        Budget budget;
        for (int s = 0; s < 2; ++s) {
            for (int k = 0; k < 3; ++k)
                interior(s, k);
            local(s, budget, core[s], wall[s]);
        }
        for (int i = 0; i < N; ++i) {
            V v[2] = {low(primitive_rows[i]), low(primitive_rows[i + N])}, delta[2] = {};
            collide(v[0], v[1], delta[0], delta[1]);
            for (int s = 0; s < 2; ++s) {
                double mass = s ? 1 : mu, other = s ? mu : 1, t = scalar(v[s]);
                double freq =
                    nu(mass, mass, v[s].n, t, t) + nu(mass, other, v[1 - s].n, t, scalar(v[1 - s]));
                int ix = i + s * N;
                auto coll = relaxation<D>(f[ix], v[s], delta[s], freq);
                for (int j = 0; j < width; ++j)
                    rate[ix][j] += coll[j];
            }
        }
        budget.recycled = wall[1].n;
        for (int s = 0; s < 2; ++s) {
            double sign = s ? 1 : -1;
            double temp = core[s].n > 0
                              ? std::clamp((core[s].h + field.input) / (1.5 * core[s].n), .1, 50.)
                              : 50.;
            budget.n[s] = wall[1].n - wall[s].n;
            budget.heating[s] = 1.5 * temp * core[s].n - core[s].h;
            budget.energy += budget.heating[s] + .15 * wall[1].n - wall[s].h;
            const auto hot = inject<D>(temp), cold = inject<D>(.1);
            double work = 0;
            for (int i = 0; i < N; ++i) {
                auto &h = field.g[i / Y];
                double inner = core[s].n * h.core[s], rec = wall[1].n * h.recycle;
                for (int j = 0; j < width; ++j)
                    rate[s * N + i][j] += inner * hot[j] + rec * cold[j];
                work += h.j * (inner + rec) * field.phi[i];
            }
            budget.energy += sign * volume * work;
            current.injection += 1.5 * temp * core[s].n + .15 * wall[1].n;
            current.losses += core[s].h + wall[s].h;
            current.charge_work += sign * volume * work;
        }
        return budget;
    }
    Budget rhs(const All &f) {
        inspect(f);
        if constexpr (D == 2) {
            Budget result = field.rhs(common, control);
            for (int i = 0; i < 2 * N; ++i)
                set(rate[i], control[i]);
            return result;
        } else
            return higher(f);
    }
    int phase = 0;
    void advance(All &f, double dt, Budget &budget) {
        phase = 1;
        auto a = rhs(f);
        const auto first = current;
        for (int i = 0; i < 2 * N; ++i)
            for (int j = 0; j < width; ++j)
                stage[i][j] = f[i][j] + dt * rate[i][j];
        phase = 2;
        auto b = rhs(stage);
        const auto second = current;
        for (int i = 0; i < 2 * N; ++i)
            for (int j = 0; j < width; ++j)
                stage[i][j] = f[i][j] + .25 * (stage[i][j] - f[i][j] + dt * rate[i][j]);
        phase = 3;
        auto c = rhs(stage);
        for (int i = 0; i < 2 * N; ++i)
            for (int j = 0; j < width; ++j)
                f[i][j] += (2. / 3) * (stage[i][j] - f[i][j] + dt * rate[i][j]);
        budget.add(a, dt / 6);
        budget.add(b, dt / 6);
        budget.add(c, 2 * dt / 3);
        cumulative.add(first, dt / 6);
        cumulative.add(second, dt / 6);
        cumulative.add(current, 2 * dt / 3);
        phase = 0;
    }
};
} // namespace ladder
