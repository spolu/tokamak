// Tensor P1 nodal DG. Every component has eight degrees of freedom per spatial cell.
#pragma once
#include "../ladder/basis.hpp"
#include "poisson.hpp"
#include <limits>

namespace spatial {
using namespace gf;
using ladder::Grid;
using ladder::id;
using ladder::Row;
constexpr int nodes = N * 8;
constexpr double rt3 = 1.7320508075688772935, near_weight = .5 * (1 + rt3),
                 far_weight = 1 - near_weight;
constexpr double cell_node = volume / 8.;
constexpr double h[3] = {dx, dy, dz};

// b=bx+2*by+4*bz. Base index of a two-point line parallel to axis k.
inline int line(int cell, int k, int f) {
    const int mask = (1 << k) - 1;
    return cell * 8 + (f & mask) + 2 * (f & ~mask);
}
inline double derivative(const Vec &v, int i, int k) {
    const int bit = 1 << k;
    return rt3 / h[k] * (v[i | bit] - v[i & ~bit]);
}
inline double trace(const Vec &v, int i, int other) {
    return near_weight * v[i] + far_weight * v[other];
}
struct Edge {
    int left, right;
    double fraction;
};
struct Stop {
    int s, node;
    V v;
    const char *reason;
};
struct Drift {
    double ex[3], grad[3], curv_phi, curv_B;
};
struct Loss {
    double n = 0, thermal = 0, charge = 0;
};
struct Ledger {
    double n[2] = {}, heat[2] = {}, injection = 0, loss = 0, source_phi = 0, lost_phi = 0;
    double work = 0, face_work = 0, field_work = 0, asymmetry = 0, absolute_face = 0, recycled = 0;
    double dual_work = 0, dual_absolute = 0, redistributed = 0;
    void add(const Ledger &b, double w) {
        for (int s = 0; s < 2; s++) {
            n[s] += w * b.n[s];
            heat[s] += w * b.heat[s];
        }
        injection += w * b.injection;
        loss += w * b.loss;
        source_phi += w * b.source_phi;
        lost_phi += w * b.lost_phi;
        work += w * b.work;
        face_work += w * b.face_work;
        field_work += w * b.field_work;
        asymmetry += w * b.asymmetry;
        absolute_face += w * b.absolute_face;
        dual_work += w * b.dual_work;
        dual_absolute += w * b.dual_absolute;
        redistributed += w * b.redistributed;
        recycled += w * b.recycled;
    }
};
struct Totals {
    double n[2] = {}, thermal = 0, field = 0;
};
inline bool positive(V v) {
    return v.n > 0 && v.h > 0 && v.p > 0 && std::isfinite(v.n) && std::isfinite(v.m) &&
           std::isfinite(v.h) && std::isfinite(v.p);
}
inline Drift drifts(const Vec &phi, int i, const Geometry &g) {
    const double x = derivative(phi, i, 0), y = derivative(phi, i, 1), z = derivative(phi, i, 2);
    const auto &b = g.ex;
    return {{b[1] * z - b[2] * y, b[2] * x - b[0] * z, b[0] * y - b[1] * x},
            {x, y, z},
            g.curv[0] * x + g.curv[1] * y + g.curv[2] * z,
            g.curv[0] * g.lr + g.curv[2] * g.lz};
}

// Match the D=2 and D=3 raw hierarchies. At D=2 central thirds are algebraic zero.
template <int D> Row<D> transport(const Row<D + 2> &a, double A, double L, double C, double G) {
    Row<D> f;
    ladder::each<0, ladder::count(D)>([&](auto i) {
        constexpr int p = ladder::par(i), j = ladder::per(i);
        f[i] = A * a[i] + L * a[id(p + 1, j)] + C * a[id(p + 2, j)] + G * a[id(p, j + 1)];
    });
    f[2] = .5 * f[2] + f[3];
    return f;
}
// Common dissipation scale. Hermite-4 streaming speed at a Maxwellian, not
// asserted to bound the complete nonlinear system out of equilibrium.
inline double penalty(V v, double a, double l, double c, double b) {
    double t = std::sqrt(v.h), u = std::abs(v.m);
    return std::abs(a) + std::abs(l) * (u + 2.3344142183389773 * t) +
           std::abs(c) * (u * u + 6 * v.h + 4 * u * t) + std::abs(b) * 3.5 * v.p;
}

// Only the limiter experiment switches transport operators. The original
// DG solver remains the default. Keep all eight states on both sides.
inline bool dual(int cell, int axis) { return axis != 1 && cell / (Z * Y) >= LCFS - 1; }

// Axisymmetric nodal coefficients and polarization tensors at z faces.
struct Subcell {
    Geo point;
    Vec metric;
    Subcell() : point(M * 8), metric(X * (Z + 1) * 3) {}
};

// Optional fully-DG face contrast. The default retains the original products and jumps.
struct FaceRule {
    bool product = false;
    double penalty = 1.;
};

// For two linear fields T(A) T(U) - T(A U) = -near * far * deltaA * deltaU.
inline double product_delta(double a, double b, double u, double v) {
    return .5 * (a - b) * (u - v);
}

template <int D, bool Hybrid = false> struct DG {
    static_assert(D == 2 || D == 3);
    static constexpr int width = ladder::count(D);
    using R = Row<D>;
    using State = Grid<D>;
    const Geo &geom;
    const Geo *transport_grid;
    const Geometry &point(int i) const {
        int cell = i / (8 * Y);
        return transport_grid ? (*transport_grid)[cell * 8 + (i & 7)] : geom[cell];
    }
    Poisson potential;
    Vec charge, phi, charge_rate, dphi;
    std::vector<Drift> drift;
    State z, rate, stage;
    struct Point {
        R flux;
        double wave;
    };
    std::array<std::vector<Point>, 3> faces;
    std::array<std::vector<Edge>, 3> edges;
    int phase = 0;
    // Distinct pointers allow fixed-state decomposition only. Evolution
    // passes the same geometry to the charge solve and transport operator.
    explicit DG(const Geo &g, const Subcell *sub = nullptr) : DG(g, sub, sub) {}
    DG(const Geo &g, const Subcell *polarization, const Subcell *transport_data)
        : geom(g), transport_grid(transport_data ? &transport_data->point : nullptr),
          potential(g, polarization ? &polarization->point : nullptr,
                    polarization ? &polarization->metric : nullptr),
          charge(nodes), phi(nodes), charge_rate(nodes), dphi(nodes), drift(nodes), z(2 * nodes),
          rate(2 * nodes), stage(2 * nodes) {
        for (auto &face : faces)
            face.resize(nodes);
        for (int x = 0; x < X; x++)
            for (int zz = 0; zz < Z; zz++)
                for (int y = 0; y < Y; y++) {
                    int i = at(x, y, zz);
                    if (x + 1 < X)
                        edges[0].push_back({i, at(x + 1, y, zz), 1.});
                    edges[1].push_back({i, at(x, (y + 1) % Y, zz), 1.});
                    if (zz + 1 < Z)
                        edges[2].push_back({i, at(x, y, zz + 1), 1.});
                    else if (x < LCFS) {
                        // Lower receiver y samples upper donor y+shift. Same flux, opposite lifts.
                        double r = .23018279736 + (x + .5) * dx - .04;
                        double j = y - 1.5 * (1.2 + 1.4 * std::pow(r / .23018279736, 2)) * Y;
                        int p = (int(std::floor(j)) % Y + Y) % Y;
                        edges[2].push_back({i, at(x, p, 0), 1 - (j - std::floor(j))});
                        edges[2].push_back({i, at(x, (p + 1) % Y, 0), j - std::floor(j)});
                    }
                }
        for (int s = 0; s < 3; s++) {
            double sum = 0;
            if (transport_grid) {
                if (transport_grid->size() != 8 * M)
                    throw std::runtime_error("invalid nodal chart");
                for (const auto &q : *transport_grid)
                    sum += q.j * (s < 2 ? q.core[s] : q.recycle) * cell_node * Y;
            } else {
                for (const auto &q : g)
                    sum += q.j * (s < 2 ? q.core[s] : q.recycle) * volume * Y;
            }
            if (!std::isfinite(sum) || std::abs(sum - 1) > 2.e-12)
                throw std::runtime_error("source normalization");
        }
    }
    bool pressure_split = false;
    FaceRule (*face_rule)(int axis, int left_x) = nullptr;
    // Optional stage-local central-flux edits. The unmodified electric velocity
    // determines the jump speed; work always uses the edited number flux.
    void (*central)(DG &, int, const State &) = nullptr;
    Vec binormal_shift;
    State second_face;
    // Optional electron x0/x1 jump fluxes. Prepare only after the stage-local
    // site speeds exist. Keep the two lifts and the number-work path shared.
    void (*prepare_jump)(DG &, const State &) = nullptr;
    State electron_jump;
    int jump_width = 0;
    // Optional conservative intra-cell transfer, after all rates but before
    // charge-rate inversion. It must update charge_rate and work as well.
    void (*transfer_rate)(DG &, const State &, Ledger &, const Loss &) = nullptr;
    void (*observe)(const DG &, const State &, const Ledger &, const Loss &) = nullptr;
    int step = 0, gram_step = -1, gram_stage = -1, gram_node = -1;
    long long gram_hits = 0;
    void inspect(const State &f) {
        for (int s = 0; s < 2; s++)
            for (int base = 0; base < nodes; base += 8) {
                V sum{};
                for (int j = 0; j < 8; j++) {
                    int i = s * nodes + base + j;
                    z[i] = ladder::decompose<D>(f[i]);
                    const V v = ladder::low(z[i]);
                    if (!positive(v) ||
                        (D == 3 && (!std::isfinite(z[i][4]) || !std::isfinite(z[i][5]))))
                        throw Stop{s, base + j, v, "node"};
                    if constexpr (D == 3) {
                        if (phase != 0 && !ladder::admissible<3>(z[i])) {
                            if (!gram_hits) {
                                gram_step = step;
                                gram_stage = phase;
                                gram_node = i;
                            }
                            ++gram_hits;
                        }
                    }
                    sum += ladder::low(f[i]);
                }
                V avg = primitive(sum * .125);
                if (!positive(avg))
                    throw Stop{s, base, avg, "mean"};
            }
    }
    void field(const State &f) {
        for (int i = 0; i < nodes; i++)
            charge[i] = f[i + nodes][0] - f[i][0];
        potential.solve(charge, phi);
        for (int i = 0; i < nodes; i++) {
            if (!std::isfinite(phi[i]))
                throw Stop{-1, i, {}, "potential"};
            drift[i] = drifts(phi, i, point(i));
        }
    }
    Totals totals(const State &f) {
        inspect(f);
        field(f);
        Totals a;
        for (int i = 0; i < nodes; i++) {
            double w = cell_node * point(i).j;
            for (int s = 0; s < 2; s++)
                a.n[s] += w * f[s * nodes + i][0];
            a.thermal += w * (f[i][2] + f[i + nodes][2]);
            a.field += .5 * w * charge[i] * phi[i];
        }
        return a;
    }
    // One oriented numerical flux. Left and right have independent trace
    // stencils, but the same charge flux multiplies the potential difference.
    // The pair may lie in one cell, across two dual cells, or at the DG seam.
    template <bool left_dual, bool right_dual>
    void paired(int s, int k, int a, int c, double fraction, const State &f, Ledger &b) {
        static_assert(left_dual || right_dual);
        const int offset = s * nodes, bit = 1 << k, a0 = a ^ bit, c1 = c ^ bit;
        constexpr double la = left_dual ? 1. : near_weight, lb = left_dual ? 0. : far_weight;
        constexpr double ra = right_dual ? 1. : near_weight, rb = right_dual ? 0. : far_weight;
        const auto *v = faces[k].data();
        R *out = rate.data() + offset;
        const auto *u = f.data() + offset;
        double wave = std::max(v[a].wave, v[c].wave);
        if constexpr (!left_dual)
            wave = std::max(wave, v[a0].wave);
        if constexpr (!right_dual)
            wave = std::max(wave, v[c1].wave);
        double transfer = 0, diffusive = 0;
        for (int l = 0; l < width; l++) {
            double fa = la * v[a].flux[l] + lb * v[a0].flux[l];
            double fc = ra * v[c].flux[l] + rb * v[c1].flux[l];
            double jump = (ra * u[c][l] + rb * u[c1][l]) - (la * u[a][l] + lb * u[a0][l]);
            // Area / dual-node volume = 2/h. The half in Rusanov cancels it.
            double flux = (fa + fc - wave * jump) * (fraction / h[k]);
            out[a][l] -= la * flux;
            out[c][l] += ra * flux;
            if constexpr (!left_dual)
                out[a0][l] -= lb * flux;
            if constexpr (!right_dual)
                out[c1][l] += rb * flux;
            if (!l) {
                transfer = flux;
                diffusive = -wave * jump * (fraction / h[k]);
            }
        }
        double jump_phi = (ra * phi[c] + rb * phi[c1]) - (la * phi[a] + lb * phi[a0]);
        double w = (s ? -.5 : .5) * transfer * jump_phi;
        if constexpr (!left_dual) {
            // The DG volume already covers the path to its face. The
            // remaining drop belongs entirely to the dual control volume.
            out[c][2] += 2 * w;
        } else if constexpr (!right_dual) {
            out[a][2] += 2 * w;
        } else {
            double moved = 0;
            if (pressure_split) {
                // Redistribute only the numerical penalty work. The
                // two nodal weights are proportional to n T_parallel.
                const R &L = z[offset + a], &R0 = z[offset + c];
                double l = L[0] * L[2], r = R0[0] * R0[2];
                moved = (s ? -.5 : .5) * diffusive * jump_phi * ((l - r) / (l + r));
                b.redistributed += cell_node * std::abs(moved);
            }
            out[a][2] += w + moved;
            out[c][2] += w - moved;
        }
        b.face_work += 2 * cell_node * w;
        b.absolute_face += 2 * cell_node * std::abs(w);
        b.dual_work += 2 * cell_node * w;
        b.dual_absolute += 2 * cell_node * std::abs(w);
    }
    // Weak derivative: two Gauss nodes, exact linear test gradients, unmodified
    // polynomial flux traces. No division by extrapolated interior face density.
    void interior(int s, int k, const State &f, Ledger &b) {
        const int bit = 1 << k, offset = s * nodes;
        const double inv = 1 / h[k], sign = s ? 1. : -1.;
        const auto *v = faces[k].data();
        R *out = rate.data() + offset;
        for (int i = 0; i < nodes; i++)
            if (!(i & bit)) {
                if constexpr (Hybrid) {
                    if (dual(i / 8, k)) {
                        paired<true, true>(s, k, i, i + bit, 1., f, b);
                        continue;
                    }
                }
                for (int l = 0; l < width; l++) {
                    double w = (v[i].flux[l] + v[i + bit].flux[l]) * (rt3 * inv);
                    out[i][l] -= w;
                    out[i + bit][l] += w;
                }
            }
        for (auto e : edges[k])
            for (int j = 0; j < 4; j++) {
                int a = line(e.left, k, j) + bit, c = line(e.right, k, j);
                if constexpr (Hybrid) {
                    if (dual(e.left, k)) {
                        if (!dual(e.right, k))
                            throw std::runtime_error("unpaired reverse seam");
                        paired<true, true>(s, k, a, c, e.fraction, f, b);
                        continue;
                    }
                    if (dual(e.right, k)) {
                        paired<false, true>(s, k, a, c, e.fraction, f, b);
                        continue;
                    }
                }
                const int a0 = a - bit, c1 = c + bit;
                double wave = std::max({v[a].wave, v[a0].wave, v[c].wave, v[c1].wave});
                const FaceRule rule = face_rule ? face_rule(k, e.left / (Y * Z)) : FaceRule{};
                wave *= rule.penalty;
                double jump_phi = trace(phi, c, c1) - trace(phi, a, a0);
                for (int l = 0; l < width; l++) {
                    double fa = near_weight * (v[a].flux[l] + v[c].flux[l]) +
                                far_weight * (v[a0].flux[l] + v[c1].flux[l]);
                    // Update the common transfer before either lift and the work debit.
                    if (rule.product) {
                        auto delta = [&](int i, int j) {
                            return product_delta(drift[i].ex[k], drift[j].ex[k], f[offset + i][l],
                                                 f[offset + j][l]);
                        };
                        fa += delta(a, a0) + delta(c, c1);
                    }
                    if (!second_face.empty() && k == 0 && e.left / (Y * Z) == 1)
                        fa += near_weight * (second_face[a][l] + second_face[c][l]) +
                              far_weight * (second_face[a0][l] + second_face[c1][l]);
                    double jump = near_weight * (f[offset + c][l] - f[offset + a][l]) +
                                  far_weight * (f[offset + c1][l] - f[offset + a0][l]);
                    double flux = (fa - wave * jump) * (e.fraction * inv);
                    if (l < jump_width && s == 0 && k == 0 && e.left < Y * Z)
                        flux = (fa + electron_jump[a][l]) * (e.fraction * inv);
                    out[a][l] -= near_weight * flux;
                    out[a0][l] -= far_weight * flux;
                    out[c][l] += near_weight * flux;
                    out[c1][l] += far_weight * flux;
                    if (l == 0) {
                        // Numerical electric work cancels the paired charge transfer.
                        double w = -.5 * sign * flux * jump_phi;
                        out[a][2] += near_weight * w;
                        out[a0][2] += far_weight * w;
                        out[c][2] += near_weight * w;
                        out[c1][2] += far_weight * w;
                        b.face_work += 2 * cell_node * w;
                        b.absolute_face += 2 * cell_node * std::abs(w);
                    }
                }
            }
    }
    // Absorbing radial magnetic drifts, reflected sub-barrier orbits at z ends.
    void boundary(int s, int k, int cell, int side, const State &f, Loss &acc) {
        const int bit = 1 << k;
        double sign = s ? 1. : -1.;
        for (int j = 0; j < 4; j++) {
            const int a = line(cell, k, j) + (side > 0 ? bit : 0), c = a ^ bit;
            const auto &g = point(a);
            // Use the nearest interior node throughout, never a conditional
            // fallback from an extrapolated negative density or temperature.
            auto va = ladder::decompose<D>(f[a + s * nodes]);
            V v = ladder::low(va);
            const double wall_phi = trace(phi, a, c);
            const bool fv = Hybrid && dual(cell, k);
            const double wa = fv ? 1. : near_weight, wc = fv ? 0. : far_weight;
            R sink;
            if (k == 0) {
                double ca = std::max(0., side * sign * g.curv[0]),
                       gb = std::max(0., side * sign * g.gb[0]);
                sink = transport<D>(ladder::complete<D>(va), 0., 0., ca, gb);
            } else {
                sink = ladder::end_flux<D>(v, phi[a], wall_phi, sign, side, velocity(s) * g.line);
                // With a dual-node sink all flux moments and the potential
                // debit refer to the same departure point. The wall barrier
                // still uses the potential trace.
                if (!fv)
                    sink[2] += sign * (phi[a] - wall_phi) * sink[0];
            }
            double factor = 2 / h[k];
            for (int l = 0; l < width; l++) {
                rate[a + s * nodes][l] -= wa * factor * sink[l];
                rate[c + s * nodes][l] -= wc * factor * sink[l];
            }
            acc.n += cell_node * factor * sink[0];
            acc.thermal += cell_node * factor * sink[2];
            acc.charge += cell_node * factor * sign * (fv ? phi[a] : wall_phi) * sink[0];
        }
    }
    void species(int s, const State &f, Ledger &b, Loss &core, Loss &wall) {
        const double sign = s ? 1. : -1., r = velocity(s);
        if (central)
            central(*this, s, f);
        for (int i = 0; i < nodes; i++) {
            const auto &g = point(i);
            const auto &d = drift[i];
            const auto a = ladder::complete<D>(z[i + s * nodes]);
            V v = ladder::low(z[i + s * nodes]);
            auto &q = rate[i + s * nodes];
            double power = 0;
            for (int k = 0; k < 3; k++) {
                auto &u = faces[k][i];
                double A = d.ex[k], L = k == 2 ? r * g.line : 0., C = sign * g.curv[k],
                       G = sign * g.gb[k];
                double flow = k == 1 && i < int(binormal_shift.size()) ? A + binormal_shift[i] : A;
                u.flux = transport<D>(a, flow, L, C, G);
                u.wave = penalty(v, A, L, C, G);
                // Paired number transfers replace, not supplement, DG
                // volume and surface work on the two-volume lines.
                if (!Hybrid || !dual(i / 8, k))
                    power -= sign * d.grad[k] * u.flux[0];
            }
            q[2] = power;
            b.work += cell_node * power;
            const double epar = sign * r * g.line * d.grad[2], mirror = r * g.line * g.lz;
            auto source = [&](auto ix) {
                constexpr int p = ladder::par(ix), j = ladder::per(ix);
                if constexpr (p > 0)
                    q[ix] -= p * (epar * a[id(p - 1, j)] + d.curv_phi * a[ix] +
                                  mirror * a[id(p - 1, j + 1)] + sign * d.curv_B * a[id(p, j + 1)]);
                if constexpr (j > 0)
                    q[ix] += j * (faces[0][i].flux[ix] * g.lr + faces[2][i].flux[ix] * g.lz);
            };
            source(std::integral_constant<int, 1>{});
            ladder::each<3, width>(source);
        }
        if (s == 0 && prepare_jump)
            prepare_jump(*this, f);
        for (int k = 0; k < 3; k++)
            interior(s, k, f, b);
        for (int y = 0; y < Y; y++) {
            for (int zz = 0; zz < Z; zz++) {
                boundary(s, 0, at(0, y, zz), -1, f, core);
                boundary(s, 0, at(X - 1, y, zz), 1, f, wall);
            }
            for (int x = LCFS; x < X; x++) {
                boundary(s, 2, at(x, y, 0), -1, f, wall);
                boundary(s, 2, at(x, y, Z - 1), 1, f, wall);
            }
        }
    }
    Ledger rhs(const State &f) {
        inspect(f);
        field(f);
        Ledger b;
        std::fill(rate.begin(), rate.end(), R{});
        Loss core[2], wall[2];
        for (int s = 0; s < 2; s++)
            species(s, f, b, core[s], wall[s]);
        b.work += b.face_work;
        b.recycled = wall[1].n;
        R hot[2];
        const R cold = ladder::inject<D>(.1);
        for (int s = 0; s < 2; s++) {
            const double t =
                core[s].n > 0
                    ? std::clamp((core[s].thermal + 1.e6 / (p0 * cs)) / (1.5 * core[s].n), .1, 50.)
                    : 50.;
            hot[s] = ladder::inject<D>(t);
            b.heat[s] = hot[s][2] * core[s].n - core[s].thermal;
            b.n[s] = b.recycled - wall[s].n;
            b.injection += hot[s][2] * core[s].n + cold[2] * b.recycled;
            b.loss += core[s].thermal + wall[s].thermal;
            b.lost_phi += core[s].charge + wall[s].charge;
        }
        for (int i = 0; i < nodes; i++) {
            const auto &g = point(i);
            V v[2] = {ladder::low(z[i]), ladder::low(z[nodes + i])}, delta[2] = {};
            collide(v[0], v[1], delta[0], delta[1]);
            for (int s = 0; s < 2; s++) {
                const double mass = s ? 1. : mu, other = s ? mu : 1., temp = scalar(v[s]);
                const double freq = nu(mass, mass, v[s].n, temp, temp) +
                                    nu(mass, other, v[1 - s].n, temp, scalar(v[1 - s]));
                const int ix = i + s * nodes;
                const R col = ladder::relaxation<D>(f[ix], v[s], delta[s], freq);
                double inner = core[s].n * g.core[s], rec = b.recycled * g.recycle;
                for (int l = 0; l < width; l++)
                    rate[ix][l] = rate[ix][l] / g.j + col[l] + hot[s][l] * inner + cold[l] * rec;
                b.source_phi += cell_node * g.j * (s ? 1. : -1.) * (inner + rec) * phi[i];
            }
            charge_rate[i] = rate[i + nodes][0] - rate[i][0];
        }
        if (transfer_rate)
            transfer_rate(*this, f, b, core[0]);
        // Unlike a symmetric Poisson inverse the post-solve twist need not be
        // reciprocal. Measure that defect explicitly, without feeding it back.
        potential.solve(charge_rate, dphi);
        for (int i = 0; i < nodes; i++) {
            double w = cell_node * point(i).j;
            b.field_work += w * phi[i] * charge_rate[i];
            b.asymmetry += .5 * w * (dphi[i] * charge[i] - phi[i] * charge_rate[i]);
        }
        if (observe)
            observe(*this, f, b, core[0]);
        return b;
    }
    void advance(State &f, double dt, Ledger &total) {
        phase = 1;
        auto a = rhs(f);
        for (int i = 0; i < 2 * nodes; i++)
            for (int l = 0; l < width; l++)
                stage[i][l] = f[i][l] + dt * rate[i][l];
        phase = 2;
        auto b = rhs(stage);
        for (int i = 0; i < 2 * nodes; i++)
            for (int l = 0; l < width; l++)
                stage[i][l] = f[i][l] + .25 * (stage[i][l] - f[i][l] + dt * rate[i][l]);
        phase = 3;
        auto c = rhs(stage);
        for (int i = 0; i < 2 * nodes; i++)
            for (int l = 0; l < width; l++)
                f[i][l] += (2. / 3) * (stage[i][l] - f[i][l] + dt * rate[i][l]);
        total.add(a, dt / 6);
        total.add(b, dt / 6);
        total.add(c, dt * (2. / 3));
        phase = 0;
    }
};
} // namespace spatial
