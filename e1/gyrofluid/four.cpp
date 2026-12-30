// Conservative two-species gyrofluid, no future input or prescribed potential.
#include "four.hpp"
#include <chrono>
#include <iomanip>
#include <string>

namespace gf {
using Clock = std::chrono::steady_clock;
struct Budget {
    double n[2] = {}, energy = 0, heating[2] = {}, recycled = 0;
    double exchange[2] = {}, absolute[2] = {};
    void add(const Budget &a, double w) {
        for (int s = 0; s < 2; s++) {
            n[s] += w * a.n[s];
            heating[s] += w * a.heating[s];
            exchange[s] += w * a.exchange[s];
            absolute[s] += w * a.absolute[s];
        }
        energy += w * a.energy;
        recycled += w * a.recycled;
    }
};
struct Stop {
    int i, s;
    V bad;
};
struct Drift {
    double v[3], electric, magnetic;
};
struct Edge {
    int a, b, axis;
    double area;
};
struct Loss {
    double n = 0, h = 0;
};
struct Heat {
    double qp, qt, ell;
};
// Continuous P1 potential in the field-line direction. The load map is the
// transpose of interpolation back to cell centers, including the shifted seam.
inline int face(int x, int y, int z) { return (x * (Z + 1) + z) * Y + y; }
Geo surfaces(const Geo &g) {
    Geo planes(X * (Z + 1));
    for (int x = 0; x < X; x++)
        for (int z = 0; z <= Z; z++) {
            int i = x * Z;
            const auto &a = g[i + std::max(0, z - 1)];
            const auto &b = g[i + std::min(Z - 1, z)];
            auto &m = planes[x * (Z + 1) + z];
            m.xx = .5 * (a.xx + b.xx);
            m.xy = .5 * (a.xy + b.xy);
            m.yy = .5 * (a.yy + b.yy);
        }
    return planes;
}
// Face work and the moment forces cancel analytically in the cold parallel
// limit. Track the discrete residual BEFORE any change to the pressure split.
struct Work {
    double electric = 0, magnetic = 0, acceleration = 0, physical = 0;
    double defect() const { return electric + magnetic + acceleration - physical; }
    double exchange(V a) const { return defect() * a.p / (a.p + .5 * a.h); }
};
struct Model {
    Geo g;
    Polarization<Z + 1> planes;
    Vec phi;
    std::vector<Edge> edges, seams;
    std::vector<Drift> drift;
    std::vector<Heat> heat;
    Field prim;
    std::array<Field, 3> slope0;
    Vec dzphi;
    double heat_length, input;
    bool share, orbit;
    // Controls used only by the short response experiments (drive.cpp).
    std::array<double, 3> penalty{1., 1., 1.};
    bool sealed_inner = false;
    std::vector<Work> work;
    explicit Model(const Geo &geo, double cap, double mw, bool compatible = false,
                   bool path = false)
        : g(geo), planes(surfaces(g)), phi(N), drift(N), heat(N), prim(2 * N), dzphi(N),
          heat_length(cap), input(mw * 1.e6 / (6 * p0 * cs)), share(compatible), orbit(path),
          work(2 * N) {
        for (auto &d : slope0)
            d.resize(N);
        for (int x = 0; x < X; x++)
            for (int z = 0; z < Z; z++)
                for (int y = 0; y < Y; y++) {
                    int a = at(x, y, z);
                    if (x + 1 < X)
                        edges.push_back({a, a + Y * Z, 0, 1 / dx});
                    edges.push_back({a, at(x, (y + 1) % Y, z), 1, 1 / dy});
                    if (z + 1 < Z)
                        edges.push_back({a, a + Y, 2, 1 / dz});
                    else if (x < LCFS) {
                        // The lower donor comes from upper y + 1.5 q periods.
                        // Split each face by overlap; the very same flux leaves and enters.
                        double r0 = .23018279736, r = r0 + (x + .5) * dx - .04;
                        double shift = 1.5 * (1.2 + 1.4 * r * r / (r0 * r0)) * Y;
                        double t = y - shift, frac = t - std::floor(t);
                        int j = (int(std::floor(t)) % Y + Y) % Y;
                        edges.push_back({a, at(x, j, 0), 2, (1 - frac) / dz});
                        edges.push_back({a, at(x, (j + 1) % Y, 0), 2, frac / dz});
                        seams.push_back({face(x, y, Z), at(x, j, 0), 2, 1 - frac});
                        seams.push_back({face(x, y, Z), at(x, (j + 1) % Y, 0), 2, frac});
                    }
                }
    }
    void project(const Field &f) {
        auto &v = planes.real;
        std::fill(v.begin(), v.end(), 0.);
        for (int x = 0; x < X; x++)
            for (int z = 0; z < Z; z++)
                for (int y = 0; y < Y; y++) {
                    int i = at(x, y, z), k = face(x, y, z);
                    phi[i] = .5 * g[i / Y].j * (f[N + i].n - f[i].n);
                    if (x >= LCFS || z != 0)
                        v[k] += phi[i];
                    v[k + Y] += phi[i];
                }
        // Open ends have half the dual volume. Closed ends share the upper
        // degrees of freedom; lower-side charge arrives by the adjoint shift.
        for (int x = LCFS; x < X; x++)
            for (int y = 0; y < Y; y++) {
                v[face(x, y, 0)] *= 2;
                v[face(x, y, Z)] *= 2;
            }
        for (auto q : seams)
            v[q.a] += q.area * phi[q.b];
        planes.solve();
        for (int x = 0; x < X; x++)
            for (int z = 0; z < Z; z++)
                for (int y = 0; y < Y; y++) {
                    int i = at(x, y, z), k = face(x, y, z);
                    phi[i] = .5 * ((x >= LCFS || z != 0 ? v[k] : 0.) + v[k + Y]);
                }
        for (auto q : seams)
            phi[q.b] += .5 * q.area * v[q.a];
    }
    void electric() {
        std::fill(dzphi.begin(), dzphi.end(), 0.);
        for (const auto &edge : edges)
            if (edge.axis == 2) {
                double d = .5 * edge.area * (phi[edge.b] - phi[edge.a]);
                dzphi[edge.a] += d;
                dzphi[edge.b] += d;
            }
        for (int x = 0; x < X; x++)
            for (int z = 0; z < Z; z++)
                for (int y = 0; y < Y; y++) {
                    int i = at(x, y, z);
                    auto &h = g[i / Y];
                    auto &r = drift[i];
                    const double gx = ((x == X - 1 ? -phi[i] : phi[i + Y * Z]) -
                                       (x == 0 ? -phi[i] : phi[i - Y * Z])) /
                                      (2 * dx);
                    double gy =
                        (phi[at(x, (y + 1) % Y, z)] - phi[at(x, (y + Y - 1) % Y, z)]) / (2 * dy);
                    double gz = dzphi[i];
                    r.v[0] = h.ex[1] * gz - h.ex[2] * gy;
                    r.v[1] = h.ex[2] * gx - h.ex[0] * gz;
                    r.v[2] = h.ex[0] * gy - h.ex[1] * gx;
                    r.electric = h.curv[0] * gx + h.curv[1] * gy + h.curv[2] * gz;
                    r.magnetic = h.curv[0] * h.lr + h.curv[2] * h.lz;
                }
    }
    void reconstruct(int s) {
        const V *v = prim.data() + s * N;
        double mass = s == 0 ? mu : 1., other = s == 0 ? 1. : mu;
        for (int x = 0; x < X; x++)
            for (int z = 0; z < Z; z++)
                for (int y = 0; y < Y; y++) {
                    const int i = at(x, y, z);
                    V a = v[i], b = prim[(1 - s) * N + i];
                    slope0[0][i] = x > 0 && x + 1 < X ? slope(v[i - Y * Z], a, v[i + Y * Z]) : V{};
                    slope0[1][i] = slope(v[at(x, (y + Y - 1) % Y, z)], a, v[at(x, (y + 1) % Y, z)]);
                    slope0[2][i] = z > 0 && z + 1 < Z ? slope(v[i - Y], a, v[i + Y]) : V{};
                    double freq = nu(mass, mass, a.n, scalar(a), scalar(a)) +
                                  nu(mass, other, b.n, scalar(a), scalar(b));
                    const double vt = std::sqrt(a.h);
                    // Local diffusive Q_parallel and Q_perp. Smooth mean free path cap.
                    double ell = heat_length / (1 + heat_length * freq / (vt * velocity(s)));
                    const auto &h = g[i / Y];
                    double d = -a.n * vt * ell * h.line / h.j;
                    V grad = slope0[2][i] * (1 / dz);
                    heat[i] = {d * grad.h, d * grad.p / 3, d};
                }
    }
    void interior(int s, V *rate) {
        const double sign = s ? 1 : -1, r = velocity(s);
        const V *v = prim.data() + s * N;
        for (auto ed : edges) {
            int a = ed.a, b = ed.b, k = ed.axis;
            const auto &ga = g[a / Y], &gb = g[b / Y];
            double eflow = .5 * (drift[a].v[k] + drift[b].v[k]);
            double l = k == 2 ? .5 * r * (ga.line + gb.line) : 0;
            double c = sign * .5 * (ga.curv[k] + gb.curv[k]), d = sign * .5 * (ga.gb[k] + gb.gb[k]);
            V va = v[a] + slope0[k][a] * .5, vb = v[b] - slope0[k][b] * .5;
            Heat qa = heat[a], qb = heat[b];
            if (k == 2) {
                const double coeff = .5 * (qa.ell + qb.ell) / dz;
                qa.qp = qb.qp = coeff * (v[b].h - v[a].h);
                qa.qt = qb.qt = coeff * (v[b].p - v[a].p) / 3;
            }
            Flux left = physical(va, eflow, l, c, d, qa.qp, qa.qt);
            Flux right = physical(vb, eflow, l, c, d, qb.qp, qb.qt);
            double wave = penalty[k] * std::max(left.max_speed, right.max_speed);
            V flux = (left.f + right.f - (conserved(vb) - conserved(va)) * wave) * (.5 * ed.area);
            // Conservative total energy; distribute work of the numerical charge flux
            // to both cells. Sum cancels the time derivative of field energy.
            double power = -.5 * sign * flux.n * (phi[b] - phi[a]);
            const double u = 2 * flux.p / (ga.b + gb.b);
            double ma = flux.p - ga.b * u, mb = gb.b * u - flux.p;
            rate[a] -= flux;
            rate[b] += flux;
            rate[a].h += power;
            rate[b].h += power;
            rate[a].p += ma;
            rate[b].p += mb;
            work[s * N + a].electric += power;
            work[s * N + b].electric += power;
            work[s * N + a].magnetic -= ma;
            work[s * N + b].magnetic -= mb;
        }
    }
    Budget rhs(const Field &f, Field &rhs) {
        for (int i = 0; i < 2 * N; i++) {
            V v = primitive(f[i]);
            if (!(v.n > 0 && v.h > 0 && v.p > 0 && std::isfinite(v.n + v.h + v.p + v.m)))
                throw Stop{i % N, i / N, v};
            prim[i] = v;
        }
        project(f);
        electric();
        std::fill(rhs.begin(), rhs.end(), V{});
        std::fill(work.begin(), work.end(), Work{});
        Loss core[2], wall[2];
        Budget budget;
        for (int s = 0; s < 2; s++) {
            double sign = s ? 1 : -1, r = velocity(s);
            V *rate = rhs.data() + s * N;
            reconstruct(s);
            interior(s, rate);
            for (int i = 0; i < N; i++) {
                auto &h = g[i / Y];
                auto &d = drift[i];
                V v = prim[i + s * N];
                const double m = v.n * v.m, p = v.n * v.p;
                // Parallel electric and mirror acceleration, including B* correction.
                double minus_force = sign * r * h.line * v.n * dzphi[i] + m * d.electric +
                                     r * h.line * p * h.lz +
                                     sign * (v.m * p + heat[i].qt) * d.magnetic;
                rate[i].m -= minus_force;
                auto &w = work[s * N + i];
                w.acceleration = v.m * minus_force;
                // Source of I_parallel=H-P-M^2/(2n) in the continuum. E x B work
                // cancels grad-B work, and parallel acceleration cancels flow work.
                w.physical = -v.n * v.h * d.electric - r * h.line * heat[i].qt * h.lz -
                             sign * (p * v.h + v.m * heat[i].qt) * d.magnetic;
                int x = i / (Y * Z), z = (i / Y) % Z;
                if ((x == 0 && !sealed_inner) || x == X - 1) {
                    // Absorbing radial boundaries, phi=0: no normal ExB drift.
                    double out = x ? 1 : -1;
                    double c = std::max(0., out * sign * h.curv[0]);
                    double b = std::max(0., out * sign * h.gb[0]);
                    V loss = physical(v, 0, 0, c, b, heat[i].qp, heat[i].qt).f * (1 / dx);
                    auto &total = x ? wall[s] : core[s];
                    total.n += volume * loss.n;
                    total.h += volume * loss.h;
                    rate[i] -= loss;
                    rate[i].h += sign * loss.n * phi[i];
                    w.electric += sign * loss.n * phi[i];
                }
                if (x >= LCFS && (z == 0 || z == Z - 1)) {
                    double face_phi = planes.real[face(x, i % Y, z ? Z : 0)];
                    const double out = z ? 1. : -1., line = r * h.line;
                    V loss = (orbit ? orbit_sheath(v, phi[i], face_phi, sign, out, line)
                                    : sheath(v, face_phi, sign, out, line)) *
                             (1 / dz);
                    // Use the same energy reference for the kinetic loss and
                    // its potential energy; no extra cell-to-face debit in orbit mode.
                    const double origin = orbit ? phi[i] : face_phi;
                    wall[s].n += volume * loss.n;
                    wall[s].h += volume * (loss.h + sign * origin * loss.n);
                    rate[i].h += sign * loss.n * (phi[i] - origin);
                    w.electric += sign * loss.n * (phi[i] - origin);
                    rate[i] -= loss;
                }
                if (share) {
                    // Same conserved energy and momentum. Share the truncation
                    // work in proportion to the two thermal reservoirs. This is
                    // an explicit numerical magnetic-moment source, not a floor.
                    double correction = w.exchange(v);
                    rate[i].p += correction;
                    budget.exchange[s] += volume * correction;
                    budget.absolute[s] += volume * std::abs(correction);
                }
                rate[i] = rate[i] * (1 / h.j);
            }
        }
        // Both recycling rates track actual ion losses; the core returns each
        // species' inner-boundary losses plus half the prescribed sector power.
        for (int i = 0; i < N; i++)
            collide(prim[i], prim[N + i], rhs[i], rhs[N + i]);
        budget.recycled = wall[1].n;
        for (int s = 0; s < 2; s++) {
            double sign = s ? 1 : -1;
            double temp =
                core[s].n > 0 ? std::clamp((core[s].h + input) / (1.5 * core[s].n), .1, 50.) : 50.;
            budget.n[s] = wall[1].n - wall[s].n;
            budget.heating[s] = sealed_inner ? input : 1.5 * temp * core[s].n - core[s].h;
            budget.energy += budget.heating[s] + .15 * wall[1].n - wall[s].h;
            double field_work = 0;
            for (int i = 0; i < N; i++) {
                auto &h = g[i / Y];
                double inner = core[s].n * h.core[s], rec = wall[1].n * h.recycle;
                double source = inner + rec;
                double pressure =
                    (sealed_inner ? (2. / 3) * input * h.core[s] : inner * temp) + rec * .1;
                rhs[i + s * N] += V{source, 0, 1.5 * pressure, pressure};
                field_work += h.j * source * phi[i];
            }
            budget.energy += sign * volume * field_work;
        }
        return budget;
    }
    Budget totals(const Field &f) {
        project(f);
        Budget a;
        for (int i = 0; i < N; i++) {
            double w = g[i / Y].j * volume;
            a.n[0] += w * f[i].n;
            a.n[1] += w * f[i + N].n;
            a.energy += w * (f[i].h + f[i + N].h + .5 * (f[i + N].n - f[i].n) * phi[i]);
        }
        return a;
    }
};

// SSPRK(3,3). Each source budget uses the same stage weights as the fields.
struct Step {
    Field stage, deriv;
    Step() : stage(2 * N), deriv(2 * N) {}
    void advance(Model &model, Field &f, double dt, Budget &budget) {
        auto a = model.rhs(f, deriv);
        for (int i = 0; i < 2 * N; i++)
            stage[i] = f[i] + deriv[i] * dt;
        auto b = model.rhs(stage, deriv);
        for (int i = 0; i < 2 * N; i++)
            stage[i] = f[i] + (stage[i] - f[i] + deriv[i] * dt) * .25;
        auto c = model.rhs(stage, deriv);
        for (int i = 0; i < 2 * N; i++)
            f[i] += (stage[i] - f[i] + deriv[i] * dt) * (2. / 3);
        budget.add(a, dt / 6);
        budget.add(b, dt / 6);
        budget.add(c, dt * 2 / 3);
    }
};

template <class T> void dump(std::ostream &out, const std::vector<T> &data) {
    out.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(T));
    if (!out)
        throw std::runtime_error("output failure");
}
void snapshot(const Field &f, const Vec &phi, std::ostream &mid) {
    std::vector<float> sample;
    for (int s = 0; s < 2; s++)
        for (int x = 0; x < X; x++)
            for (int y = 0; y < Y; y++) {
                V a = f[at(x, y, 8) + s * N];
                for (double q : {a.n, a.m, a.h, a.p})
                    sample.push_back(float(q));
            }
    for (int x = 0; x < X; x++)
        for (int y = 0; y < Y; y++)
            for (int z = 7; z <= 9; z++)
                sample.push_back(float(phi[at(x, y, z)]));
    dump(mid, sample);
}
void read(std::istream &in, Geo &g, Field &f) {
    in.read(reinterpret_cast<char *>(g.data()), M * sizeof(Geometry));
    in.read(reinterpret_cast<char *>(f.data()), 2 * N * sizeof(V));
    if (!in || in.peek() != EOF)
        throw std::runtime_error("input size");
}
} // namespace gf

#ifndef GF_TEST
int main(int argc, char **argv) {
    using namespace gf;
    const std::string method = argc == 7 ? argv[6] : "";
    if (method != "face" && method != "share" && method != "orbit") {
        std::cerr << "four INPUT SUBSTEPS FRAMES HEAT_LENGTH POWER_MW face|share|orbit\n";
        return 2;
    }
    std::ifstream in(argv[1], std::ios::binary);
    Geo g(M);
    Field f(2 * N);
    read(in, g, f);
    int sub = std::stoi(argv[2]), frames = std::stoi(argv[3]);
    double cap = std::stod(argv[4]), power = std::stod(argv[5]);
    if (sub < 1 || frames < 1 || frames > 1000 ||
        !(cap >= 0 && cap <= 20 && power > 0 && power <= 5))
        return 2;
    Model m(g, cap, power, method != "face", method == "orbit");
    Step step;
    Budget ref = m.totals(f), budget;
    double dt = cs * 2.e-6 / sub;
    auto start = Clock::now();
    std::ofstream mid("plane.f32", std::ios::binary), summary("trace.csv");
    summary << std::setprecision(15)
            << "frame,t_us,wall_s,min_n,min_T,max_T,max_phi,ny_rms,n_e_error,n_i_error,energy_"
               "error,heat_e,heat_i,recycling,exchange_e,exchange_i,absolute_e,absolute_i\n";
    double worst = 0;
    int k = 0;
    try {
        for (; k <= frames * sub; k++) {
            if (k % sub == 0) {
                Budget total = m.totals(f);
                double mn = 1e30, mt = 1e30, ma = 0, pot = 0, rms = 0;
                for (int i = 0; i < 2 * N; i++) {
                    auto v = primitive(f[i]);
                    if (!(v.n > 0 && v.h > 0 && v.p > 0 && std::isfinite(v.n + v.m + v.h + v.p)))
                        throw Stop{i % N, i / N, v};
                    mn = std::min(mn, v.n);
                    mt = std::min({mt, v.h, v.p});
                    ma = std::max({ma, v.h, v.p});
                }
                for (int j = 0; j < M; j++) {
                    double mean = 0;
                    for (int y = 0; y < Y; y++)
                        mean += f[j * Y + y].n / Y;
                    for (int y = 0; y < Y; y++) {
                        double diff = f[j * Y + y].n - mean;
                        rms += diff * diff;
                        pot = std::max(pot, std::abs(m.phi[j * Y + y]));
                    }
                }
                double wall = std::chrono::duration<double>(Clock::now() - start).count();
                summary << k / sub << ',' << 2 * k / sub << ',' << wall << ',' << mn << ',' << mt
                        << ',' << ma << ',' << pot << ',' << std::sqrt(rms / N);
                for (int s = 0; s < 2; s++)
                    summary << ',' << (total.n[s] - ref.n[s] - budget.n[s]) / ref.n[s];
                double de = (total.energy - ref.energy - budget.energy) / ref.energy;
                worst = std::max(worst, std::abs(de));
                summary << ',' << de << ',' << budget.heating[0] << ',' << budget.heating[1] << ','
                        << budget.recycled;
                for (double x : budget.exchange)
                    summary << ',' << x / ref.energy;
                for (double x : budget.absolute)
                    summary << ',' << x / ref.energy;
                summary << std::endl;
                snapshot(f, m.phi, mid);
                if (k / sub % 10 == 0 || k == frames * sub)
                    std::cout << k / sub << " frames, " << wall << " s, min n " << mn << " min T "
                              << mt << " max phi " << pot << " RMS " << std::sqrt(rms / N)
                              << " energy defect " << de << std::endl;
            }
            if (k < frames * sub)
                step.advance(m, f, dt, budget);
        }
    } catch (const Stop &bad) {
        std::cerr << "STOP step=" << k << " t_us=" << 2. * k / sub << " species=" << bad.s
                  << " xyz=" << bad.i / (Z * Y) << ',' << bad.i % Y << ',' << bad.i / Y % Z
                  << " n,u,tp,tt=" << bad.bad.n << ',' << bad.bad.m << ',' << bad.bad.h << ','
                  << bad.bad.p << std::endl;
        std::ofstream fail("failure.bin", std::ios::binary);
        dump(fail, f);
        dump(fail, step.stage);
        return 3;
    }
    std::ofstream last("last.bin", std::ios::binary);
    dump(last, f);
    dump(last, m.phi);
    std::cout << "completed " << frames << " max_energy_error " << worst << std::endl;
}
#endif
