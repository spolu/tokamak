#pragma once
#include "../projected/modes.hpp"

namespace mixing {
using namespace spatial;
using Model = projected::Model;
using Complex = projected::Complex;
constexpr int ring = Y * Z * 8;
enum Product { Local, Uniform, Background, Maximum, Actual, Count };
using Values = std::array<double, Count>;
using Flux = std::array<Complex, Count>;
using Line = std::array<double, Y>;
using Action = std::array<double, Count * 4>;
using Powers = std::array<double, 3 * odd::cols + 1>;
static_assert(Y == 24 && sizeof(Flux) == 10 * sizeof(double));

inline double mean(const Line &a) {
    // Preserve constant inputs bit for bit even in the cold controls.
    double d = 0;
    for (double v : a)
        d += v - a[0];
    return a[0] + d / Y;
}
struct Split {
    double speed, jump, ceiling;
    Split(const Line &s, const Line &d)
        : speed(mean(s)), jump(mean(d)), ceiling(*std::max_element(s.begin(), s.end())) {}
    Values products(double s, double d, char rule) const {
        double local = s * d, bg = (s - speed) * jump;
        double actual = rule == 'M' ? ceiling * d : rule == 'X' ? local - bg : local;
        return {local, speed * d, bg, ceiling * d, actual};
    }
};
inline int width(char rule) {
    switch (rule) {
    case 'N':
    case 'P':
        return 0;
    case 'X':
        return 1;
    case 'M':
        return 4;
    default:
        throw std::runtime_error("unknown mixing arm");
    }
}
inline double jump(const Model::State &u, int a, int l) {
    const int c = a - 1 + ring;
    return near_weight * (u[a][l] - u[c][l]) + far_weight * (u[a - 1][l] - u[c + 1][l]);
}
inline const std::array<Complex, Y> phase = []() {
    std::array<Complex, Y> p{};
    for (int y = 0; y < Y; ++y)
        p[y] = projected::phase(y);
    return p;
}();

struct Sample {
    std::array<Flux, 4 * Z> flux{};
    Action action{};
    Powers powers{};
    void add(const Sample &v, double weight) {
        for (int i = 0; i < 4 * Z; ++i)
            for (int j = 0; j < Count; ++j)
                flux[i][j] += weight * v.flux[i][j];
        for (size_t i = 0; i < action.size(); ++i)
            action[i] += weight * v.action[i];
        for (size_t i = 0; i < powers.size(); ++i)
            powers[i] += weight * v.powers[i];
    }
};

struct Book {
    char rule = 0;
    bool measured = false;
    int calls = 0, steps = 0;
    long long sites = 0, opposing = 0, weaker = 0;
    double excess = 0, zone_error = 0, local_ratio = 0;
    Sample stage{}, pending{};
    std::array<Sample, 11> saved{};

    void prepare(Model &m, const Model::State &f) {
        if (calls != 3 * m.step + m.phase - 1 || m.jump_width != width(rule))
            throw std::runtime_error("mixing order");
        const auto &v = m.faces[0];
        if (measured)
            stage = {};
        for (int z = 0; z < Z; ++z)
            for (int j = 0; j < 4; ++j) {
                // Right Gauss point of x0; x1 starts one radial ring away.
                int base = z * 8 * Y + 2 * j + 1;
                Line s{}, d{};
                for (int y = 0; y < Y; ++y) {
                    int a = base + 8 * y, c = a - 1 + ring;
                    s[y] = std::max({v[a].wave, v[a - 1].wave, v[c].wave, v[c + 1].wave});
                    d[y] = jump(f, a, 0);
                    if (!(s[y] >= 0 && std::isfinite(s[y]) && std::isfinite(d[y])))
                        throw std::runtime_error("invalid face");
                }
                Split split(s, d);
                Values sums{}, all{}, nonzero{};
                const auto first = split.products(s[0], d[0], rule);
                auto &modes = stage.flux[4 * z + j];
                Complex wave{};
                for (int y = 0; y < Y; ++y) {
                    int a = base + 8 * y;
                    const auto products = split.products(s[y], d[y], rule);
                    if (m.jump_width) {
                        m.electron_jump[a][0] = products[Actual];
                        for (int l = 1; l < m.jump_width; ++l)
                            m.electron_jump[a][l] = split.ceiling * jump(f, a, l);
                    }
                    if (!measured)
                        continue;
                    ++sites;
                    const double test = d[y] * products[Actual], baseline = d[y] * products[Local];
                    opposing += test < 0;
                    weaker += test < baseline;
                    local_ratio =
                        std::max(local_ratio, split.ceiling > 0 ? s[y] / split.ceiling : 0.);
                    wave += phase[y] * (d[y] - d[0]);
                    for (int k = 0; k < Count; ++k) {
                        sums[k] += products[k] / Y;
                        all[k] += products[k] * d[y] / Y;
                        nonzero[k] += (products[k] - first[k]) * (d[y] - split.jump) / Y;
                        modes[k] += phase[y] * (products[k] - first[k]);
                    }
                }
                if (!measured)
                    continue;
                const double scale = 1 + std::abs(all[Local]) + std::abs(all[Maximum]);
                excess = std::max({excess, -all[Actual] / scale,
                                   -nonzero[Actual] / scale * (rule == 'X' || rule == 'M')});
                if (rule == 'X')
                    zone_error = std::max(zone_error, std::abs(sums[Actual] - sums[Local]) /
                                                          (1 + std::abs(sums[Local])));
                if (!(excess < 1.e-12 && zone_error < 1.e-12))
                    throw std::runtime_error("face identity");
                for (int k = 0; k < Count; ++k) {
                    auto *r = stage.action.data() + 4 * k;
                    r[0] -= 2 / dx * (std::conj(wave) * modes[k]).real();
                    r[1] -= 2 / dx * split.jump * sums[k];
                    r[2] -= 2 / dx * all[k];
                    r[3] -= 2 / dx * nonzero[k];
                }
            }
        ++calls;
    }

    // Test the instantaneous RHS against the same stage, not a bin midpoint.
    // First row: J-weighted k11 power on both rings, summed over Gauss nodes.
    // Next two rows: unweighted A and B powers. Last entry: skew transfer A to B.
    void record(const Model &m, const Model::State &f) {
        if (calls != 3 * steps + m.phase)
            throw std::runtime_error("unsampled stage");
        for (int z = 0; z < Z; ++z) {
            Complex n[16]{}, A{}, B{};
            double shear = 0;
            for (int l = 0; l < 16; ++l) {
                const int i = (l / 8) * ring + z * Y * 8 + l % 8;
                const double sign = l < 8 ? 1. : -1.;
                for (int y = 0; y < Y; ++y) {
                    n[l] += phase[y] * (f[i + 8 * y][0] - f[i][0]);
                    shear += sign * m.drift[i + 8 * y].ex[1] / (16 * Y * m.point(i).j);
                }
                A += projected::parity(1, l) * n[l] / (8 * std::sqrt(2.));
                B += sign * projected::parity(3, l) * n[l] / (8 * std::sqrt(2.));
            }
            stage.powers.back() +=
                2 * rt3 * (1 - std::cos(2 * PI * 11 / Y)) / dy * shear * (std::conj(B) * A).real();
            for (int l = 0; l < 16; ++l) {
                const int i = (l / 8) * ring + z * Y * 8 + l % 8;
                const double sign = l < 8 ? 1. : -1.;
                for (int y = 1; y < Y; ++y) {
                    const double u = 2 * m.point(i).j * (std::conj(n[l]) * phase[y]).real();
                    const double a = projected::parity(1, l) * (std::conj(A) * phase[y]).real() /
                                     (4 * std::sqrt(2.));
                    const double b = sign * projected::parity(3, l) *
                                     (std::conj(B) * phase[y]).real() / (4 * std::sqrt(2.));
                    for (int k = 0; k < odd::cols; ++k) {
                        const double r = odd::bank.rhs[i + 8 * y][k] - odd::bank.rhs[i][k];
                        stage.powers[k] += u * r;
                        stage.powers[odd::cols + k] += a * r;
                        stage.powers[2 * odd::cols + k] += b * r;
                    }
                }
            }
        }
        if (calls == 1)
            saved[0] = stage;
        pending.add(stage, m.phase == 3 ? 4. : 1.);
    }
    void commit(int step, double dt) {
        if (step != steps || calls != 3 * (step + 1) || !(dt > 0))
            throw std::runtime_error("mixing commit");
        saved[1 + step / (odd::bank.steps / 10)].add(pending, dt / 6);
        ++steps;
        pending = {};
    }
    void write() {
        std::vector<Flux> flux;
        std::vector<Action> actions;
        std::vector<Powers> powers;
        for (const auto &b : saved) {
            flux.insert(flux.end(), b.flux.begin(), b.flux.end());
            actions.push_back(b.action);
            powers.push_back(b.powers);
        }
        projected::dump("mix.f64", flux);
        projected::dump("action.f64", actions);
        projected::dump("powers.f64", powers);
        std::cout << "MIX " << calls << ' ' << steps << ' ' << sites << ' ' << opposing << ' '
                  << weaker << ' ' << excess << ' ' << zone_error << ' ' << local_ratio << '\n';
    }
};
inline Book book;
inline void configure(Model &m, char arm, bool measured) {
    m.jump_width = width(arm);
    if (m.jump_width)
        m.electron_jump.resize(ring);
    book.rule = arm;
    book.measured = measured;
    projected::probe(m, arm == 'N' ? 'N' : 'P');
    m.prepare_jump = [](Model &op, const Model::State &f) { book.prepare(op, f); };
    if (measured) {
        odd::bank.snapshot = projected::snapshot;
        m.transfer_rate = [](Model &op, const Model::State &f, Ledger &b, const Loss &core) {
            odd::bank.record(op, f, b, core);
            projected::coupling.record(op, f);
            book.record(op, f);
        };
    }
}
inline void probe(Model &m, char arm) { configure(m, arm, false); }
inline void measured(Model &m, char arm) { configure(m, arm, true); }
inline void accepted(int step, double dt) {
    projected::accepted(step, dt);
    book.commit(step, dt);
}
} // namespace mixing
