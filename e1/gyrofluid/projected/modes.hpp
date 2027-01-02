#pragma once
#include "../slope/odd.hpp"
#include "overlap.hpp"

namespace projected {
using namespace spatial;
using Model = odd::Model;
using Complex = gf::C;
using Row = std::array<Complex, odd::cols>;
using Matrix = std::array<Complex, 16 * 16>;
static_assert(sizeof(Complex) == 2 * sizeof(double) && sizeof(Row) == odd::cols * sizeof(Complex));
// Tensor parity masks in the native diagnostic order.
constexpr int mask[] = {0, 1, 2, 4, 3, 5, 6, 7};
inline double parity(int bits, int node) {
    double sign = 1;
    for (int bit : {1, 2, 4})
        if ((bit & bits) && !(node & bit))
            sign = -sign;
    return sign;
}
inline Complex phase(int y) { return std::polar(std::sqrt(2.) / Y, -2 * gf::PI * 11 * y / Y); }

template <class T> void dump(const char *file, const std::vector<T> &data) {
    std::ofstream out(file, std::ios::binary);
    out.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(T));
    out.close();
    if (!out)
        throw std::runtime_error("mode output");
}

// A second view of the same accepted nodal budget. Keep all eight tests
// (x,z and xz as well as mean and the four odd tests), without a time series
// of full nodal stages. This callback runs at bin boundaries, not per stage.
inline std::vector<Row> polynomial(11 * 2 * Z * 8);
inline void snapshot(const odd::Block &v, int bin) {
    for (int ring = 0; ring < 2 * Z; ++ring)
        for (int y = 1; y < Y; ++y) {
            auto ph = phase(y) / 8.;
            int a = ring * 8 * Y;
            for (int j = 0; j < odd::cols; ++j) {
                double values[8];
                for (int i = 0; i < 8; ++i)
                    values[i] = v[a + i + 8 * y][j] - v[a + i][j];
                for (int bit : {1, 2, 4})
                    for (int i = 0; i < 8; ++i)
                        if (!(i & bit)) {
                            double u = values[i], w = values[i + bit];
                            values[i] = u + w;
                            values[i + bit] = w - u;
                        }
                for (int k = 0; k < 8; ++k)
                    polynomial[(bin * 2 * Z + ring) * 8 + k][j] += ph * values[mask[k]];
            }
        }
}

// Columns are the input density channels; rows are the slope or mean rate
// channels. At fixed x,z multiply by the actual mean velocity *before* the
// y derivative. Products of Walsh modes multiply by XOR of their bit masks.
struct Coupling {
    std::vector<Matrix> pending = std::vector<Matrix>(Z), saved = std::vector<Matrix>(11 * Z);
    int calls = 0;
    void record(const Model &m, const Model::State &f) {
        if (calls != 3 * m.step + m.phase - 1)
            throw std::runtime_error("coupling order");
        const double theta = 2 * gf::PI * 11 / Y;
        const Complex diag[] = {{0., -std::sin(theta) / dy}, {0., 3 * std::sin(theta) / dy}};
        double cross = rt3 * (1 - std::cos(theta)) / dy;
        for (int z = 0; z < Z; ++z) {
            // v[0] multiplies the same channel, v[1] exchanges channels.
            double v[2][8]{};
            Complex n[2][8]{};
            for (int x = 0; x < 2; ++x)
                for (int node = 0; node < 8; ++node) {
                    int i = (x * Z + z) * Y * 8 + node;
                    double speed = 0;
                    Complex density{};
                    for (int y = 0; y < Y; ++y) {
                        speed += m.drift[i + 8 * y].ex[1] / Y;
                        density += phase(y) * (f[i + 8 * y][0] - f[i][0]);
                    }
                    speed /= m.point(i).j;
                    for (int bits = 0; bits < 8; ++bits) {
                        double t = parity(bits, node) / 8;
                        for (int ch = 0; ch < 2; ++ch) {
                            double coeff = (ch && x) ? -t : t;
                            v[ch][bits] += .5 * coeff * speed;
                            n[ch][bits] += coeff * density / std::sqrt(2.);
                        }
                    }
                }
            for (int out = 0; out < 16; ++out)
                for (int in = 0; in < 16; ++in) {
                    int a = mask[out % 8], b = mask[in % 8], p = (a & 2) != 0;
                    auto &vel = v[(out / 8) ^ (in / 8)];
                    auto rate = (diag[p] * vel[a ^ b] + (p ? cross : -cross) * vel[a ^ b ^ 2]) *
                                n[in / 8][b];
                    int slot = 16 * out + in;
                    if (!calls)
                        saved[z][slot] = rate;
                    pending[z][slot] += (m.phase == 3 ? 4. : 1.) * rate;
                }
        }
        ++calls;
    }
    void commit(int step, double dt) {
        if (calls != 3 * (step + 1))
            throw std::runtime_error("coupling commit");
        int base = (1 + step / (odd::bank.steps / 10)) * Z;
        for (int z = 0; z < Z; ++z)
            for (int j = 0; j < 256; ++j) {
                saved[base + z][j] += pending[z][j] * (dt / 6);
                pending[z][j] = 0;
            }
    }
};
inline Coupling coupling;
inline void map(Model &m, char scheme) {
    if (scheme == 'N')
        twist::configure(m, 'N');
    else if (scheme == 'P')
        m.potential.set_lower(lower);
    else
        throw std::runtime_error("unknown field connection");
}
inline void probe(Model &m, char scheme) {
    odd::configure(m, 'N');
    m.transfer_rate = nullptr; // Retain only the work audit.
    map(m, scheme);
}
inline void measured(Model &m, char scheme) {
    odd::configure(m, 'N'); // Bookkeeping only. All slope edits disabled.
    map(m, scheme);
    odd::bank.snapshot = snapshot;
    m.transfer_rate = [](Model &op, const Model::State &f, Ledger &b, const Loss &core) {
        odd::bank.record(op, f, b, core);
        coupling.record(op, f);
    };
}
inline void accepted(int step, double dt) {
    odd::accepted(step, dt);
    coupling.commit(step, dt);
}
inline void write() {
    odd::bank.write();
    dump("polynomial.f64", polynomial);
    dump("coupling.f64", coupling.saved);
    std::cout << "COUPLING " << coupling.calls << '\n';
}
} // namespace projected
