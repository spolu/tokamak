// Diagnostic only. No time evolution or reference fields. Decompose the
// instantaneous electron cell-mean density rate of the frozen nodal solver.
#include "io.hpp"
#include <array>
#include <string>
using namespace spatial;
enum Term {
    Advection,
    Fluctuating,
    Product,
    Parallel,
    Magnetic,
    Penalty,
    Inner,
    Outer,
    Sheath,
    Terms
};
const std::string label[Terms] = {"zonal_flow", "perturbed_flow", "product",
                                  "streaming",  "magnetic",       "penalty",
                                  "inner",      "outer",          "sheath"};
using Contributions = std::array<double, Terms>;
using GridTerms = std::vector<Contributions>;
using Solver = DG<3>;
struct Readout {
    const Geo &geom;
    Solver model;
    const Grid<3> &state;
    GridTerms sum;
    Vec den, mean, flow;
    explicit Readout(const Geo &g, const Grid<3> &p)
        : geom(g), model(g), state(p), sum(N), den(N), mean(8 * M), flow(8 * M) {
        model.rhs(state);
        for (int i = 0; i < nodes; i++) {
            mean[i / (Y * 8) * 8 + i % 8] += p[i][0] / Y;
            den[i / 8] += p[i][0] / 8;
        }
    }
    void boundary(int k, int cell, int side) {
        const auto &h0 = geom[cell / Y];
        int bit = 1 << k;
        for (int j = 0; j < 4; j++) {
            int a = line(cell, k, j) + (side > 0 ? bit : 0);
            auto v = ladder::low(model.z[a]);
            double loss = 0;
            if (k == 0) {
                loss = std::max(0., -side * h0.curv[0]) * 2 * (state[a][2] - state[a][3]) +
                       std::max(0., -side * h0.gb[0]) * state[a][3];
            } else {
                double wall = trace(model.phi, a, a ^ bit);
                double cutoff = std::sqrt(2 * std::max({0., model.phi[a] - wall, model.phi[a]}));
                loss = h0.line * velocity(0) * v.n * tail(side * v.m, v.h, cutoff).m;
            }
            sum[cell][k == 2 ? Sheath : side < 0 ? Inner : Outer] -= loss / (4 * h0.j * h[k]);
        }
    }
    void axis(int k) {
        std::fill(flow.begin(), flow.end(), 0.);
        for (int i = 0; i < nodes; i++)
            flow[i / (Y * 8) * 8 + i % 8] += model.drift[i].ex[k] / Y;
        GridTerms parts(nodes);
        Vec speeds(nodes);
        for (int i = 0; i < nodes; i++) {
            auto &a = parts[i];
            const auto &g = geom[i / (Y * 8)];
            const auto &u = state[i];
            int ix = i / (Y * 8) * 8 + i % 8;
            double v0 = flow[ix], n0 = mean[ix], dv = model.drift[i].ex[k] - v0;
            speeds[i] = penalty(ladder::low(model.z[i]), model.drift[i].ex[k],
                                k == 2 ? velocity(0) * g.line : 0., -g.curv[k], -g.gb[k]);
            a[Advection] = v0 * u[0];
            a[Fluctuating] = dv * n0;
            a[Product] = dv * (u[0] - n0);
            a[Parallel] = k == 2 ? velocity(0) * g.line * u[1] : 0.;
            a[Magnetic] = -g.curv[k] * 2 * (u[2] - u[3]) - g.gb[k] * u[3];
        }
        const int bit = 1 << k;
        for (auto e : model.edges[k])
            for (int j = 0; j < 4; j++) {
                int a = line(e.left, k, j) + bit, b = line(e.right, k, j);
                double speed = std::max({speeds[a], speeds[a - bit], speeds[b], speeds[b + bit]});
                for (int t = 0; t <= Penalty; t++) {
                    double ff;
                    if (t == Penalty) {
                        double jump = near_weight * (state[b][0] - state[a][0]) +
                                      far_weight * (state[b + bit][0] - state[a - bit][0]);
                        ff = -speed * jump;
                    } else
                        ff = near_weight * (parts[a][t] + parts[b][t]) +
                             far_weight * (parts[a - bit][t] + parts[b + bit][t]);
                    double f = ff * e.fraction / (8 * h[k]);
                    sum[e.left][t] -= f / geom[e.left / Y].j;
                    sum[e.right][t] += f / geom[e.right / Y].j;
                }
            }
        if (k != 1)
            for (int y = 0; y < Y; y++) {
                if (k == 0)
                    for (int z = 0; z < Z; z++) {
                        boundary(k, at(0, y, z), -1);
                        boundary(k, at(X - 1, y, z), 1);
                    }
                if (k == 2)
                    for (int x = LCFS; x < X; x++) {
                        boundary(k, at(x, y, 0), -1);
                        boundary(k, at(x, y, Z - 1), 1);
                    }
            }
    }
    void report(int k, int axis) {
        double norm = 0., full = 0., discrepancy = 0., directnorm = 0.;
        Contributions power = {}, quadrature = {};
        for (int m = 0; m < M; m++) {
            C target = 0., actual = 0., check = 0.;
            std::array<C, Terms> terms{};
            for (int j = 0; j < Y; j++) {
                int cell = m * Y + j;
                C wave = std::polar(1. / Y, -2 * PI * k * j / Y);
                target += wave * (den[cell] - den[m * Y]);
                for (int t = 0; t < Terms; t++)
                    terms[t] += wave * (sum[cell][t] - sum[m * Y][t]);
                for (int i = 0; i < 8; i++)
                    actual +=
                        wave * ((model.rate[8 * cell + i][0] - model.rate[8 * m * Y + i][0]) / 8.);
            }
            norm += std::norm(target);
            full += (std::conj(target) * actual).real();
            for (int t = 0; t < Terms; t++) {
                power[t] += (std::conj(target) * terms[t]).real();
                quadrature[t] += (std::conj(target) * terms[t]).imag();
                check += terms[t];
            }
            directnorm += std::norm(actual);
            discrepancy += std::norm(check - actual);
        }
        if (!(norm > 0))
            throw std::runtime_error("zero reference");
        double scale = cs * 1.e-6 / norm;
        if (axis == 3) {
            if (!(discrepancy < 1.e-14 * directnorm))
                throw std::runtime_error("incomplete decomposition");
            std::cout << k << ",all,total," << full * scale << ",," << std::sqrt(2 * norm / M)
                      << "," << std::sqrt(discrepancy / directnorm) << "\n";
        } else
            for (int t = 0; t < Terms; t++) {
                if (power[t] == 0. && quadrature[t] == 0.)
                    continue;
                std::cout << k << "," << "xyz"[axis] << "," << label[t] << "," << power[t] * scale
                          << "," << quadrature[t] * scale << "," << std::sqrt(2 * norm / M)
                          << ",\n";
            }
    }
    void analyse(int argc, char **argv) {
        GridTerms total(N);
        for (int k = 0; k < 3; k++) {
            std::fill(sum.begin(), sum.end(), Contributions{});
            axis(k);
            for (int i = 2; i < argc; i++)
                report(std::stoi(argv[i]), k);
            for (int c = 0; c < N; c++)
                for (int t = 0; t < Terms; t++)
                    total[c][t] += sum[c][t];
        }
        sum = total;
        for (int i = 2; i < argc; i++)
            report(std::stoi(argv[i]), 3);
    }
};
int main(int argc, char **argv) {
    if (argc < 3)
        return 2;
    Geo g(M);
    Grid<3> packet(2 * nodes);
    read_packet(argv[1], g, packet);
    std::cout << std::setprecision(17)
              << "k,axis,component,rate_per_us,phase_rate_rad_per_us,initial,relative_check\n";
    Readout(g, packet).analyse(argc, argv);
}
