// Continue complete SSPRK3 steps. No hidden state, prescribed potential or replayed source.
#define GF_EVOLVE_LIBRARY
#include "../spatial/evolve.cpp"
#include "../geometric/io.hpp"
#include "../positive/step.hpp"
#include <chrono>

namespace atlas {
using namespace spatial;
using Model = positive::Solver<2, true>;
using Time = std::chrono::steady_clock;
constexpr int sub = 1000;
static_assert(Y == 24 && sizeof(Row<2>) == 4 * sizeof(double));

// Eight conserved cell means at z=8 and the potential at z=7,8,9.
// Average before forming temperatures. No wall, density or sign exclusions here.
double save(std::ostream &out, const Grid<2> &f, const Vec &phi) {
    double power = 0;
    for (int x = 0; x < X; x++)
        for (int z = 0; z < Z; z++) {
            double ring[Y]{}, mean = 0;
            for (int y = 0; y < Y; y++) {
                const int i = 8 * gf::at(x, y, z);
                double data[11]{};
                for (int b = 0; b < 8; b++) {
                    ring[y] += f[i + b][0] / 8;
                    if (z == 8) {
                        for (int s = 0; s < 2; s++)
                            for (int l = 0; l < 4; l++)
                                data[4 * s + l] += f[i + b + s * nodes][l] / 8;
                        for (int u = -1; u <= 1; u++)
                            data[9 + u] += phi[i + b + 8 * Y * u] / 8;
                    }
                }
                mean += ring[y] / Y;
                if (z == 8)
                    out.write(reinterpret_cast<const char *>(data), sizeof(data));
            }
            for (double v : ring)
                power += (v - mean) * (v - mean);
        }
    out.flush();
    if (!out)
        throw std::runtime_error("midplane output");
    return std::sqrt(power / N);
}

std::vector<double> times(const char *path) {
    std::ifstream in(path);
    std::vector<double> t;
    double v;
    while (in >> v) {
        if (!(v > 0 && v < .00132 &&
              (t.empty() || (v - t.back() > 1.98e-6 && v - t.back() < 2.02e-6))))
            throw std::runtime_error("archive clock");
        t.push_back(v);
    }
    if (!in.eof() || t.size() < 2 || t.size() > 659)
        throw std::runtime_error("archive span");
    return t;
}

int solve(const char *initial, const char *metric, const char *clock_path, int budget) {
    const auto start = Time::now();
    const auto t = times(clock_path);
    Geo g(M);
    Grid<2> f(2 * nodes);
    std::ifstream in(initial, std::ios::binary);
    in.read(reinterpret_cast<char *>(g.data()), M * sizeof(Geometry));
    in.read(reinterpret_cast<char *>(f.data()), f.size() * sizeof(Row<2>));
    if (!in || in.peek() != EOF)
        throw std::runtime_error("continuation layout");
    auto detail = spatial::chart(metric, initial);
    Model m(g, &detail);
    m.pressure_split = false;
    Ledger b;
    auto ref = m.totals(f);
    const double scale = ref.thermal + ref.field;
    std::ofstream trace("trace.csv"), cuts("cuts.f64", std::ios::binary);
    trace << std::setprecision(17)
          << "step,time_s,min_n,min_T,faces,corners,active_faces,active_corners,stage_corners,"
             "stage_active,ne_rms,number_e,number_i,particle_e,particle_i,kinetic,field,"
             "energy_error,asymmetry,heat_e,heat_i,injection,loss,source_phi,lost_phi,"
             "moved,exchange,wall_s\n";
    std::cout << std::setprecision(17);
    auto wall = [&]() { return std::chrono::duration<double>(Time::now() - start).count(); };
    int it = 0;
    auto finish = [&](int status) {
        m.report();
        std::cout << "END " << status << " " << it << " " << wall() << std::endl;
        trace.close();
        cuts.close();
        if (!trace || !cuts)
            throw std::runtime_error("output error");
        return status;
    };
    try {
        for (size_t j = 0; j < t.size(); ++j) {
            m.step = it;
            const auto v = m.totals(f);
            const auto flag = screen<2>(f, m.z);
            const double rms = save(cuts, f, m.phi);
            long long corners = 0, active = 0, exchange = 0;
            double moved = 0;
            for (int k = 0; k < 3; k++)
                for (const auto &a : m.accepted[k]) {
                    corners += a.corner.count;
                    active += a.active.count;
                    exchange += a.exchange.count;
                    moved += a.moved * (k == 0 ? 1. / 6 : k == 1 ? 2. / 3 : 1.);
                }
            const double err =
                v.thermal + v.field - scale - b.injection + b.loss - b.source_phi + b.lost_phi;
            trace << it << ',' << t[j] << ',' << flag.n << ',' << flag.t << ',' << flag.faces << ','
                  << flag.corners << ',' << flag.actual_faces << ',' << flag.actual_corners << ','
                  << corners << ',' << active << ',' << rms;
            for (double num : v.n)
                trace << ',' << num;
            for (int s = 0; s < 2; s++)
                trace << ',' << (v.n[s] - ref.n[s] - b.n[s]) / ref.n[s];
            trace << ',' << v.thermal << ',' << v.field << ',' << err / scale << ','
                  << b.asymmetry / scale;
            for (double heat : b.heat)
                trace << ',' << heat * p0;
            for (double value : {b.injection, b.loss, b.source_phi, b.lost_phi, moved})
                trace << ',' << value / scale;
            trace << ',' << exchange << ',' << wall() << std::endl;
            if (!trace)
                throw std::runtime_error("trace");
            if (j == 0) {
                dump("origin.f64", m.phi);
                if (!budget)
                    return finish(0); // inspect-only preflight
            }
            if (j + 1 == t.size())
                break;
            const double dt = cs * (t[j + 1] - t[j]) / sub;
            for (int i = 0; i < sub; i++, it++) {
                m.step = it;
                if (i % 10 == 0 && wall() >= budget) {
                    dump("timeout.f64", f);
                    return finish(4);
                }
                m.advance(f, dt, b);
            }
        }
        dump("final.f64", f);
        dump("potential.f64", m.phi);
        return finish(0);
    } catch (const Stop &err) {
        std::cout << "STOP " << it << " " << m.phase << " " << err.reason << " " << err.s << " "
                  << err.node << " " << err.v.n << " " << err.v.m << " " << err.v.h << " "
                  << err.v.p << std::endl;
        dump("failure.f64", m.failure(f));
        return finish(3);
    }
}
} // namespace atlas

int main(int argc, char **argv) {
    if (argc != 5)
        return 2;
    const int limit = std::stoi(argv[4]);
    if (limit < 0 || limit > 87500)
        return 2;
    return atlas::solve(argv[1], argv[2], argv[3], limit);
}
