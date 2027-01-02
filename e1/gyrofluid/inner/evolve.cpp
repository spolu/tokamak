// Four moments on both species; first interval and archived continuations use
// exactly the same autonomous step. No field, target or stochastic seed input.
#define GF_EVOLVE_LIBRARY
#include "../spatial/evolve.cpp"
#include "../geometric/io.hpp"
#include "../atlas/cut.hpp"
#include "step.hpp"
#include <chrono>

namespace inner {
using Time = std::chrono::steady_clock;
static_assert(Y == 24 && sizeof(Row<2>) == 4 * sizeof(double));
std::vector<double> times(const char *path, bool probe, bool compact = false) {
    std::ifstream in(path);
    std::vector<double> t;
    double v;
    while (in >> v) {
        if (!(v >= 0 && v < .000033 &&
              (t.empty() || (v - t.back() > 1.98e-6 && v - t.back() < 2.02e-6))))
            throw std::runtime_error("clock");
        t.push_back(v);
    }
    if (!in.eof() || (probe ? t.size() != (compact ? 3u : 4u) || t.front() != 0
                            : (t.size() != 17 && t.size() != 13 && t.size() != 11)))
        throw std::runtime_error("span");
    return t;
}

template <class T> void append(std::ostream &o, const T *data, int count) {
    o.write(reinterpret_cast<const char *>(data), sizeof(T) * count);
    if (!o)
        throw std::runtime_error("snapshot");
}

void save_density(std::ostream &o, const Grid<2> &f) {
    Vec n(N);
    for (int c = 0; c < N; c++)
        for (int l = 0; l < 8; l++)
            n[c] += f[8 * c + l][0] / 8;
    append(o, n.data(), N);
}

int solve(const char *initial, const char *metric, const char *clock_path, bool vertices, int sub,
          int budget, bool buffered = false, bool probe = false,
          void (*connect)(DG<2, true> &, char) = nullptr, char arm = 0,
          void (*accepted)(int, double) = nullptr) {
    const auto start = Time::now();
    // Short connection probes record every field. The longer autonomous
    // comparison retains the original full-state handoff and endpoint instead.
    const bool compact = connect && probe;
    auto t = times(clock_path, probe, compact);
    if (accepted) {
        if (probe || !connect || t.size() != 13)
            throw std::runtime_error("invalid single interval");
        t.resize(2);
    }
    Geo g(M);
    Grid<3> packet(2 * nodes);
    read_packet(initial, g, packet);
    auto f = input<2>(packet);
    auto detail = spatial::chart(metric, initial);
    Model m(g, &detail, vertices, buffered);
    m.pressure_split = false;
    std::ofstream fields, quarters;
    if (connect) {
        if (!vertices || !buffered)
            throw std::runtime_error("invalid connection trial");
        connect(m, arm);
    }
    if (compact) {
        fields.open("fields.f64", std::ios::binary);
        quarters.open("quarters.f64", std::ios::binary);
    }
    Ledger b;
    auto ref = m.totals(f);
    const double scale = ref.thermal + ref.field;
    std::ofstream trace("trace.csv"), spec("modes.csv"), cuts("cuts.f64", std::ios::binary),
        density("density.f64", std::ios::binary), edge("edge.f64", std::ios::binary);
    trace << std::setprecision(17)
          << "step,time_s,min_n,min_T,faces,corners,active_faces,active_corners,"
             "stage_corners,"
             "stage_active,ne_rms,number_e,number_i,particle_e,particle_i,"
             "kinetic,field,"
             "energy_error,asymmetry,heat_e,heat_i,injection,loss,source_phi,"
             "lost_phi,"
             "moved,exchange,wall_s,touched,shared,energy,joint,gauss_bad,mass_"
             "rel,energy_rel\n";
    spec << std::setprecision(17) << "step,k,ne,ne_y,phi_y\n";
    std::cout << std::setprecision(17);
    auto wall = [&]() { return std::chrono::duration<double>(Time::now() - start).count(); };
    int it = 0;
    auto finish = [&](int status) {
        m.report();
        std::cout << "END " << status << " " << it << " " << wall() << std::endl;
        for (auto *o : {&trace, &spec, &cuts, &density, &edge}) {
            o->close();
            if (!*o)
                throw std::runtime_error("output error");
        }
        if (compact) {
            fields.close();
            quarters.close();
            if (!fields || !quarters)
                throw std::runtime_error("probe output error");
        }
        return status;
    };
    try {
        for (size_t j = 0; j < t.size(); ++j) {
            m.step = it;
            auto v = m.totals(f);
            const auto flag = screen<2>(f, m.z);
            double rms = atlas::save(cuts, f, m.phi);
            spectrum<2>(spec, it, f, m.phi);
            save_density(density, f);
            if (compact && j) {
                append(fields, m.charge.data(), nodes);
                append(fields, m.phi.data(), nodes);
            }
            for (int s = 0; s < 2; s++)
                append(edge, f.data() + s * nodes, Model::cells * 8);
            append(edge, m.phi.data(), Model::cells * 8);
            long long corners = 0, active = 0, exchange = 0;
            double moved = 0, mass = 0, energy = 0;
            Stats tally;
            for (int k = 0; k < 3; k++) {
                double w = k == 0 ? 1. / 6 : k == 1 ? 2. / 3 : 1.;
                tally.add(m.done[k]);
                mass += w * m.done[k].moved.n;
                energy += w * m.done[k].moved.h;
                for (const auto &a : m.accepted[k]) {
                    corners += a.corner.count;
                    active += a.active.count;
                    exchange += a.exchange.count;
                    moved += w * a.moved;
                }
            }
            double err =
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
            trace << ',' << exchange << ',' << wall() << ',' << tally.touched << ','
                  << tally.density << ',' << tally.energy << ',' << tally.joint << ',' << tally.bad
                  << ',' << mass / (ref.n[0] + ref.n[1]) << ',' << energy / scale << std::endl;
            if (!trace || !spec)
                throw std::runtime_error("save error");
            if (!it) {
                if (flag.corners || flag.faces || flag.actual_corners || flag.actual_faces)
                    throw std::runtime_error("initial screen");
                dump("origin.f64", m.phi);
                if (!budget) {
                    if (accepted) {
                        m.phase = 1;
                        m.rhs(f); // diagnostic at origin, no update
                        m.phase = 0;
                    }
                    return finish(0);
                }
            }
            if (!compact && j == 1)
                dump("handoff.f64", f);
            if (j + 1 == t.size())
                break;
            double dt = cs * (t[j + 1] - t[j]) / sub;
            for (int i = 0; i < sub; i++, it++) {
                m.step = it;
                if (i % 10 == 0 && wall() >= budget) {
                    dump("timeout.f64", f);
                    return finish(4);
                }
                if (compact && i && i % (sub / 4) == 0)
                    save_density(quarters, f);
                if (i && i % (sub / 20) == 0) {
                    m.field(f);
                    spectrum<2>(spec, it, f, m.phi);
                }
                m.advance(f, dt, b);
                if (accepted)
                    accepted(it, dt);
            }
        }
        if (!compact) {
            dump("final.f64", f);
            dump("potential.f64", m.phi);
        }
        return finish(0);
    } catch (const Stop &err) {
        std::cout << "STOP " << it << " " << m.phase << " " << err.reason << " " << err.s << " "
                  << err.node << " " << err.v.n << " " << err.v.m << " " << err.v.h << " "
                  << err.v.p << std::endl;
        dump("failure.f64", m.failure(f));
        return finish(3);
    }
}
} // namespace inner

#ifndef GF_INNER_LIBRARY
int main(int argc, char **argv) {
    if (argc != 7)
        return 2;
    std::string scheme = argv[4];
    int sub = std::stoi(argv[5]), limit = std::stoi(argv[6]);
    if ((scheme != "V" && scheme != "G") || (sub != 1000 && !(scheme == "V" && sub == 2000)) ||
        limit < 0 || limit > 9000)
        return 2;
    return inner::solve(argv[1], argv[2], argv[3], scheme == "V", sub, limit);
}
#endif
