#include "system.hpp"
using namespace ladder;

template <int D> int run(Geo &g, const Grid<3> &packet, int sub, int frames, double interval) {
    System<D> m(g);
    Grid<D> f(2 * N);
    for (int i = 0; i < 2 * N; ++i)
        f[i] = lift<D>(packet[i]);
    std::ofstream trace("trace.csv"), fields("fields.f64", std::ios::binary);
    trace << std::setprecision(17)
          << "frame,step,elapsed_us,min_n,min_T,number_e,number_i,energy,heat_e,heat_i,"
             "abs_exchange_e,abs_exchange_i,bad_gram_e,bad_gram_i,signed_exchange_e,"
             "signed_exchange_i,recycled,injected,lost,charge_work,delta_energy\n";
    const double dt = cs * interval / sub;
    int it = 0;
    Budget budget;
    try {
        auto ref = m.totals(f);
        for (; it <= frames * sub; ++it) {
            if (it % sub == 0) {
                auto total = m.totals(f);
                double mn = 1e30, mt = 1e30;
                int bad[2] = {};
                for (int i = 0; i < 2 * N; ++i) {
                    const auto &z = m.primitive_rows[i];
                    mn = std::min(mn, z[0]);
                    mt = std::min({mt, z[2], z[3]});
                    if constexpr (D > 2)
                        bad[i / N] += !admissible<D>(z);
                }
                trace << it / sub << ',' << it << ',' << (it * dt / cs) * 1.e6 << ',' << mn << ','
                      << mt;
                for (int s = 0; s < 2; ++s)
                    trace << ',' << (total.n[s] - ref.n[s] - budget.n[s]) / ref.n[s];
                trace << ',' << (total.energy - ref.energy - budget.energy) / ref.energy;
                for (double value : budget.heating)
                    trace << ',' << value;
                for (double value : budget.absolute)
                    trace << ',' << value / ref.energy;
                trace << ',' << bad[0] << ',' << bad[1];
                for (double value : budget.exchange)
                    trace << ',' << value / ref.energy;
                trace << ',' << budget.recycled / ref.n[1];
                if constexpr (D > 2)
                    trace << ',' << m.cumulative.injection / ref.energy << ','
                          << m.cumulative.losses / ref.energy << ','
                          << m.cumulative.charge_work / ref.energy;
                else
                    trace << ",,,";
                trace << ',' << (total.energy - ref.energy) / ref.energy << std::endl;
                dump(fields, f);
                dump(fields, m.field.phi);
                fields.flush();
                if (!fields || !trace)
                    throw std::runtime_error("output failure");
                std::cout << "frame " << it / sub << " min n,T " << mn << ' ' << mt << " gram "
                          << bad[0] << ' ' << bad[1] << std::endl;
                if constexpr (D >= 4)
                    if (it == 0 && bad[0] + bad[1])
                        return 4;
            }
            if (it < frames * sub)
                m.advance(f, dt, budget);
        }
    } catch (const Stop &bad) {
        std::cerr << std::setprecision(17) << "STOP step=" << it << " stage=" << m.phase
                  << " species=" << bad.s << " xyz=" << bad.i / (Z * Y) << ',' << bad.i % Y << ','
                  << bad.i / Y % Z << " n,u,tp,tt=" << bad.bad.n << ',' << bad.bad.m << ','
                  << bad.bad.h << ',' << bad.bad.p << '\n';
        std::ofstream out("failure.f64", std::ios::binary);
        dump(out, f);
        if (m.phase == 2 || m.phase == 3)
            dump(out, m.stage);
        return 3;
    }
    std::cout << "complete " << frames * sub << " steps\n";
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 6)
        return 2;
    std::ifstream in(argv[1], std::ios::binary);
    Geo g(M);
    Grid<3> f(2 * N);
    in.read(reinterpret_cast<char *>(g.data()), M * sizeof(Geometry));
    in.read(reinterpret_cast<char *>(f.data()), 2 * N * sizeof(Row<3>));
    int order = std::stoi(argv[2]), sub = std::stoi(argv[3]), frames = std::stoi(argv[4]);
    double interval = std::stod(argv[5]);
    if (!in || in.peek() != EOF || (sub != 250 && sub != 500) || (frames != 1 && frames != 8) ||
        !(interval > 1.98e-6 && interval < 2.02e-6) || (frames == 8 && interval != 2e-6))
        return 2;
    switch (order) {
    case 4:
        return run<2>(g, f, sub, frames, interval);
    case 6:
        return run<3>(g, f, sub, frames, interval);
    case 9:
        return run<4>(g, f, sub, frames, interval);
    case 12:
        return run<5>(g, f, sub, frames, interval);
    default:
        return 2;
    }
}
