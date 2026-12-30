// Small seeded controls, never used for scoring a cold trajectory.
#define GF_TEST
#include "four.cpp"
using namespace gf;
namespace {
constexpr int native_y = 24;
void load(const char *path, Geo &g, Field &state, int k, double eps, bool flow) {
    Field packet(2 * M * native_y);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char *>(g.data()), M * sizeof(Geometry));
    in.read(reinterpret_cast<char *>(packet.data()), packet.size() * sizeof(V));
    if (!in || in.peek() != EOF)
        throw std::runtime_error("wrong start packet");
    for (int s = 0; s < 2; s++)
        for (int j = 0; j < M; j++) {
            V mean{};
            for (int y = 0; y < native_y; y++)
                mean += packet[(s * M + j) * native_y + y];
            mean = mean * (1. / native_y);
            const double x = (j / Z + .5) * dx;
            const double envelope = eps * std::exp(-.5 * x * x / (.0036 * .0036));
            for (int y = 0; y < Y; y++) {
                const double perturb = envelope * std::cos(2 * PI * k * (y + .5) / Y);
                V q = mean;
                if (!flow)
                    q = q * (1. + perturb);
                else if (s == 0) {
                    q.h += q.m * perturb + .5 * q.n * perturb * perturb;
                    q.m += q.n * perturb;
                }
                state[(s * M + j) * Y + y] = q;
            }
        }
}
void shift(Geo &g) {
    for (int s = 0; s < 2; s++) {
        double norm = 0;
        Vec weights(M);
        auto integral = [](double t) { return std::erf((t - .015) / (std::sqrt(2.) * .0036)); };
        // Preserve the z dependence of the original separable input at x=0.
        for (int x = 0; x < X; x++)
            for (int z = 0; z < Z; z++) {
                int i = x * Z + z;
                weights[i] = (integral((x + 1) * dx) - integral(x * dx)) * g[z].core[s];
                norm += weights[i] * g[i].j * Y * volume;
            }
        if (!(norm > 0))
            throw std::runtime_error("source normalization");
        for (int i = 0; i < M; i++)
            g[i].core[s] = weights[i] / norm;
    }
}
struct Projection {
    C basis[K][Y];
    Projection() {
        for (int k = 1; k < K; k++)
            for (int y = 0; y < Y; y++)
                basis[k][y] = std::polar(1. / Y, -2 * PI * k * (y + .5) / Y);
    }
    void sample(std::ostream &out, const Model &m, const Field &f, int tick) {
        for (int k = 1; k < K; k++) {
            double power[4][3] = {};
            for (int j = 0; j < M; j++) {
                C c[4] = {};
                const int a = j * Y;
                for (int y = 0; y < Y; y++) {
                    int i = a + y;
                    // Subtract a common reference so constant rings vanish exactly.
                    c[0] += (f[i].n - f[a].n) * basis[k][y];
                    c[1] += (f[N + i].n - f[N + a].n) * basis[k][y];
                    c[2] += (f[i].m - f[a].m) * basis[k][y];
                    c[3] += (m.phi[i] - m.phi[a]) * basis[k][y];
                }
                for (int v = 0; v < 4; v++) {
                    double a2 = std::norm(c[v]) * (k == Y / 2 ? 1. : 2.);
                    power[v][0] += a2;
                    if (j / Z < 2)
                        power[v][1] += a2;
                    if (j / Z >= 12 && j / Z < 16)
                        power[v][2] += a2;
                }
            }
            out << tick << ',' << k;
            for (auto &row : power)
                out << ',' << std::sqrt(row[0] / M) << ',' << std::sqrt(row[1] / (2 * Z)) << ','
                    << std::sqrt(row[2] / (4 * Z));
            out << '\n';
        }
    }
};
} // namespace
#ifndef GF_DRIVE_TEST
int main(int argc, char **argv) {
    if (argc != 7)
        return 2;
    const std::string target = argv[6];
    if (target != "sector" && target != "deck")
        return 2;
    int k = std::stoi(argv[2]), sub = std::stoi(argv[3]);
    double eps = std::stod(argv[4]);
    std::string mode = argv[5];
    if ((k != 2 && k != 7 && k != 11) || (sub != 250 && sub != 500) ||
        !(eps == 1e-6 || eps == 1e-8 || eps == 0.))
        return 2;
    Geo g(M);
    Field f(2 * N);
    load(argv[1], g, f, k, eps, mode == "flow");
    if (mode == "shift")
        shift(g);
    Model m(g, .5, 1., true, true);
    // Control the requested power, not the measured kinetic source history.
    if (target == "deck")
        m.input = 1.e6 / (p0 * cs);
    if (mode == "sealed")
        m.sealed_inner = true;
    else if (mode == "weak-x")
        m.penalty[0] = .25;
    else if (mode == "weak-y")
        m.penalty[1] = .25;
    else if (mode == "weak-z")
        m.penalty[2] = .25;
    else if (mode != "base" && mode != "flow" && mode != "shift")
        return 2;
    for (int s = 0; s < 2; s++) {
        double norm = 0;
        for (auto &cell : g)
            norm += cell.j * cell.core[s] * Y * volume;
        if (std::abs(norm - 1) > 1.e-12)
            throw std::runtime_error("source drift");
    }
    Budget ref = m.totals(f), budget;
    Step step;
    Projection proj;
    std::ofstream out("modes.csv"), trace("checks.csv");
    out << std::setprecision(16)
        << "tick,k,ne,ne_inner,ne_open,ni,ni_inner,ni_open,me,me_inner,me_open,phi,phi_inner,phi_"
           "open\n";
    trace << std::setprecision(16)
          << "tick,time_us,min_n,min_T,number_e,number_i,energy,heat_e,heat_i,exchange_e,exchange_"
             "i\n";
    const double dt = cs * 2.e-6 / sub;
    int it = 0;
    try {
        for (; it <= 7 * sub; it++) {
            if (it % (sub / 5) == 0) {
                double min_n = 1.e30, min_T = 1.e30;
                for (int j = 0; j < 2 * N; j++) {
                    V v = primitive(f[j]);
                    if (!(v.n > 0 && v.h > 0 && v.p > 0 && std::isfinite(v.n + v.m + v.h + v.p)))
                        throw Stop{j % N, j / N, v};
                    min_n = std::min(min_n, v.n);
                    min_T = std::min({min_T, v.h, v.p});
                }
                auto total = m.totals(f);
                proj.sample(out, m, f, it / (sub / 5));
                trace << it / (sub / 5) << ',' << it * (2. / sub) << ',' << min_n << ',' << min_T;
                for (int s = 0; s < 2; s++)
                    trace << ',' << (total.n[s] - ref.n[s] - budget.n[s]) / ref.n[s];
                trace << ',' << (total.energy - ref.energy - budget.energy) / ref.energy;
                for (int s = 0; s < 2; s++)
                    trace << ',' << budget.heating[s];
                for (int s = 0; s < 2; s++)
                    trace << ',' << budget.absolute[s] / ref.energy;
                trace << std::endl;
            }
            if (it < 7 * sub)
                step.advance(m, f, dt, budget);
        }
    } catch (const Stop &v) {
        std::cerr << "STOP step=" << it << " species=" << v.s << " index=" << v.i
                  << " n,u,tp,tt=" << v.bad.n << ',' << v.bad.m << ',' << v.bad.h << ',' << v.bad.p
                  << '\n';
        std::ofstream dumpfile("failure.bin", std::ios::binary);
        dump(dumpfile, f);
        dump(dumpfile, step.stage);
        return 3;
    }
    out.flush();
    if (!trace || !out)
        return 4;
    std::cout << "completed " << it - 1 << " substeps\n";
}
#endif
