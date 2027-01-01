// Diagnostic only. One archived state, all seven operators, no update or filter.
#include "connection.hpp"
#include "../geometric/io.hpp"
#include "../positive/limit.hpp"

namespace twist {
using Model = DG<2, true>;

// Component that is antisymmetric across a shared radial endpoint.
Vec jump_part(const Vec &phi) {
    Vec part(nodes);
    for (int z : {0, Z - 1})
        for (int y = 0; y < Y; ++y) {
            double p[LCFS][8]{}, a[LCFS][8]{};
            for (int x = 0; x < LCFS; ++x) {
                std::copy_n(phi.data() + 8 * at(x, y, z), 8, p[x]);
                positive::transform(p[x], 7);
            }
            for (int x = 1; x < LCFS; ++x)
                for (int b : {0, 2}) {
                    int j = b + (z ? 4 : 0);
                    double d = .5 * (p[x - 1][j + 1] - p[x][j]);
                    a[x - 1][j + 1] = d;
                    a[x][j] = -d;
                }
            for (int x = 0; x < LCFS; ++x) {
                positive::transform(a[x], 7, true);
                std::copy_n(a[x], 8, part.data() + 8 * at(x, y, z));
            }
        }
    return part;
}

void emit(const Vec &a) {
    std::cout.write(reinterpret_cast<const char *>(a.data()), a.size() * sizeof(double));
}

void diagnose(Model &m, const Grid<2> &f) {
    const auto full = m.rhs(f);
    Vec sum(N), total(N);
    for (int i = 0; i < nodes; i++)
        total[i / 8] += m.rate[i][0] / 8;
    emit(total);
    auto clear = [&]() { std::fill(m.rate.begin(), m.rate.end(), Model::R{}); };
    auto collect = [&](bool include = true) {
        Vec out(N);
        for (int i = 0; i < nodes; i++)
            out[i / 8] += m.rate[i][0] / (8 * m.point(i).j);
        if (include)
            for (int i = 0; i < N; i++)
                sum[i] += out[i];
        emit(out);
    };
    clear();
    Loss core, wall;
    for (int y = 0; y < Y; y++) {
        for (int zz = 0; zz < Z; zz++) {
            m.boundary(0, 0, at(0, y, zz), -1, f, core);
            m.boundary(0, 0, at(X - 1, y, zz), 1, f, wall);
        }
        for (int x = LCFS; x < X; x++) {
            m.boundary(0, 2, at(x, y, 0), -1, f, wall);
            m.boundary(0, 2, at(x, y, Z - 1), 1, f, wall);
        }
    }
    collect();
    clear();
    for (int i = 0; i < nodes; ++i) {
        const auto &g = m.point(i);
        m.rate[i][0] = g.j * (g.core[0] * core.n + g.recycle * full.recycled);
    }
    collect();
    auto jump = jump_part(m.phi);
    // Only the density flux matters here; the electric bookkeeping in
    // interior() writes energy and cannot feed back without a time step.
    for (int k = 0; k < 3; k++) {
        Vec electric(nodes), streaming(nodes), speed(nodes), mismatch(nodes);
        for (int i = 0; i < nodes; i++) {
            const auto &g = m.point(i);
            double a = m.drift[i].ex[k], l = k == 2 ? velocity(0) * g.line : 0.;
            const auto b = ladder::complete<2>(m.z[i]);
            electric[i] = a * b[0];
            streaming[i] = transport<2>(b, 0., l, -g.curv[k], -g.gb[k])[0];
            speed[i] = penalty(ladder::low(m.z[i]), a, l, -g.curv[k], -g.gb[k]);
            mismatch[i] = drifts(jump, i, g).ex[k] * b[0];
        }
        for (int which = 0; which < 4; which++) {
            clear();
            for (int i = 0; i < nodes; i++) {
                auto &q = m.faces[k][i];
                q = {};
                if (which == 0)
                    q.flux[0] = electric[i];
                if (which == 1)
                    q.flux[0] = streaming[i];
                if (which == 2)
                    q.wave = speed[i];
                if (which == 3)
                    q.flux[0] = mismatch[i];
            }
            Ledger scratch;
            m.interior(0, k, f, scratch);
            collect(which != 3);
        }
    }
    for (int i = 0; i < N; i++)
        if (!(std::abs(total[i] - sum[i]) < 2.e-11 * (1 + std::abs(total[i]))))
            throw std::runtime_error("incomplete number flux");
}
} // namespace twist

int main(int argc, char **argv) {
    using namespace spatial;
    if (argc != 4)
        return 2;
    Geo base(M);
    Grid<3> packet(2 * nodes);
    read_packet(argv[1], base, packet);
    auto detail = chart(argv[2], argv[1]);
    Grid<2> f(2 * nodes);
    std::ifstream src(argv[3], std::ios::binary);
    src.read(reinterpret_cast<char *>(f.data()), f.size() * sizeof(Row<2>));
    if (!src || src.peek() != EOF)
        return 2;
    for (auto arm : std::string("CTFZORN")) {
        twist::Model model(base, &detail);
        twist::configure(model, arm);
        twist::diagnose(model, f);
    }
    return !std::cout;
}
