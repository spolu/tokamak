#include "system.hpp"
using namespace ladder;

namespace {
void near(double x, double y, double eps = 2.e-11) {
    if (!(std::abs(x - y) <= eps * (1 + std::abs(y))))
        throw std::runtime_error("moment check: " + std::to_string(x) + " vs " + std::to_string(y));
}

template <int D> void algebra() {
    V v{1.7, -.23, 1.2, .87};
    Row<D> z{};
    set(z, v);
    for (int i = 4; i < count(D); ++i)
        z[i] = (i % 2 ? -.02 : .03) * (i - 3);
    auto a = complete<D>(z);
    auto f = conserved_face<D>(a);
    auto out = decompose<D>(f);
    for (int i = 0; i < count(D); ++i)
        near(out[i], z[i]);
    near(f[2], conserved(v).h);
    if constexpr (D >= 3) {
        near(a[4], v.n * (v.m * (v.m * v.m + 3 * v.h) + z[4]));
        near(a[5], v.n * (v.m * v.p + z[5]));
        double expected = v.n * (v.p * v.h + v.m * z[5]);
        if constexpr (D >= 4) {
            if (z[7] == 0)
                throw std::runtime_error("missing mixed perturbation");
            expected += v.n * z[7];
        }
        near(magnetic_work<D>(a, z), expected);
        near(magnetic_work<D>(a, z), a[id(2, 1)] - v.m * a[id(1, 1)]);
        if (!admissible<D>(z))
            throw std::runtime_error("false rejection");
        auto bad = z;
        bad[4] = 10.;
        if (admissible<D>(bad))
            throw std::runtime_error("accepted unphysical skew");
        bad = z;
        bad[5] = 12.;
        if (admissible<D>(bad))
            throw std::runtime_error("accepted unphysical mixed moment");
        // Mixed nonzero third moments must feed the low force/energy equations.
        if constexpr (D == 3) {
            const V p = physical(v, .02, -.7, .043, -.021, z[4] * v.n, z[5] * v.n).f;
            V test = low(transported<D>(a, .02, -.7, .043, -.021));
            near(p.n, test.n);
            near(p.m, test.m);
            near(p.h, test.h);
            near(p.p, test.p);
        }
    }
    // A shifted isotropic Maxwellian is a self-collision fixed point.
    set(z, {1.7, .23, .7, .7});
    for (int i = 4; i < count(D); ++i)
        z[i] = 0.;
    auto m = conserved_face<D>(complete<D>(z));
    for (double t : relaxation<D>(m, low(z), V{}, 3.4))
        near(t, 0.);
    auto src = inject<D>(.9);
    for (int i = 0; i < count(D); ++i) {
        double expected = 1.;
        for (int p = par(i); p > 0; p -= 2)
            expected *= .9 * (p - 1);
        for (int j = per(i); j > 0; --j)
            expected *= .9 * j;
        if (i == 2)
            expected = 1.35;
        near(src[i], expected);
    }
    auto s = end_flux<D>({1, 0, 1, 1}, 2, 0, -1, -1, 1);
    near(s[0], std::exp(-2.) / std::sqrt(2 * PI));
    near(s[2], 4 * s[0]);
    if constexpr (D >= 3) {
        near(s[5], s[1]);
        near(s[4], 3 * s[1] + 8 * s[0]);
    }
    if constexpr (D >= 4) {
        near(s[8], 2 * s[0]);
        near(s[7], 6 * s[0]);
        near(s[6], 40 * s[0]);
    }
    if constexpr (D >= 5) {
        near(s[11], 2 * s[1]);
        near(s[10], s[4]);
    }
}
template <int D> void balance(const Geo &g, const Grid<3> &packet) {
    System<D> m(g);
    Grid<D> f(2 * N);
    for (int i = 0; i < 2 * N; ++i)
        f[i] = lift<D>(packet[i]);
    auto norm = m.totals(f);
    auto b = m.rhs(f);
    double n[2] = {}, energy = 0;
    for (int i = 0; i < N; ++i) {
        double vol = g[i / Y].j * volume;
        for (int s = 0; s < 2; ++s)
            n[s] += m.rate[i + s * N][0] * vol;
        energy += vol * (m.rate[i][2] + m.rate[i + N][2] +
                         m.field.phi[i] * (m.rate[i + N][0] - m.rate[i][0]));
    }
    for (int s = 0; s < 2; ++s)
        near(n[s], b.n[s], 1.e-9);
    near(energy, b.energy, 1.e-9);
    Budget inc;
    m.advance(f, cs * 1.e-10, inc);
    auto end = m.totals(f);
    near(norm.energy + inc.energy, end.energy, 1.e-8);
    if constexpr (D >= 3)
        near(m.cumulative.injection - m.cumulative.losses + m.cumulative.charge_work, inc.energy);
    if constexpr (D == 2) {
        Model control(g, .5, 1., true, true);
        control.input = 1.e6 / (p0 * cs);
        Field copy(2 * N);
        for (int i = 0; i < 2 * N; ++i)
            copy[i] = low(packet[i]);
        Step step;
        Budget sum;
        step.advance(control, copy, cs * 1.e-10, sum);
        for (int i = 0; i < 2 * N; ++i) {
            near(f[i][0], copy[i].n, 1.e-14);
            near(f[i][1], copy[i].m, 1.e-14);
            near(f[i][2], copy[i].h, 1.e-14);
            near(f[i][3], copy[i].p, 1.e-14);
        }
    }
}
} // namespace
int main(int argc, char **argv) {
    algebra<2>();
    algebra<3>();
    algebra<4>();
    algebra<5>();
    if (argc == 2) {
        std::ifstream in(argv[1], std::ios::binary);
        Geo g(M);
        Grid<3> f(2 * N);
        in.read(reinterpret_cast<char *>(g.data()), M * sizeof(Geometry));
        in.read(reinterpret_cast<char *>(f.data()), 2 * N * sizeof(Row<3>));
        if (!in || in.peek() != EOF)
            return 2;
        balance<2>(g, f);
        balance<3>(g, f);
        balance<4>(g, f);
        balance<5>(g, f);
    }
    std::cout << "hierarchy checks passed\n";
}
