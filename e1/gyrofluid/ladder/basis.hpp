// Gyrotropic raw moments R_pj = integral v^p w^j f, w = mu B / m in thermal units.
// A complete velocity-degree cutoff: {1,v,v^2,w,v^3,vw,...}, no velocity mesh.
#pragma once
#include "../four.hpp"
#include <utility>

namespace ladder {
using namespace gf;
constexpr int count(int degree) { return (degree + 2) * (degree + 2) / 4; }
constexpr int id(int p, int j) { return count(p + 2 * j - 1) + j; }
constexpr int per(int i) {
    int d = 0;
    while (count(d) <= i)
        ++d;
    return i - count(d - 1);
}
constexpr int par(int i) {
    int d = 0;
    while (count(d) <= i)
        ++d;
    return d - 2 * per(i);
}
constexpr int factorial(int n) { return n ? n * factorial(n - 1) : 1; }
constexpr int choose(int n, int k) { return factorial(n) / factorial(k) / factorial(n - k); }
static_assert(id(3, 0) == 4 && id(1, 1) == 5 && id(1, 2) == 11 && id(7, 0) == 16);

// Keep the low-energy variables (n,nu,total energy,perpendicular pressure) exactly
// as in four.hpp. Starting at slot 4, store uncentred raw moments, not cumulants.
template <int D> using Row = std::array<double, count(D)>;
template <int D> using Grid = std::vector<Row<D>>;
template <class A> inline V low(const A &x) { return {x[0], x[1], x[2], x[3]}; }
template <class A> inline void set(A &x, V v) {
    x[0] = v.n;
    x[1] = v.m;
    x[2] = v.h;
    x[3] = v.p;
}
template <int First, int Last, class F> inline void each(F &&f) {
    if constexpr (First < Last) {
        f(std::integral_constant<int, First>{});
        each<First + 1, Last>(f);
    }
}

// Monic probabilists' Hermite at (u,t) x monic Laguerre at scale h. The coefficient
// of H_a L_b in v^p w^j is C(p,a) E_M[v^(p-a)] C(j,b) j!/b! h^(j-b).
// E_M uses a unit-density Gaussian. Thus higher *polynomial averages* vanish
// under Grad truncation, not higher raw moments. All transformations triangular.
template <int Max> struct Expansion {
    double v[Max + 1], w[Max / 2 + 1];
    explicit Expansion(V m) {
        v[0] = w[0] = 1.;
        v[1] = m.m;
        for (int i = 2; i <= Max; ++i)
            v[i] = m.m * v[i - 1] + (i - 1) * m.h * v[i - 2];
        for (int i = 1; i <= Max / 2; ++i)
            w[i] = m.p * w[i - 1];
    }
    template <int I, int Terms, class A> double raw(const A &z) const {
        constexpr int p = par(I), j = per(I);
        double r = v[p] * factorial(j) * w[j];
        // Polynomial averages per particle. Degree 1 and 2 vanish by centring.
        each<4, Terms>([&](auto index) {
            constexpr int a = par(index), b = per(index);
            if constexpr (a <= p && b <= j)
                r += (choose(p, a) * choose(j, b) * factorial(j) / factorial(b)) * v[p - a] *
                     w[j - b] * z[index];
        });
        return z[0] * r;
    }
};

template <int D> Row<D> decompose(const Row<D> &state) {
    Row<D> z{};
    set(z, primitive(low(state)));
    const Expansion<D> m(low(z));
    each<4, count(D)>([&](auto i) { z[i] = (state[i] - m.template raw<i, i>(z)) / z[0]; });
    return z;
}

template <int D> Row<D + 2> complete(const Row<D> &z) {
    Row<D + 2> r;
    const Expansion<D + 2> m(low(z));
    each<0, count(D + 2)>([&](auto i) { r[i] = m.template raw<i, count(D)>(z); });
    return r;
}

// Lift exactly the six measured moments. Unknown H_p L_j expectations are zero.
template <int D> Row<D> lift(const Row<3> &packet) {
    Row<D> r{};
    std::copy_n(packet.begin(), std::min(count(D), 6), r.begin());
    if constexpr (D > 3) {
        auto z = decompose<3>(packet);
        const Expansion<D> m(low(z));
        each<6, count(D)>([&](auto i) { r[i] = m.template raw<i, 6>(z); });
    }
    return r;
}

// Necessary PSD conditions, not sufficient for a distribution. For D=3 the
// fourth-order terms are those *implied* by the closure, not independent data.
template <int D> bool admissible(const Row<D> &z) {
    static_assert(D >= 3);
    const double t = z[2], h = z[3], r = std::sqrt(t);
    double a = z[4] / (r * t), b = z[5] / (r * h), c = 0., d = 0., e4 = 0.;
    if constexpr (D >= 4) {
        c = z[6] / (t * t);
        d = z[7] / (t * h);
        e4 = z[8] / (h * h);
    }
    // Schur complements of Gram(1,X,X^2,W) and Gram_W(1,X) for standardized X,W.
    double A = 2 + c - a * a, B = 1 + e4 - b * b, R = d - a * b;
    return A >= 0 && B >= 0 && A * B >= R * R && 1 + d >= b * b;
}

// Closure at an open end: moment integral of the same truncated Maxwellian as
// the path model. Reflected particles contribute twice for odd powers of v.
template <int D>
Row<D> end_flux(V gas, double center, double face_phi, double sign, double out, double line) {
    Row<D> result{};
    set(result, orbit_sheath(gas, center, face_phi, sign, out, line));
    const double a = std::sqrt(2 * std::max({0., sign * (face_phi - center), -sign * center}));
    auto half = [&](double cutoff) {
        std::array<double, D + 2> m{};
        double u = out * gas.m, t = gas.h;
        V l = tail(u, t, cutoff);
        set(m, l);
        double term = std::sqrt(t / (2 * PI)) * std::exp(-.5 * (cutoff - u) * (cutoff - u) / t) *
                      cutoff * cutoff;
        for (int i = 4; i <= D + 1; ++i) {
            term *= cutoff;
            m[i] = u * m[i - 1] + (i - 1) * t * m[i - 2] + term;
        }
        return m;
    };
    const auto loss = half(a), full = half(0);
    each<4, count(D)>([&](auto i) {
        constexpr int p = par(i), j = per(i);
        double v = p % 2 ? out * (2 * full[p + 1] - loss[p + 1]) : loss[p + 1];
        result[i] = line * gas.n * v * factorial(j) * std::pow(gas.p, j);
    });
    return result;
}

template <int D> Row<D> inject(double temperature) {
    Row<D> r{};
    set(r, {1, 0, 1.5 * temperature, temperature});
    const Expansion<D> m({1, 0, temperature, temperature});
    each<4, count(D)>([&](auto i) { r[i] = m.template raw<i, 4>(r); });
    return r;
}

// Thermalizing Ornstein-Uhlenbeck model. Match the four-moment collision
// exchange exactly, with the same total drag, isotropization and internal heat.
template <int D> Row<D> relaxation(const Row<D> &f, V v, V delta, double freq) {
    Row<D> r{};
    set(r, delta);
    double drift = delta.m / v.n + freq * v.m;
    double diffusion = .5 * delta.p / v.n + freq * v.p;
    each<4, count(D)>([&](auto i) {
        constexpr int p = par(i), j = per(i);
        auto get = [&](int a, int b) { return a == 2 && b == 0 ? 2 * (f[2] - f[3]) : f[id(a, b)]; };
        r[i] = -(p + 2 * j) * freq * f[i];
        if constexpr (p)
            r[i] += p * drift * get(p - 1, j);
        if constexpr (p >= 2)
            r[i] += p * (p - 1) * diffusion * get(p - 2, j);
        if constexpr (j)
            r[i] += 2 * j * j * diffusion * get(p, j - 1);
    });
    return r;
}
} // namespace ladder
