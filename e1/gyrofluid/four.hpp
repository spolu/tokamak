// Long-wavelength electrostatic moment system for the TCV Miller scan.
// Time in m (c_s t), energy per particle in e T0, velocity in sqrt(e T0/m_s).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#ifdef FFTW
#include <fftw3.h>
#endif

namespace gf {
// Only the separate modal-response driver can override the native y count.
#if defined(GF_DRIVE_Y) && defined(GF_TEST)
constexpr int Y = GF_DRIVE_Y;
static_assert(Y == 24 || Y == 48 || Y == 96);
#else
constexpr int Y = 24;
#endif
constexpr int X = 36, Z = 16, K = Y / 2 + 1, M = X * Z, N = M * Y, LCFS = 12;
constexpr double PI = 3.141592653589793, dx = .12 / X, dy = .18426927174562848 / Y,
                 dz = (2 * PI - 1e-10) / Z;
constexpr double volume = dx * dy * dz, mu = .00027040193697925783, cs = 68962.91576470884;
constexpr double e = 1.602176487e-19, n0 = 2.e19, t0 = 100., p0 = n0 * t0 * e;
inline double velocity(int s) { return s == 0 ? 1 / std::sqrt(mu) : 1.; }
inline int at(int x, int y, int z) { return (x * Z + z) * Y + y; }
using C = std::complex<double>;
using Vec = std::vector<double>;
struct Geometry {
    double j, b, line, ex[3], curv[3], gb[3], lr, lz, xx, xy, yy, core[2], recycle;
};
static_assert(sizeof(Geometry) == 20 * sizeof(double));
using Geo = std::vector<Geometry>;
struct V { // conserved n, n*u, total kinetic energy, perpendicular pressure
    double n, m, h, p;
    V operator+(V v) const { return {n + v.n, m + v.m, h + v.h, p + v.p}; }
    V operator-(V v) const { return {n - v.n, m - v.m, h - v.h, p - v.p}; }
    V operator*(double a) const { return {n * a, m * a, h * a, p * a}; }
    V &operator+=(V v) { return *this = *this + v; }
    V &operator-=(V v) { return *this = *this - v; }
};
static_assert(sizeof(V) == 4 * sizeof(double));
using Field = std::vector<V>;

// Symmetric finite-volume -div(eps grad_perp), radial Dirichlet at both faces.
// Fourier in periodic y, tridiagonal Hermitian solve in x, independent z planes.
template <int Planes> struct Polarization {
    static constexpr int stride = Planes, rows = X * Planes;
    std::vector<C> upper, tmp;
    Vec inv, real;
#ifdef FFTW
    fftw_plan forward, backward;
#else
    C basis[K][Y];
#endif
    explicit Polarization(const Geo &g)
        : upper(rows * K), tmp(rows * K), inv(rows * K), real(rows * Y) {
        if (g.size() != rows)
            throw std::runtime_error("wrong polarization geometry");
        for (int z = 0; z < Planes; z++)
            for (int k = 0; k < K; k++) {
                const double angle = 2 * PI * k / Y, wave = std::sin(angle) / dy;
                const double lap = 4 * std::pow(std::sin(angle / 2) / dy, 2);
                for (int x = 0; x < X; x++) {
                    int i = x * stride + z, j = i * K + k;
                    const double a = g[i].xx;
                    // Ground x=LCFS only at the two limiter ends, not the whole cylinder.
                    bool ends = Planes == Z + 1 && (z == 0 || z == Z);
                    bool lo = x == 0 || (ends && x == LCFS);
                    bool hi = x == X - 1 || (ends && x + 1 == LCFS);
                    double left = lo ? 2 * a : .5 * (a + g[i - stride].xx);
                    double right = hi ? 2 * a : .5 * (a + g[i + stride].xx);
                    double diag = (left + right) / (dx * dx) + lap * g[i].yy;
                    if (!hi)
                        upper[j] =
                            C(-right / (dx * dx), -.5 * wave * (g[i].xy + g[i + stride].xy) / dx);
                    if (!lo)
                        diag -= std::norm(upper[j - stride * K]) * inv[j - stride * K];
                    if (!(diag > 0))
                        throw std::runtime_error("indefinite polarization");
                    inv[j] = 1 / diag;
                }
            }
#ifdef FFTW
        int n = Y;
        auto p = reinterpret_cast<fftw_complex *>(tmp.data());
        forward = fftw_plan_many_dft_r2c(1, &n, rows, real.data(), nullptr, 1, Y, p, nullptr, 1, K,
                                         FFTW_ESTIMATE);
        backward = fftw_plan_many_dft_c2r(1, &n, rows, p, nullptr, 1, K, real.data(), nullptr, 1, Y,
                                          FFTW_ESTIMATE);
        if (!forward || !backward)
            throw std::runtime_error("FFT plan");
#else
        for (int k = 0; k < K; k++)
            for (int y = 0; y < Y; y++)
                basis[k][y] = std::polar(1., -2 * PI * k * y / Y);
#endif
    }
    ~Polarization() {
#ifdef FFTW
        fftw_destroy_plan(forward);
        fftw_destroy_plan(backward);
#endif
    }
    void solve() {
#ifdef FFTW
        fftw_execute(forward);
#else
        for (int i = 0; i < rows; i++)
            for (int k = 0; k < K; k++) {
                C v = 0;
                for (int y = 0; y < Y; y++)
                    v += real[i * Y + y] * basis[k][y];
                tmp[i * K + k] = v;
            }
#endif
        for (int j = stride * K; j < rows * K; j++)
            tmp[j] -= std::conj(upper[j - stride * K]) * inv[j - stride * K] * tmp[j - stride * K];
        for (int j = rows * K - 1; j >= 0; j--) {
            if (j + stride * K < rows * K)
                tmp[j] -= upper[j] * tmp[j + stride * K];
            tmp[j] *= inv[j];
        }
        // Normalize only after the triangular solve: neighbors share one scale.
        for (auto &coefficient : tmp)
            coefficient /= Y;
#ifdef FFTW
        fftw_execute(backward);
#else
        for (int i = 0; i < rows; i++)
            for (int y = 0; y < Y; y++) {
                double v = 0;
                for (int k = 0; k < K; k++)
                    v += ((k == 0 || k == Y / 2) ? 1 : 2) *
                         (tmp[i * K + k] * std::conj(basis[k][y])).real();
                real[i * Y + y] = v;
            }
#endif
    }
};

inline double limited(double a, double b) {
    return a * b > 0 ? std::copysign(std::min(std::abs(a), std::abs(b)), a) : 0;
}
inline V slope(V l, V c, V r) {
    V a = c - l, b = r - c;
    return {limited(a.n, b.n), limited(a.m, b.m), limited(a.h, b.h), limited(a.p, b.p)};
}
inline V primitive(V f) { // n,u,Tparallel,Tperp
    double u = f.m / f.n;
    return {f.n, u, 2 * (f.h - f.p) / f.n - u * u, f.p / f.n};
}
inline V conserved(V v) {
    return {v.n, v.n * v.m, v.n * (.5 * (v.m * v.m + v.h) + v.p), v.n * v.p};
}
struct Flux {
    V f;
    double max_speed;
};
// Drift components already multiplied by J. Magnetic moment pressure flux
// uses the mixed parallel/perpendicular fourth moment, not a scalar temperature.
inline Flux physical(V v, double a, double l, double c, double g, double qp, double qt) {
    const double n = v.n, u = v.m, t = v.h, b = v.p, uu = u * u, p = n * b;
    const double m = n * u, w = n * (uu + t), third = m * (uu + 3 * t) + qp, mix = p * u + qt;
    const double fourth = n * (uu * uu + 6 * uu * t + 3 * t * t) + 4 * u * qp;
    const double both = w * b + 2 * u * qt;
    double particle = a * n + l * m + c * w + g * p;
    double momentum = a * m + l * w + c * third + g * mix;
    double perp = a * p + l * mix + c * both + g * 2 * b * p;
    double energy = perp + .5 * (a * w + l * third + c * fourth + g * both);
    double wave = std::abs(a) + std::abs(l) * (std::abs(u) + std::sqrt(3 * t)) +
                  std::abs(c) * (uu + 6 * t + 4 * std::abs(u) * std::sqrt(t)) +
                  std::abs(g) * 3.5 * b;
    return {{particle, momentum, energy, perp}, wave};
}

// Truncated normal moments I_j = integral_{v>a} v^j f(v) dv, unit density.
inline V tail(double u, double t, double a) {
    double d = a - u, w = std::sqrt(t / (2 * PI)) * std::exp(-.5 * d * d / t);
    double i0 = .5 * std::erfc(d / std::sqrt(2 * t)), i1 = u * i0 + w;
    double i2 = u * i1 + t * i0 + a * w, i3 = u * i2 + 2 * t * i1 + a * a * w;
    return {i0, i1, i2, i3};
}
inline V sheath(V v, double face_phi, double sign, double out, double line) {
    double a = std::sqrt(std::max(0., -2 * sign * face_phi));
    V loss = tail(out * v.m, v.h, a);
    double stress = a > 0 ? 2 * tail(out * v.m, v.h, 0).h - loss.h : loss.h;
    return V{loss.m, out * stress, .5 * loss.p + v.p * loss.m, v.p * loss.m} * (line * v.n);
}
// An outgoing characteristic starts in the cell-centred Maxwellian. It must
// have enough parallel energy to cross BOTH the face and the grounded wall.
// Integrate moments at the starting point; reflected stress is evaluated there.
inline V orbit_sheath(V v, double center, double face_value, double sign, double out, double line) {
    double barrier = std::max({0., sign * (face_value - center), -sign * center});
    return sheath(v, -sign * barrier, sign, out, line);
}
// Coulomb rate (reference log Lambda=14, scan factor 1/2), in inverse c_s time.
inline double nu(double mass, double other, double density, double temp, double temp_other) {
    constexpr double eps = 8.854187817e-12, mi = 3.3688302131869596e-27;
    const double ref = .5 * 14 * std::pow(e, 4) * n0 /
                       (mi * mi * 3 * std::pow(2 * PI, 1.5) * eps * eps * std::pow(cs, 4));
    double v2 = temp / mass + temp_other / other;
    return ref * (1 / mass + 1 / other) * density / (mass * v2 * std::sqrt(v2));
}
inline double scalar(V a) { return (a.h + 2 * a.p) / 3; }
inline void collide(V a, V b, V &da, V &db) {
    double ta = scalar(a), tb = scalar(b), ua = a.m * velocity(0), ub = b.m;
    double ex = nu(mu, 1, b.n, ta, tb), ix = nu(1, mu, a.n, tb, ta);
    // Pair drag and thermal exchange. Convert lost drift energy into heat.
    double friction = mu * a.n * ex * (ub - ua);
    double heat = 3 * mu * a.n * ex * (tb - ta) / (1 + mu), loss = friction * (ub - ua);
    double he = heat + loss / (1 + mu), hi = -heat + mu * loss / (1 + mu);
    da.m += friction * velocity(0);
    db.m -= friction;
    da.h += ua * friction + he;
    db.h += -ub * friction + hi;
    da.p += 2 * he / 3 + 2 * a.n * (nu(mu, mu, a.n, ta, ta) + ex) * (ta - a.p);
    db.p += 2 * hi / 3 + 2 * b.n * (nu(1, 1, b.n, tb, tb) + ix) * (tb - b.p);
}
} // namespace gf
