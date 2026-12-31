#pragma once
#include "../spatial/dg.hpp"

namespace positive {
using namespace spatial;
using Cell = std::array<V, 8>;
using Weights = std::array<double, 8>;
enum Domain { Gauss = 0, Active = 2, Vertices = 7 };
enum Tier { None = 0, Mixed = 1, Energy = 2, Joint = 3, Exchange = 4, Failed = 5 };
struct Action {
    Domain domain = Vertices;
    Tier tier = None;
    double retained = 1.;
    bool proposed = false;
};

inline double sign(int i) { return (bool(i & 1) == bool(i & 4)) ? 1. : -1.; }

template <typename A> inline void transform(A &q, int bits, bool inverse = false) {
    double r = .5 * (1 + (inverse ? 1. / rt3 : rt3)), s = 1 - r;
    // The four disjoint pairs per axis are (i, i+k) with !(i & k).
    // Spell out both indices: GCC 13 loses that bound during inlining.
    auto line = [&](int i, int j) {
        auto a = q[i], b = q[j];
        q[i] = a * r + b * s;
        q[j] = b * r + a * s;
    };
    if (bits & 1) {
        line(0, 1);
        line(2, 3);
        line(4, 5);
        line(6, 7);
    }
    if (bits & 2) {
        line(0, 2);
        line(1, 3);
        line(4, 6);
        line(5, 7);
    }
    if (bits & 4) {
        line(0, 4);
        line(1, 5);
        line(2, 6);
        line(3, 7);
    }
}

inline bool density(const Cell &u) {
    for (auto a : u)
        if (!(a.n > 0))
            return false;
    return true;
}
inline bool valid(V a) { return a.n > 0 && spatial::positive(primitive(a)); }
inline bool valid(const Cell &u) {
    for (auto a : u)
        if (!valid(a))
            return false;
    return true;
}
inline bool finite(V a) {
    return std::isfinite(a.n) && std::isfinite(a.m) && std::isfinite(a.h) && std::isfinite(a.p);
}
inline V total(const Cell &u, const Weights &j) {
    V t{};
    for (int i = 0; i < 8; i++)
        t += u[i] * j[i];
    return t;
}

struct Chart {
    Weights j, gauss, vertex;
    explicit Chart(const Weights &weights) : j(weights) {
        for (int i = 0; i < 8; i++) {
            if (!(j[i] > 0) || !std::isfinite(j[i]) || j[i] != j[i ^ 2])
                throw std::runtime_error("need positive y-independent J");
            gauss[i] = sign(i) / j[i];
        }
        vertex = gauss;
        transform(vertex, 5);
    }
};

// t is in energy times J. At a y endpoint the unweighted x,z energy
// traces move along E_xz(sign/J), not along sign or sign / E_xz(J).
inline bool mixed(Cell &u, const Cell &v, const Chart &g, Domain domain) {
    double lo[2] = {-INFINITY, -INFINITY}, hi[2] = {INFINITY, INFINITY};
    const auto &dir = domain == Vertices ? g.vertex : g.gauss;
    for (int i = 0; i < 8; i++) {
        V q = v[i];
        if (!(q.p > 0 && q.n > 0))
            return false;
        int iy = (i >> 1) & 1;
        double e = q.h - q.p - .5 * q.m * q.m / q.n;
        if (dir[i] > 0)
            lo[iy] = std::max(lo[iy], -e / dir[i]);
        else if (dir[i] < 0)
            hi[iy] = std::min(hi[iy], -e / dir[i]);
        else if (!(e > 0))
            return false;
    }
    double t[2];
    for (int k = 0; k < 2; k++) {
        if (!(lo[k] < hi[k]))
            return false;
        // Leave an already admissible branch unchanged. Otherwise enter
        // 10% of the interval from the nearest boundary, not a T floor.
        t[k] = lo[k] >= 0 ? .9 * lo[k] + .1 * hi[k] : hi[k] <= 0 ? .9 * hi[k] + .1 * lo[k] : 0.;
    }
    if (domain != Gauss) {
        double h = .5 * (1 - 1 / rt3), d = h * (t[1] - t[0]);
        t[0] += d;
        t[1] -= d;
    }
    Cell a = u;
    for (int i = 0; i < 8; i++)
        a[i].h += g.gauss[i] * t[(i >> 1) & 1];
    Cell endpoints = a;
    transform(endpoints, domain);
    if (!valid(a) || !valid(endpoints))
        return false;
    u = a;
    return true;
}

// Keep 99% of the largest admissible slope fraction. The anchor must
// have positive pressure in the selected domain. Never alter density.
inline bool contract(Cell &u, Cell anchor, Domain domain, Action &log, Tier tier) {
    auto test = [&](double beta, Cell &result) {
        for (int i = 0; i < 8; i++) {
            result[i] = anchor[i] + (u[i] - anchor[i]) * beta;
            result[i].n = u[i].n;
            if (tier == Energy) {
                result[i].m = u[i].m;
                result[i].p = u[i].p;
            }
        }
        Cell v = result;
        transform(v, domain);
        return valid(v) && valid(result);
    };
    Cell a;
    if (!test(0., a))
        return false;
    double lo = 0., hi = 1.;
    for (int k = 0; k < 32; k++) {
        double t = (lo + hi) / 2;
        if (test(t, a))
            lo = t;
        else
            hi = t;
    }
    double beta = .99 * lo;
    if (!test(beta, a))
        return false;
    u = a;
    log.tier = tier;
    log.retained = beta;
    return true;
}

// Apply the strongest feasible constraints. v holds pressure test
// points, not necessarily the eight Gauss values.
inline bool repair(Cell &u, const Cell &v, const Chart &g, Action &log) {
    if (mixed(u, v, g, log.domain)) {
        log.tier = Mixed;
        return true;
    }
    const V sums = total(u, g.j);
    const double heat = sums.h - .5 * sums.m * sums.m / sums.n;
    if (!(heat > 0))
        return false;
    // Relax only the mixed-mode marginal requirement. The H anchor has
    // fixed velocity and perpendicular pressure at every node.
    Cell anchor = v;
    bool ok = true;
    for (auto &a : anchor) {
        ok &= a.p > 0;
        a.h = a.p + .5 * a.m * a.m / a.n;
    }
    if (ok) {
        transform(anchor, log.domain, true);
        const double left = (sums.h - total(anchor, g.j).h) / sums.n;
        if (left > 0) {
            for (int i = 0; i < 8; i++) {
                double h = anchor[i].h + left * u[i].n;
                anchor[i] = u[i];
                anchor[i].h = h;
            }
            if (contract(u, anchor, log.domain, log, Energy))
                return true;
        }
    }
    // A common velocity also makes velocity variance available. Exchange
    // is forbidden while keeping the cell P integral is still possible.
    bool keep = sums.p > 0 && heat > sums.p;
    for (int i = 0; i < 8; i++) {
        anchor[i] = sums * (u[i].n / sums.n);
        anchor[i].n = u[i].n;
        if (!keep)
            anchor[i].p = (2. / 3.) * heat * (u[i].n / sums.n);
    }
    return contract(u, anchor, log.domain, log, keep ? Joint : Exchange);
}

inline Action limit(Cell &u, const Chart &g, bool collar) {
    Action log;
    Cell v = u;
    transform(v, Vertices);
    if (!density(v)) {
        v = u;
        transform(v, Active);
        if (density(v))
            log.domain = Active;
        else {
            v = u;
            log.domain = Gauss;
        }
    }
    log.proposed = !valid(v) || !valid(u);
    if (!log.proposed)
        return log;
    if (!collar) {
        if (!valid(u))
            log.tier = Failed;
        return log;
    }
    if (!density(u) || !repair(u, v, g, log))
        log.tier = Failed;
    return log;
}

// Keep all lows. Only the two central heat fluxes are contracted,
// in the frame and with the temperatures of the corrected state.
struct ProjectionFailure {};
inline double cap(Row<3> &u, double &radius, bool *incompatible = nullptr) {
    auto z = ladder::decompose<3>(u);
    double t = z[2], p = z[3];
    if (!spatial::positive(ladder::low(z)))
        throw ProjectionFailure{};
    double r = std::sqrt(t);
    const double a = z[4] / (r * t), b = z[5] / (r * p);
    const bool bad = !ladder::admissible<3>(z);
    if (incompatible)
        *incompatible = bad;
    if (!bad && .5 * a * a + b * b <= 1.)
        return 1.;
    double distance = std::hypot(a / std::sqrt(2.), b);
    if (!(distance > 0) || !std::isfinite(distance))
        throw ProjectionFailure{};
    radius = std::max(radius, distance);
    double factor = .99 / distance;
    const ladder::Expansion<3> basis(ladder::low(z));
    const double m = basis.raw<4, 4>(z), p0 = basis.raw<5, 4>(z);
    for (int k = 0; k < 4; k++) {
        auto a0 = u;
        a0[4] = m + factor * z[0] * z[4];
        a0[5] = p0 + factor * z[0] * z[5];
        if (ladder::admissible<3>(ladder::decompose<3>(a0))) {
            u = a0;
            return factor;
        }
        factor *= .5;
    }
    throw ProjectionFailure{};
}
} // namespace positive
