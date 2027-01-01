#pragma once
#include "../positive/limit.hpp"

namespace inner {
using namespace spatial;
using positive::Cell;
using positive::transform;
using positive::valid;
using positive::Weights;
using Pair = std::array<Cell, 2>;

// For a vertex functional, J^T E^{-1} supplies the weights. E is symmetric.
// Positive weights are a precondition, not a generic property of arbitrary DG grids.
struct Rule {
    bool vertices, buffered;
    Weights j, w;
    Rule(bool vertex, const Weights &weights, bool margin = false)
        : vertices(vertex), buffered(margin), j(weights), w(j) {
        if (buffered && !vertices)
            throw std::runtime_error("buffer requires vertices");
        if (vertices)
            transform(w, 7, true);
        for (int i = 0; i < 8; ++i)
            if (!(j[i] > 0 && w[i] > 0 && std::isfinite(j[i]) && std::isfinite(w[i])))
                throw std::runtime_error("invalid radial weights");
    }
};

struct Change {
    int lines = 0, density = 0, energy = 0, joint = 0, gauss_bad = 0;
    double beta = 1, line_error = 0, charge_error = 0, cell_error = 0;
};
struct Reject {
    const char *why;
    int species, index; // radial pair left index unless the input itself is invalid
};

inline double retain(double b) {
    b = std::min(b, 1. - 0x1p-42);
    return b * (1. - .01 * (1. - b));
}

inline double norm(V a) { return std::abs(a.n) + std::abs(a.m) + std::abs(a.h) + std::abs(a.p); }

// Contract the lesser density only. Both species get exactly the same algebraic
// correction; preserve every charge mode and each species' radial line mass.
inline void shared(Pair &v, const Weights &w, int i, Change &log) {
    double a = std::min(v[0][i].n, v[1][i].n);
    double b = std::min(v[0][i + 1].n, v[1][i + 1].n);
    if (std::min(a, b) > 0)
        return;
    double c = (w[i] * a + w[i + 1] * b) / (w[i] + w[i + 1]);
    if (!(c > 0))
        throw Reject{"shared_mass", -1, i};
    double beta = retain(c / (c - std::min(a, b)));
    for (auto &row : v) {
        row[i].n += (1 - beta) * (c - a);
        row[i + 1].n += (1 - beta) * (c - b);
    }
    log.density++;
    log.beta = std::min(log.beta, beta);
}

inline void pressure(Cell &row, const Weights &w, int i, int s, Change &log) {
    const V u[2] = {row[i], row[i + 1]};
    if (valid(u[0]) && valid(u[1]))
        return;
    V sum = u[0] * w[i] + u[1] * w[i + 1];
    if (!(u[0].n > 0 && u[1].n > 0 && valid(sum)))
        throw Reject{"line_total", s, i};
    V anchor[2] = {u[0], u[1]};
    for (auto &q : anchor)
        q.h = q.p + .5 * q.m * q.m / q.n;
    double reserve = sum.h - (w[i] * anchor[0].h + w[i + 1] * anchor[1].h);
    bool energy = reserve > 0 && u[0].p > 0 && u[1].p > 0;
    for (int k = 0; k < 2; k++) {
        if (energy)
            anchor[k].h += u[k].n * (reserve / sum.n);
        else {
            anchor[k] = sum * (u[k].n / sum.n);
            anchor[k].n = u[k].n;
        }
    }
    auto trial = [&](double b) {
        for (int k = 0; k < 2; k++) {
            V q = u[k] + (anchor[k] - u[k]) * (1 - b);
            if (!valid(q))
                return false;
            row[i + k] = q;
        }
        return true;
    };
    if (!trial(0))
        throw Reject{"anchor", s, i};
    double lo = 0, hi = 1;
    for (int k = 0; k < 42; k++) {
        double b = (lo + hi) * .5;
        if (trial(b))
            lo = b;
        else
            hi = b;
    }
    double beta = retain(lo);
    if (!trial(beta))
        throw Reject{"line_precision", s, i};
    log.beta = std::min(log.beta, beta);
    if (energy)
        ++log.energy;
    else
        ++log.joint;
}

// Audit the actual output after the inverse transform, not just the intermediate
// endpoint values. Roundoff residuals use the incoming absolute line scale.
inline void verify(const Pair &raw, const Pair &v, const Pair &out, const Rule &r, Change &log) {
    for (int i = 0; i < 8; i++) {
        double before = raw[1][i].n - raw[0][i].n, after = out[1][i].n - out[0][i].n;
        log.charge_error =
            std::max(log.charge_error, std::abs(after - before) / (raw[1][i].n + raw[0][i].n));
    }
    for (int s = 0; s < 2; s++) {
        Cell z = out[s];
        if (r.vertices)
            transform(z, 7);
        V full{};
        double scale = 0;
        for (int i = 0; i < 8; i += 2) {
            V d{};
            double mag = 0;
            for (int k = i; k <= i + 1; ++k) {
                if (!valid(z[k]) || !valid(out[s][k]))
                    throw Reject{"roundtrip", s, k};
                full += (out[s][k] - raw[s][k]) * r.j[k];
                scale += norm(raw[s][k]) * r.j[k];
                d += (z[k] - v[s][k]) * r.w[k];
                mag += norm(v[s][k]) * r.w[k];
            }
            log.line_error = std::max(log.line_error, norm(d) / mag);
        }
        log.cell_error = std::max(log.cell_error, norm(full) / scale);
    }
    if (!(log.line_error < 1.e-12 && log.cell_error < 1.e-12 && log.charge_error < 1.e-12))
        throw Reject{"conservation", -1, 0};
}

// Only on an already affected vertex pair. Both endpoints take the same
// fraction toward their joint interior state. Using the *incoming* lesser
// density and line totals keeps the direction independent of prior repairs.
inline void buffer(const Pair &v, Pair &corrected, const Weights &w, int i) {
    double c[2] = {std::min(v[0][i].n, v[1][i].n), std::min(v[0][i + 1].n, v[1][i + 1].n)};
    double mean = (w[i] * c[0] + w[i + 1] * c[1]) / (w[i] + w[i + 1]);
    if (!(mean > 0))
        throw Reject{"shared_mass", -1, i};
    for (int s = 0; s < 2; ++s) {
        V total = v[s][i] * w[i] + v[s][i + 1] * w[i + 1];
        if (!valid(total))
            throw Reject{"line_total", s, i};
        for (int k = 0; k < 2; ++k) {
            double n = v[s][i + k].n + (mean - c[k]);
            V center = total * (n / total.n);
            center.n = n;
            if (!valid(center))
                throw Reject{"anchor", s, i};
            V &a = corrected[s][i + k];
            a += (center - a) * 0x1p-40;
        }
    }
}

inline Change project(const Pair &raw, Pair &out, const Rule &r) {
    Change log;
    Pair v = raw;
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < 8; i++) {
            V q = raw[s][i];
            if (!(positive::finite(q) && q.n > 0))
                throw Reject{"input", s, i};
            log.gauss_bad += !valid(q);
        }
        if (r.vertices)
            transform(v[s], 7);
    }
    Pair corrected = v;
    for (int i = 0; i < 8; i += 2) {
        if (valid(v[0][i]) && valid(v[0][i + 1]) && valid(v[1][i]) && valid(v[1][i + 1]))
            continue;
        ++log.lines;
        if (r.vertices)
            shared(corrected, r.w, i, log);
        for (int s = 0; s < 2; s++)
            pressure(corrected[s], r.w, i, s, log);
        if (r.buffered)
            buffer(v, corrected, r.w, i);
    }
    out = raw;
    if (!log.lines) {
        if (log.gauss_bad)
            throw Reject{"roundtrip", -1, 0};
        return log;
    }
    for (int s = 0; s < 2; s++) {
        Cell d;
        for (int k = 0; k < 8; k++)
            d[k] = corrected[s][k] - v[s][k];
        if (r.vertices)
            transform(d, 7, true);
        for (int k = 0; k < 8; k++)
            out[s][k] += d[k];
    }
    verify(raw, v, out, r, log);
    return log;
}
} // namespace inner
