#pragma once
#include "limit.hpp"
#include <iomanip>

// The original integrator's three SSPRK3 proposals, with an explicit
// conservative pressure constraint between each proposal and its use.
namespace positive {
struct Event {
    long long count = 0;
    int first = -1, cell = -1;
    void hit(int step, int loc) {
        if (!count) {
            first = step;
            cell = loc;
        }
        ++count;
    }
    void add(const Event &r) {
        if (!count)
            *this = r;
        else
            count += r.count;
    }
    void print(const char *label) const {
        std::cout << " " << label << "=" << count << " " << label << "_step=" << first << " "
                  << label << "_cell=" << cell;
    }
};
struct Budget {
    // All values here are unweighted counts or impulses at this particular
    // RK phase. Apply 1/6,2/3,1 to direct corrections in an accepted update.
    long long cells = 0, inner = 0, core = 0, density_bad = 0, density_active_bad = 0,
              undefined_gram = 0;
    Event node, corner, active, mixed, energy, joint, exchange, third, raw_corner, raw_active,
        raw_gram;
    double raw_min_n = INFINITY, raw_min_t = INFINITY, raw_min_h = INFINITY;
    double min_n = INFINITY, min_t = INFINITY, min_h = INFINITY;
    double moved = 0, abs_m = 0, abs_p = 0, signed_p = 0, abs_p_net = 0, defect = 0,
           margin_error = 0, retained = 1.;
    double raw30 = 0, raw11 = 0, abs30 = 0, abs11 = 0, max_radius = 0, alpha = 1.;
    void add(const Budget &r) {
        cells += r.cells;
        inner += r.inner;
        core += r.core;
        density_bad += r.density_bad;
        density_active_bad += r.density_active_bad;
        undefined_gram += r.undefined_gram;
        raw_corner.add(r.raw_corner);
        raw_active.add(r.raw_active);
        raw_gram.add(r.raw_gram);
        node.add(r.node);
        corner.add(r.corner);
        active.add(r.active);
        mixed.add(r.mixed);
        energy.add(r.energy);
        joint.add(r.joint);
        exchange.add(r.exchange);
        third.add(r.third);
        raw_min_n = std::min(raw_min_n, r.raw_min_n);
        raw_min_t = std::min(raw_min_t, r.raw_min_t);
        raw_min_h = std::min(raw_min_h, r.raw_min_h);
        min_n = std::min(min_n, r.min_n);
        min_t = std::min(min_t, r.min_t);
        min_h = std::min(min_h, r.min_h);
        moved += r.moved;
        abs_m += r.abs_m;
        abs_p += r.abs_p;
        signed_p += r.signed_p;
        abs_p_net += r.abs_p_net;
        defect = std::max(defect, r.defect);
        margin_error = std::max(margin_error, r.margin_error);
        retained = std::min(retained, r.retained);
        raw30 += r.raw30;
        raw11 += r.raw11;
        abs30 += r.abs30;
        abs11 += r.abs11;
        max_radius = std::max(max_radius, r.max_radius);
        alpha = std::min(alpha, r.alpha);
    }
    void print(const char *which, int s, int phase) const {
        std::cout << std::setprecision(17) << which << " s=" << s << " phase=" << phase
                  << " cells=" << cells;
        std::cout << " density_bad=" << density_bad << " density_active_bad=" << density_active_bad
                  << " undefined_gram=" << undefined_gram;
        raw_corner.print("raw_corner");
        raw_active.print("raw_active");
        raw_gram.print("raw_gram");
        node.print("proposal_bad");
        corner.print("corner");
        active.print("active");
        mixed.print("mixed");
        energy.print("energy");
        joint.print("joint");
        exchange.print("exchange");
        third.print("third");
        std::cout << " inner=" << inner << " core=" << core << " raw_min_n=" << raw_min_n
                  << " raw_min_t=" << raw_min_t << " raw_min_h=" << raw_min_h << " min_n=" << min_n
                  << " min_t=" << min_t << " min_h=" << min_h << " moved=" << moved
                  << " abs_m=" << abs_m << " abs_p=" << abs_p << " signed_p=" << signed_p
                  << " abs_p_net=" << abs_p_net << " defect=" << defect
                  << " margin_error=" << margin_error << " retained=" << retained
                  << " raw30=" << raw30 << " raw11=" << raw11 << " abs30=" << abs30
                  << " abs11=" << abs11 << " max_radius=" << max_radius << " alpha=" << alpha
                  << "\n";
    }

    void record(int step, int cell, const Cell &a, const Cell &b, const Weights &j, Action op) {
        switch (op.tier) {
        case Mixed:
            mixed.hit(step, cell);
            break;
        case Energy:
            energy.hit(step, cell);
            break;
        case Joint:
            joint.hit(step, cell);
            break;
        case Exchange:
            exchange.hit(step, cell);
            break;
        default:
            throw std::runtime_error("invalid correction");
        }
        retained = std::min(retained, op.retained);
        double h[8], scale = 0;
        V sum{};
        for (int i = 0; i < 8; i++) {
            if (a[i].n != b[i].n || !finite(b[i]))
                throw std::runtime_error("changed charge");
            V d = (b[i] - a[i]) * j[i];
            scale += j[i] * (std::abs(a[i].h) + std::abs(a[i].m) + std::abs(a[i].p) + a[i].n);
            h[i] = d.h;
            sum += d;
            moved += .5 * cell_node * std::abs(d.h);
            abs_m += cell_node * std::abs(d.m);
            abs_p += cell_node * std::abs(d.p);
        }
        if (op.tier == Mixed) {
            for (int i = 0; i < 8; i++)
                for (int k : {1, 4})
                    margin_error = std::max(margin_error, std::abs(h[i] + h[i ^ k]) / scale);
        }
        if (op.tier == Exchange) {
            signed_p += cell_node * sum.p;
            abs_p_net += cell_node * std::abs(sum.p);
        }
        defect = std::max(defect, std::max({std::abs(sum.h), std::abs(sum.m),
                                            op.tier == Exchange ? 0. : std::abs(sum.p)}) /
                                      scale);
        if (!(defect < 1.e-12 && margin_error < 1.e-12))
            throw std::runtime_error("nonconservative limiter");
    }
};

template <int D, bool Hybrid> struct Solver : DG<D, Hybrid> {
    static_assert(Hybrid);
    using Base = DG<D, Hybrid>;
    using State = typename Base::State;
    using Base::phase;
    using Base::rate;
    using Base::stage;
    using Base::step;
    std::vector<Chart> charts;
    State candidate;
    Budget accepted[3][2], pending[3][2];
    bool shown[2][6]{};
    bool proposing = false;
    Solver(const Geo &g, const Subcell *sub) : Base(g, sub), candidate(2 * nodes) {
        if (!sub)
            throw std::runtime_error("missing chart");
        charts.reserve(M);
        for (int k = 0; k < M; k++) {
            Weights j;
            for (int i = 0; i < 8; i++)
                j[i] = sub->point[k * 8 + i].j;
            charts.emplace_back(j);
        }
    }

    void witness(int tier, int s, int cell, Domain domain, const State &out) {
        if (shown[s][tier])
            return;
        shown[s][tier] = true;
        std::cout << std::setprecision(17) << "WITNESS " << tier << " " << s << " " << step << " "
                  << phase << " " << cell << " " << int(domain);
        for (int i = 0; i < 8; i++) {
            int ix = s * nodes + cell * 8 + i;
            for (double d : candidate[ix])
                std::cout << " " << d;
            for (double d : out[ix])
                std::cout << " " << d;
        }
        std::cout << '\n';
    }

    // A separate x0 buffer can supply an audited two-species proposal without
    // overwriting the original rejected state. The default has no pre-filter.
    void filter(State &out, const State *edge = nullptr) {
        proposing = true;
        for (int s = 0; s < 2; s++) {
            auto &b = pending[phase - 1][s];
            for (int c = 0; c < N; c++) {
                const auto &geo = charts[c / Y];
                const int start = s * nodes + c * 8, x = c / (Z * Y);
                const bool collar = dual(c, 0);
                const auto *source = edge && x == 0 ? edge->data() + (s * Z * Y + c) * 8
                                                   : candidate.data() + start;
                Cell u;
                int first = -1;
                for (int i = 0; i < 8; i++) {
                    const auto &r = source[i];
                    V low = ladder::low(r);
                    if (!finite(low) || !(low.n > 0) ||
                        (D == 3 && (!std::isfinite(r[4]) || !std::isfinite(r[5])))) {
                        b.node.hit(step, c);
                        std::cout << "UNRECOVERABLE input " << s << " " << c << "\n";
                        throw Stop{s, c * 8 + i, primitive(low), "node"};
                    }
                    V z = primitive(low);
                    if (!spatial::positive(z) && first < 0)
                        first = i;
                    b.raw_min_n = std::min(b.raw_min_n, z.n);
                    b.raw_min_t = std::min(b.raw_min_t, z.h);
                    b.raw_min_h = std::min(b.raw_min_h, z.p);
                    u[i] = low;
                }
                Cell raw = u;
                if (first >= 0)
                    b.node.hit(step, c);
                auto op = limit(u, geo, collar);
                if (op.domain != Vertices) {
                    b.density_bad++;
                    b.density_active_bad += !collar || op.domain == Gauss;
                }
                if (op.domain != Vertices || op.proposed) {
                    b.raw_corner.hit(step, c);
                    Cell y = raw;
                    transform(y, Active);
                    if (!collar || !valid(y))
                        b.raw_active.hit(step, c);
                }
                if (op.tier == Failed) {
                    if (first < 0) {
                        std::cout << "UNRECOVERABLE trace " << s << " " << c << "\n";
                        throw Stop{s, c * 8, primitive(raw[0]), "trace"};
                    }
                    std::cout << "UNRECOVERABLE " << (collar ? "mean" : "core") << " " << s << " "
                              << c << "\n";
                    throw Stop{s, c * 8 + first, primitive(raw[first]), "node"};
                }
                ++b.cells;
                if (op.tier != None) {
                    if (!collar)
                        throw std::runtime_error("core intervention");
                    b.record(step, c, raw, u, geo.j, op);
                    Cell check = u;
                    transform(check, op.domain);
                    if (!valid(check) || !valid(u))
                        throw Stop{s, c * 8, primitive(raw[0]), "projection"};
                }
                if (op.domain != Vertices || (!collar && op.proposed)) {
                    b.corner.hit(step, c);
                    if (!collar || op.domain == Gauss)
                        b.active.hit(step, c);
                }
                bool adjusted = false;
                for (int i = 0; i < 8; i++) {
                    const auto &r = source[i];
                    auto &v = out[start + i];
                    v = r;
                    ladder::set(v, u[i]);
                    const auto z = primitive(u[i]);
                    if (!spatial::positive(z))
                        throw Stop{s, c * 8 + i, primitive(raw[i]), "projection"};
                    b.min_n = std::min(b.min_n, z.n);
                    b.min_t = std::min(b.min_t, z.h);
                    b.min_h = std::min(b.min_h, z.p);
                    if constexpr (D == 3) {
                        bool pre = false;
                        double alpha;
                        try {
                            alpha = cap(v, b.max_radius, &pre);
                        } catch (const ProjectionFailure &) {
                            throw Stop{s, c * 8 + i, primitive(raw[i]), "third"};
                        }
                        if (op.tier == None) {
                            if (pre)
                                b.raw_gram.hit(step, c);
                        } else if (!valid(raw[i]))
                            ++b.undefined_gram;
                        else if (!ladder::admissible<3>(ladder::decompose<3>(r)))
                            b.raw_gram.hit(step, c);
                        if (alpha < 1) {
                            b.third.hit(step, c);
                            adjusted = true;
                            b.inner += x < 2;
                            b.core += x < LCFS - 1;
                            b.alpha = std::min(b.alpha, alpha);
                            double w = cell_node * geo.j[i];
                            b.raw30 += w * (v[4] - r[4]);
                            b.raw11 += w * (v[5] - r[5]);
                            b.abs30 += w * std::abs(v[4] - r[4]);
                            b.abs11 += w * std::abs(v[5] - r[5]);
                        }
                    }
                }
                if (op.tier != None)
                    witness(op.tier, s, c, op.domain, out);
                if (adjusted)
                    witness(5, s, c, op.domain, out);
            }
        }
        proposing = false;
    }
    void advance(State &f, double dt, Ledger &total) {
        advance_with(f, dt, total, [&](State &out) { filter(out); });
    }
    template <class Project>
    void advance_with(State &f, double dt, Ledger &total, Project project) {
        // Keep the entire raw proposal in a separate buffer for any stop.
        for (auto &both : pending)
            for (auto &b : both)
                b = Budget{};
        phase = 1;
        auto a = this->rhs(f);
        for (int i = 0; i < 2 * nodes; i++)
            for (int l = 0; l < Base::width; l++)
                candidate[i][l] = f[i][l] + dt * rate[i][l];
        project(stage);
        phase = 2;
        auto b = this->rhs(stage);
        for (int i = 0; i < 2 * nodes; i++)
            for (int l = 0; l < Base::width; l++)
                candidate[i][l] = f[i][l] + .25 * (stage[i][l] - f[i][l] + dt * rate[i][l]);
        project(stage);
        phase = 3;
        auto c = this->rhs(stage);
        for (int i = 0; i < 2 * nodes; i++)
            for (int l = 0; l < Base::width; l++)
                candidate[i][l] = f[i][l] + (2. / 3) * (stage[i][l] - f[i][l] + dt * rate[i][l]);
        project(f);
        total.add(a, dt / 6);
        total.add(b, dt / 6);
        total.add(c, dt * (2. / 3));
        for (int k = 0; k < 3; k++)
            for (int s = 0; s < 2; s++)
                accepted[k][s].add(pending[k][s]);
        phase = 0;
    }
    const State &failure(const State &f) const {
        if (proposing)
            return candidate;
        return phase == 2 || phase == 3 ? stage : f;
    }
    void report() const {
        std::cout << "PROPOSING " << int(proposing) << "\n";
        for (int k = 0; k < 3; k++)
            for (int s = 0; s < 2; s++) {
                accepted[k][s].print("ACCEPTED", s, k + 1);
                if (proposing && k < phase &&
                    (pending[k][s].cells || pending[k][s].node.count ||
                     pending[k][s].raw_corner.count))
                    pending[k][s].print("DECLINED", s, k + 1);
            }
    }
};
} // namespace positive
