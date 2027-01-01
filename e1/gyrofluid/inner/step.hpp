#pragma once
#include "project.hpp"
#include "../positive/step.hpp"

namespace inner {
// One entry per joint species cell, before the existing collar projection.
// Counts are unweighted. Direct impulses have the RK weights 1/6, 2/3 and 1.
struct Stats {
    long long cells = 0, touched = 0, lines = 0, density = 0, energy = 0, joint = 0, bad = 0;
    int first = -1, cell = -1;
    double beta = 1, line_error = 0, charge_error = 0, cell_error = 0;
    double min_raw = INFINITY, min_fixed = INFINITY;
    V moved{};
    void add(const Stats &a) {
        if (first < 0 && a.first >= 0) {
            first = a.first;
            cell = a.cell;
        }
        cells += a.cells;
        touched += a.touched;
        lines += a.lines;
        density += a.density;
        energy += a.energy;
        joint += a.joint;
        bad += a.bad;
        beta = std::min(beta, a.beta);
        min_raw = std::min(min_raw, a.min_raw);
        min_fixed = std::min(min_fixed, a.min_fixed);
        line_error = std::max(line_error, a.line_error);
        charge_error = std::max(charge_error, a.charge_error);
        cell_error = std::max(cell_error, a.cell_error);
        moved += a.moved;
    }
    void record(int step, int loc, const Pair &raw, const Pair &out, const Rule &rule,
                const Change &op) {
        ++cells;
        for (int s = 0; s < 2; s++)
            for (int i = 0; i < 8; i++) {
                V a = primitive(raw[s][i]), b = primitive(out[s][i]);
                min_raw = std::min({min_raw, a.h, a.p});
                min_fixed = std::min({min_fixed, b.h, b.p});
                if (op.lines) {
                    V d = (out[s][i] - raw[s][i]) * (.5 * cell_node * rule.j[i]);
                    moved += V{std::abs(d.n), std::abs(d.m), std::abs(d.h), std::abs(d.p)};
                }
            }
        if (!op.lines)
            return;
        if (!touched) {
            first = step;
            cell = loc;
        }
        ++touched;
        lines += op.lines;
        density += op.density;
        energy += op.energy;
        joint += op.joint;
        bad += op.gauss_bad;
        beta = std::min(beta, op.beta);
        line_error = std::max(line_error, op.line_error);
        charge_error = std::max(charge_error, op.charge_error);
        cell_error = std::max(cell_error, op.cell_error);
    }
    void print(int phase, bool accepted) const {
        std::cout << std::setprecision(17) << "RADIAL " << phase << " " << accepted << " " << cells
                  << " " << touched << " " << lines << " " << density << " " << energy << " "
                  << joint << " " << bad << " " << first << " " << cell << " " << beta << " "
                  << line_error << " " << charge_error << " " << cell_error << " " << min_raw << " "
                  << min_fixed << " " << moved.n << " " << moved.m << " " << moved.h << " "
                  << moved.p << "\n";
    }
};
struct Model : positive::Solver<2, true> {
    using Parent = positive::Solver<2, true>;
    static constexpr int cells = Z * Y;
    State edge;
    std::vector<Rule> rule;
    Stats done[3], trial[3];
    bool shown_radial[4]{};
    Model(const Geo &g, const Subcell *sub, bool vertices, bool buffered = false)
        : Parent(g, sub), edge(2 * cells * 8) {
        for (int z = 0; z < Z; z++)
            rule.emplace_back(vertices, charts[z].j, buffered);
    }
    void radial(State &dest) {
        proposing = true;
        for (int c = 0; c < cells; c++) {
            Pair raw, out;
            for (int s = 0; s < 2; s++)
                for (int i = 0; i < 8; i++)
                    raw[s][i] = ladder::low(candidate[s * nodes + 8 * c + i]);
            Change op;
            try {
                op = project(raw, out, rule[c / Y]);
            } catch (const Reject &e) {
                std::cout << "INNER_FAIL " << e.why << " " << e.species << " " << c << " "
                          << e.index << "\n";
                // For a pair constraint the index names the line, not necessarily
                // a bad Gauss node. Preserve the whole raw array for diagnosis.
                throw Stop{e.species, 8 * c + e.index, raw[std::max(0, e.species)][e.index],
                           "radial"};
            }
            trial[phase - 1].record(step, c, raw, out, rule[c / Y], op);
            if (op.lines) {
                int counts[4] = {op.density, op.energy, op.joint, op.gauss_bad};
                for (int k = 0; k < 4; k++)
                    if (counts[k] && !shown_radial[k]) {
                        shown_radial[k] = true;
                        std::cout << "EXAMPLE " << k << " " << step << " " << phase << " " << c;
                        for (auto v : {&raw, &out})
                            for (const Cell &a : *v)
                                for (auto q : a)
                                    std::cout << " " << q.n << " " << q.m << " " << q.h << " "
                                              << q.p;
                        std::cout << "\n";
                    }
            }
            for (int s = 0; s < 2; s++)
                for (int i = 0; i < 8; i++)
                    ladder::set(edge[(s * cells + c) * 8 + i], out[s][i]);
        }
        // The parent ledger describes inputs *after* this x0-only operation.
        // For G, any remaining invalid vertex is still an active DG failure.
        Parent::filter(dest, &edge);
    }
    void advance(State &f, double dt, Ledger &b) {
        for (auto &a : trial)
            a = Stats{};
        Parent::advance_with(f, dt, b, [&](State &out) { radial(out); });
        for (int k = 0; k < 3; k++)
            done[k].add(trial[k]);
    }
    void report() const {
        Parent::report();
        for (int k = 0; k < 3; k++) {
            done[k].print(k + 1, true);
            if (proposing && k < phase)
                trial[k].print(k + 1, false);
        }
    }
};
} // namespace inner
