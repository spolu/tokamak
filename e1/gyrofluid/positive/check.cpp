// Static balances on every input, including actual stage-limiter invariants.
// No trajectory. The "cells" path exposes the same local operator to tests.
#define GF_CHECK_LIBRARY
#include "../limiter/check.cpp"
#include "../geometric/io.hpp"
#include "step.hpp"

using namespace positive;

template <int D> void screen_packet(const Geo &base, const Subcell &detail, const Grid<3> &packet) {
    Solver<D, true> model(base, &detail);
    for (auto &row : model.shown)
        for (auto &flag : row)
            flag = true;
    model.candidate = input<D>(packet);
    model.phase = 1;
    model.filter(model.stage);
    for (int s = 0; s < 2; s++) {
        const auto &b = model.pending[0][s];
        if (b.cells != N || b.node.count || b.defect > 1.e-12 || b.margin_error > 1.e-12)
            throw std::runtime_error("input check");
        for (int i = 0; i < nodes; i++) {
            int at = s * nodes + i;
            auto &a = model.stage[at];
            if (model.candidate[at][0] != a[0])
                throw std::runtime_error("charge mismatch");
            if constexpr (D == 3)
                if (!ladder::admissible<3>(ladder::decompose<3>(a)))
                    throw std::runtime_error("Gram");
        }
    }
    // A declined proposal must expose the entire raw state, even in
    // phase 3. An RHS inspection instead reports the state it used.
    model.phase = 3;
    model.candidate[0][0] = -1.;
    bool stopped = false;
    try {
        model.filter(model.stage);
    } catch (const Stop &bad) {
        stopped = bad.node == 0 && bad.s == 0 && &model.failure(model.stage) == &model.candidate &&
                  model.failure(model.stage)[0][0] == -1. && model.pending[2][0].node.count == 1;
    }
    if (!stopped)
        throw std::runtime_error("missing candidate rejection");
    model.proposing = false;
    if (&model.failure(model.candidate) != &model.stage)
        throw std::runtime_error("wrong stage");
    model.phase = 0;
    if (&model.failure(model.candidate) != &model.candidate)
        throw std::runtime_error("wrong output");
}

int cells() {
    Weights j;
    while (std::cin >> j[0]) {
        for (int i = 1; i < 8; i++)
            std::cin >> j[i];
        std::array<Row<3>, 8> sample;
        Cell a;
        for (int i = 0; i < 8; i++) {
            for (auto &v : sample[i])
                std::cin >> v;
            a[i] = ladder::low(sample[i]);
        }
        if (!std::cin)
            return 2;
        auto raw = a;
        Action r = limit(a, Chart(j), true);
        std::cout << std::setprecision(17) << int(r.domain) << " " << int(r.tier) << " "
                  << r.retained;
        if (r.tier != Failed && r.tier != None) {
            Budget balance;
            balance.record(0, 0, raw, a, j, r);
        }
        for (int i = 0; i < 8; i++) {
            ladder::set(sample[i], a[i]);
            double radius = 0;
            if (r.tier != Failed)
                cap(sample[i], radius);
            for (double v : sample[i])
                std::cout << " " << v;
        }
        std::cout << "\n";
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "cells")
        return cells();
    if (argc != 3)
        return 2;
    Geo g(M);
    Grid<3> p(2 * nodes);
    read_packet(argv[1], g, p);
    auto sub = chart(argv[2], argv[1]);
    measure<2>(g, p, &sub);
    measure<3>(g, p, &sub);
    screen_packet<2>(g, sub, p);
    screen_packet<3>(g, sub, p);
    std::cout << "positive checks passed " << Y << "\n";
}
