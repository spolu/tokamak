// Snapshot decomposition. No subsequent measurements or evolution.
#define GF_THERMAL_LIBRARY
#include "../spatial/thermal.cpp"
#include "io.hpp"

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    Geo g(M);
    Grid<3> p(2 * nodes);
    read_packet(argv[1], g, p);
    auto detail = chart(argv[2], argv[1]);
    std::cout
        << std::setprecision(17)
        << "variant,side,weighted,moments,y,component,n,Tpar,energy,flow,density,rate_per_us\n";
    for (int k = 0; k < 4; k++) {
        const Subcell *field = k & 1 ? &detail : nullptr, *motion = k & 2 ? &detail : nullptr;
        const char *label[] = {"legacy", "field", "transport", "coupled"};
        for (int side : {-1, 1})
            for (bool split : {false, true}) {
                inspect<2, true>(g, p, 0, side, split, field, motion, label[k]);
                inspect<3, true>(g, p, 0, side, split, field, motion, label[k]);
            }
    }
}
