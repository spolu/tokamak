#define GF_EVOLVE_LIBRARY
#include "../spatial/evolve.cpp"
#include "../geometric/io.hpp"
#include "step.hpp"

int main(int argc, char **argv) {
    if (argc != 7)
        return 2;
    auto detail = spatial::chart(argv[6], argv[1]);
    return evolution<true, positive::Solver>(argc - 1, argv, &detail);
}
