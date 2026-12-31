#define GF_EVOLVE_LIBRARY
#include "../spatial/evolve.cpp"
#include "io.hpp"

int main(int argc, char **argv) {
    if (argc != 7)
        return 2;
    auto detail = spatial::chart(argv[6], argv[1]);
    return evolution<true>(argc - 1, argv, &detail);
}
