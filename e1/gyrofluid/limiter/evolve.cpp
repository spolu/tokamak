// Same stages, trace cadence and on-disk diagnostics, new spatial operator.
#define GF_EVOLVE_LIBRARY
#include "../spatial/evolve.cpp"

int main(int argc, char **argv) { return evolution<true>(argc, argv); }
