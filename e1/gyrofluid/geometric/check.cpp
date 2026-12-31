#define GF_CHECK_LIBRARY
#include "../limiter/check.cpp"
#include "io.hpp"

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    Geo g(M);
    Grid<3> p(2 * nodes);
    read_packet(argv[1], g, p);
    auto detail = chart(argv[2], argv[1]);
    measure<2>(g, p, &detail);
    measure<3>(g, p, &detail);
    std::cout << "geometric checks passed " << Y << "\n";
}
