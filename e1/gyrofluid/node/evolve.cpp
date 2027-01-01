// Change only the field connection; keep the full-duration buffered solver.
#define GF_INNER_LIBRARY
#include "../inner/evolve.cpp"
#include "../twist/connection.hpp"

int main(int argc, char **argv) {
    if (argc != 7)
        return 2;
    std::string scheme = argv[4];
    int sub = std::stoi(argv[5]), limit = std::stoi(argv[6]);
    if ((scheme != "C" && scheme != "N") || (sub != 1000 && sub != 2000) || limit < 0 ||
        limit > 9000)
        return 2;
    return inner::solve(argv[1], argv[2], argv[3], true, sub, limit, true, false, twist::configure,
                        scheme[0]);
}
