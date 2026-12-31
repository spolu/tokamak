#include "poisson.hpp"

// Synthetic test wire: x,z geometry, then x,z,y,Gauss charge arrays.
int main() {
    gf::Geo g(gf::M);
    gf::Vec charge(8 * gf::N), phi(8 * gf::N);
    if (!std::cin.read(reinterpret_cast<char *>(g.data()), g.size() * sizeof(gf::Geometry)))
        return 1;
    spatial::Poisson field(g);
    while (std::cin.peek() != EOF) {
        if (!std::cin.read(reinterpret_cast<char *>(charge.data()), charge.size() * sizeof(double)))
            return 1;
        field.solve(charge, phi);
        if (!std::cout.write(reinterpret_cast<const char *>(phi.data()),
                             phi.size() * sizeof(double)))
            return 1;
    }
}
