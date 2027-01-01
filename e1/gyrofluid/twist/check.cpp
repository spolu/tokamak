// Static admission only: return the complete z edge list and two successive solves.
#include "connection.hpp"
#include "../geometric/io.hpp"

int main(int argc, char **argv) {
    using namespace spatial;
    if (argc != 4 || std::string(argv[3]).size() != 1)
        return 2;
    Geo base(M);
    Grid<3> packet(2 * nodes);
    read_packet(argv[1], base, packet);
    auto detail = chart(argv[2], argv[1]);
    DG<2, true> model(base, &detail);
    twist::configure(model, *argv[3]);
    std::cout << std::setprecision(17);
    for (auto e : model.edges[2])
        std::cout << e.left << " " << e.right << " " << e.fraction << "\n";
    for (int i = 0; i < 2; i++) {
        Vec charge(nodes), phi(nodes);
        std::cin.read(reinterpret_cast<char *>(charge.data()), nodes * sizeof(double));
        if (!std::cin)
            return 2;
        model.potential.solve(charge, phi);
        std::cout.write(reinterpret_cast<const char *>(phi.data()), nodes * sizeof(double));
    }
    return !std::cout || std::cin.peek() != EOF;
}
