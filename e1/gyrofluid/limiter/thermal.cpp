// Snapshot only: same chain-rule budget as the previous DG experiment.
#define GF_THERMAL_LIBRARY
#include "../spatial/thermal.cpp"

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    Geo g(M);
    Grid<3> p(2 * nodes);
    read_packet(argv[1], g, p);
    std::cout << std::setprecision(17)
              << "side,weighted,moments,y,component,n,Tpar,energy,flow,density,rate_per_us\n";
    for (int side : {-1, 1}) {
        for (bool split : {false, true}) {
            inspect<2, true>(g, p, 0, side, split);
            inspect<3, true>(g, p, 0, side, split);
        }
    }
}
