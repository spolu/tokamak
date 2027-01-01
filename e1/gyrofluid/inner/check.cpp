// Static fixtures only. No time evolution or boundary conditions.
#include "project.hpp"
#include <iomanip>
int main() {
    using namespace inner;
    std::cout << std::setprecision(17);
    int mode;
    while (std::cin >> mode) {
        Weights j;
        Pair a, b;
        for (auto &weight : j)
            std::cin >> weight;
        for (auto &c : a)
            for (V &q : c)
                std::cin >> q.n >> q.m >> q.h >> q.p;
        if (!std::cin || mode < 0 || mode > 2)
            return 2;
        try {
            auto result = project(a, b, Rule(mode != 0, j, mode == 2));
            std::cout << "ok " << result.lines << " " << result.density << " " << result.energy
                      << " " << result.joint << " " << result.gauss_bad << " " << result.beta << " "
                      << result.charge_error << " " << result.line_error << " "
                      << result.cell_error;
            for (const auto &c : b)
                for (auto q : c)
                    std::cout << " " << q.n << " " << q.m << " " << q.h << " " << q.p;
            std::cout << "\n";
        } catch (const Reject &e) {
            std::cout << "reject " << e.why << " " << e.species << " " << e.index << "\n";
        }
    }
    return std::cin.eof() ? 0 : 2;
}
