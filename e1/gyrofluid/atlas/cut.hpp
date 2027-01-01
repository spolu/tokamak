#pragma once
#include "../spatial/dg.hpp"

namespace atlas {
using namespace spatial;
// Eight conserved cell means at z=8 and the potential at z=7,8,9.
// Average before forming temperatures. No wall, density or sign exclusions here.
inline double save(std::ostream &out, const Grid<2> &f, const Vec &phi) {
    double power = 0;
    for (int x = 0; x < X; x++)
        for (int z = 0; z < Z; z++) {
            double ring[Y]{}, mean = 0;
            for (int y = 0; y < Y; y++) {
                const int i = 8 * gf::at(x, y, z);
                double data[11]{};
                for (int b = 0; b < 8; b++) {
                    ring[y] += f[i + b][0] / 8;
                    if (z == 8) {
                        for (int s = 0; s < 2; s++)
                            for (int l = 0; l < 4; l++)
                                data[4 * s + l] += f[i + b + s * nodes][l] / 8;
                        for (int u = -1; u <= 1; u++)
                            data[9 + u] += phi[i + b + 8 * Y * u] / 8;
                    }
                }
                mean += ring[y] / Y;
                if (z == 8)
                    out.write(reinterpret_cast<const char *>(data), sizeof(data));
            }
            for (double v : ring)
                power += (v - mean) * (v - mean);
        }
    out.flush();
    if (!out)
        throw std::runtime_error("midplane output");
    return std::sqrt(power / N);
}
} // namespace atlas
