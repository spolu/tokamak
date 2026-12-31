#pragma once
#include "../spatial/io.hpp"

namespace spatial {
// The static packet starts with an exact copy of the original chart.
// Fail closed if a shape or coefficient layout was swapped.
inline Subcell chart(const char *path, const char *initial) {
    std::ifstream src(path, std::ios::binary), packet(initial, std::ios::binary);
    std::vector<char> base(M * sizeof(Geometry)), expected(base.size());
    src.read(base.data(), base.size());
    packet.read(expected.data(), expected.size());
    if (!packet || !src || base != expected)
        throw std::runtime_error("static geometry identity");
    Subcell detail;
    src.read(reinterpret_cast<char *>(detail.point.data()), detail.point.size() * sizeof(Geometry));
    src.read(reinterpret_cast<char *>(detail.metric.data()), detail.metric.size() * sizeof(double));
    if (!src || src.peek() != EOF)
        throw std::runtime_error("geometry length");
    for (int cell = 0; cell < M; cell++) {
        double mean = 0;
        Geometry prior;
        std::copy_n(base.data() + cell * sizeof(Geometry), sizeof(Geometry),
                    reinterpret_cast<char *>(&prior));
        for (int b = 0; b < 8; b++) {
            const auto &v = detail.point[8 * cell + b];
            if (!(v.j > 0 && v.b > 0 && v.line > 0 && v.core[0] == prior.core[0] &&
                  v.core[1] == prior.core[1] && v.recycle == prior.recycle))
                throw std::runtime_error("transport geometry");
            mean += v.j / 8;
            double values[20];
            std::copy_n(reinterpret_cast<const char *>(&v), sizeof(v),
                        reinterpret_cast<char *>(values));
            for (double value : values)
                if (!std::isfinite(value))
                    throw std::runtime_error("nonfinite geometry");
        }
        if (!(std::abs(mean - prior.j) < 1.e-12 * prior.j))
            throw std::runtime_error("volume mismatch");
    }
    return detail;
}
} // namespace spatial
