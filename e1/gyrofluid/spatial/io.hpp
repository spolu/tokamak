#pragma once
#include "dg.hpp"
#include <iomanip>

namespace spatial {
inline void read_packet(const char *path, Geo &g, Grid<3> &packet) {
    std::ifstream src(path, std::ios::binary);
    src.read(reinterpret_cast<char *>(g.data()), M * sizeof(Geometry));
    src.read(reinterpret_cast<char *>(packet.data()), 2 * nodes * sizeof(Row<3>));
    if (!src || src.peek() != EOF)
        throw std::runtime_error("invalid packet");
}
template <typename T> void dump(const char *path, const std::vector<T> &a) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(a.data()), a.size() * sizeof(T));
    out.close();
    if (!out)
        throw std::runtime_error("write error");
}
template <int D> Grid<D> input(const Grid<3> &packet) {
    Grid<D> f(2 * nodes);
    for (int i = 0; i < 2 * nodes; i++)
        f[i] = ladder::lift<D>(packet[i]);
    return f;
}
} // namespace spatial
