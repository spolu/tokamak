// Why did the native PT starts lose positive parallel temperature?
// Initial RHS only. No time evolution or positivity modification.
#include "io.hpp"

using namespace spatial;
template <int D, bool Hybrid = false>
void inspect(const Geo &g, const Grid<3> &packet, int y, int side = 1, bool split = false,
             const Subcell *field = nullptr, const Subcell *motion = nullptr,
             const char *label = nullptr) {
    DG<D, Hybrid> m(g, field, motion);
    m.pressure_split = split;
    auto f = input<D>(packet);
    // Outer z Gauss point of the first open cell. Same local x,y,z
    // quadrature index across orders and resolutions.
    const int cell = at(LCFS, y, side > 0 ? Z - 1 : 0), index = 8 * cell + (side > 0 ? 4 : 0);
    m.rhs(f);
    const auto &h0 = m.point(index);
    V v = primitive(ladder::low(f[index]));
    auto total = ladder::low(m.rate[index]) * h0.j;
    auto clear = [&]() { std::fill(m.rate.begin(), m.rate.end(), Row<D>{}); };
    clear();
    Loss core, wall;
    Ledger b;
    m.species(0, f, b, core, wall);
    auto transport = ladder::low(m.rate[index]);
    auto coll = total - transport;
    clear();
    Loss sink;
    m.boundary(0, 2, cell, side, f, sink);
    V sheath = ladder::low(m.rate[index]);
    auto derivative = [&](V r) {
        return (2 * (r.h - r.p) - 2 * v.m * r.m + (v.m * v.m - v.h) * r.n) / v.n * cs * 1.e-6 /
               h0.j;
    };
    auto print = [&](const char *component, V r) {
        double w = cs * 1.e-6 / (h0.j * v.n);
        if (label)
            std::cout << label << ",";
        if constexpr (Hybrid)
            std::cout << side << "," << int(split) << ",";
        std::cout << ladder::count(D) << "," << y << "," << component << "," << v.n << "," << v.h
                  << "," << 2 * w * (r.h - r.p) << "," << -2 * w * v.m * r.m << ","
                  << (v.m * v.m - v.h) * w * r.n << "," << derivative(r) << "\n";
    };
    print("total", total);
    print("collisions_sources", coll);
    print("sheath", sheath);
    V residual = transport - sheath;
    for (int k = 0; k < 3; k++) {
        clear();
        m.interior(0, k, f, b);
        V full = ladder::low(m.rate[index]);
        residual -= full;
        for (auto &face : m.faces[k])
            face.wave = 0.;
        clear();
        m.interior(0, k, f, b);
        V centered = ladder::low(m.rate[index]);
        print(k == 0 ? "x_flux" : k == 1 ? "y_flux" : "z_flux", centered);
        print(k == 0 ? "x_penalty" : k == 1 ? "y_penalty" : "z_penalty", full - centered);
    }
    // Independent local field-work and force expression.
    const auto &d = m.drift[index];
    const auto &F = m.faces;
    const auto a = ladder::complete<D>(m.z[index]);
    V forces = {};
    for (int k = 0; k < 3; k++)
        if (!Hybrid || !dual(cell, k))
            forces.h += d.grad[k] * F[k][index].flux[0];
    forces.p = F[0][index].flux[3] * h0.lr + F[2][index].flux[3] * h0.lz;
    forces.m = velocity(0) * h0.line * (a[0] * d.grad[2] - h0.lz * a[3]) - d.curv_phi * a[1] +
               d.curv_B * a[5];
    if (std::abs(derivative(forces - residual)) > 1.e-9)
        throw std::runtime_error("thermal rate");
    print("forces", forces);
}
#ifndef GF_THERMAL_LIBRARY
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    Geo g(M);
    Grid<3> p(2 * nodes);
    read_packet(argv[1], g, p);
    std::cout << std::setprecision(17)
              << "moments,y,component,n,Tpar,energy,flow,density,rate_per_us\n";
    inspect<2>(g, p, 0);
    inspect<3>(g, p, 0);
}
#endif
