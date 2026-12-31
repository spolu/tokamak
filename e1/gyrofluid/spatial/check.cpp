#include "io.hpp"

using namespace spatial;
void verify(double a, double b, double tol = 3.e-10) {
    if (!(std::abs(a - b) <= tol * (1 + std::abs(b)))) {
        std::cerr << std::setprecision(17) << "check failed " << a << " vs " << b << std::endl;
        throw std::runtime_error("DG check failed");
    }
}
template <int D> void check(const Geo &g, const Grid<3> &p) {
    DG<D> model(g);
    auto f = input<D>(p);
    auto b = model.rhs(f);
    long double dn[2] = {}, dh = 0;
    for (int i = 0; i < nodes; i++) {
        const double w = cell_node * g[i / (8 * Y)].j;
        for (int s = 0; s < 2; s++) {
            dn[s] += w * model.rate[s * nodes + i][0];
            dh += w * model.rate[s * nodes + i][2];
        }
    }
    for (int s = 0; s < 2; s++)
        verify(dn[s], b.n[s]);
    verify(dh, b.work + b.injection - b.loss);
    verify(b.work + b.field_work, b.source_phi - b.lost_phi);
    // Verify the exact derivative of the diagnostic field energy without assuming reciprocity.
    const double eps = 1.e-7;
    Vec moved(nodes), electric(nodes);
    for (int i = 0; i < nodes; i++)
        moved[i] = model.charge[i] + eps * model.charge_rate[i];
    model.potential.solve(moved, electric);
    double change = 0;
    for (int i = 0; i < nodes; i++) {
        double w = cell_node * g[i / (8 * Y)].j;
        change += .5 * w *
                  ((moved[i] * electric[i] - model.charge[i] * model.phi[i]) / eps -
                   eps * model.charge_rate[i] * model.dphi[i]);
    }
    verify(change, b.field_work + b.asymmetry, 2.e-8);
    // Evaluate a spatially nonconstant central heat flux at degree three.
    auto z = model.z[0];
    if constexpr (D == 3) {
        z[4] = .03;
        z[5] = .02;
    }
    double t = D == 3 ? .03 : 0., h0 = D == 3 ? .02 : 0.;
    const auto v = ladder::low(z);
    const auto flux = transport<D>(ladder::complete<D>(z), .1, 2., -.3, .06);
    const auto ref = physical(v, .1, 2., -.3, .06, v.n * t, v.n * h0).f;
    verify(ref.n, flux[0]);
    verify(ref.m, flux[1]);
    verify(ref.h, flux[2]);
    verify(ref.p, flux[3]);
}
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    Geo g(M);
    Grid<3> p(2 * nodes);
    read_packet(argv[1], g, p);
    for (int k = 0; k < 3; k++) {
        Vec a(nodes);
        for (int i = 0; i < nodes; i++)
            a[i] = (i & (1 << k) ? 1 : -1) * spatial::h[k] / (2 * rt3);
        for (int j = 0; j < 4; j++) {
            int u = line(0, k, j), v = u + (1 << k);
            verify(derivative(a, u, k), 1.);
            verify(trace(a, u, v), -.5 * spatial::h[k]);
            verify(trace(a, v, u), .5 * spatial::h[k]);
            verify(2 * (near_weight - far_weight), 2 * rt3);
        }
    }
    check<2>(g, p);
    check<3>(g, p);
    std::cout << "spatial checks passed " << Y << "\n";
}
