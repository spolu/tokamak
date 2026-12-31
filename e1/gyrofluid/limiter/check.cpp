// No time advancement. Local impulse tests and full-grid balances for each input.
#include "../spatial/io.hpp"

using namespace spatial;
void verify(double a, double b, double tol = 3.e-10) {
    if (!(std::abs(a - b) <= tol * (1 + std::abs(b)))) {
        std::cerr << std::setprecision(17) << a << " vs " << b << std::endl;
        throw std::runtime_error("hybrid check failed");
    }
}
template <int D>
void measure(const Geo &g, const Grid<3> &packet, const Subcell *detail = nullptr) {
    const auto f = input<D>(packet);
    DG<D, true> model(g, detail);
    auto mass = [&](int i) {
        const int xz = i / (8 * Y);
        return cell_node * (detail ? detail->point[8 * xz + i % 8].j : g[xz].j);
    };
    auto b = model.rhs(f);
    long double dn[2] = {}, dh = 0;
    for (int i = 0; i < nodes; i++) {
        const double w = mass(i);
        for (int s = 0; s < 2; s++) {
            dn[s] += w * model.rate[s * nodes + i][0];
            dh += w * model.rate[s * nodes + i][2];
        }
    }
    for (int s = 0; s < 2; s++)
        verify(dn[s], b.n[s]);
    verify(dh, b.work + b.injection - b.loss);
    verify(b.work + b.field_work, b.source_phi - b.lost_phi);
    if (!(std::abs(b.dual_work) <= b.dual_absolute + 1e-14 &&
          b.dual_absolute <= b.absolute_face + 1e-14))
        throw std::runtime_error("invalid work ledger");
    const double eps = 1.e-7;
    Vec moved(nodes), electric(nodes);
    for (int i = 0; i < nodes; i++)
        moved[i] = model.charge[i] + eps * model.charge_rate[i];
    model.potential.solve(moved, electric);
    double change = 0;
    for (int i = 0; i < nodes; i++) {
        double w = mass(i);
        change += .5 * w *
                  ((moved[i] * electric[i] - model.charge[i] * model.phi[i]) / eps -
                   eps * model.charge_rate[i] * model.dphi[i]);
    }
    verify(change, b.field_work + b.asymmetry, 2.e-8);
    // Compare the entire initial density RHS, excluding the spatially
    // uniform-in-y source rates which can depend on wall losses.
    {
        DG<D> original(g, detail);
        original.rhs(f);
        for (int s = 0; s < 2; s++)
            for (int x = 0; x < LCFS - 2; x++)
                for (int z = 0; z < Z; z++)
                    for (int i = 0; i < 8; i++) {
                        int base = s * nodes + 8 * at(x, 0, z) + i;
                        double offset = model.rate[base][0] - original.rate[base][0];
                        for (int y = 1; y < Y; y++) {
                            int a = base + 8 * y;
                            verify(model.rate[a][0] - original.rate[a][0], offset, 5.e-12);
                        }
                    }
    }
    // Same instantaneous state and thermal lift. Only the local kinetic
    // energy allocation can differ between pressure and equal work schemes.
    auto unstaggered = model.rate;
    model.pressure_split = true;
    auto w = model.rhs(f);
    verify(w.work, b.work);
    long double delta = 0;
    for (int i = 0; i < 2 * nodes; i++) {
        for (int j = 0; j < model.width; j++)
            if (j != 2)
                verify(model.rate[i][j], unstaggered[i][j], 1.e-14);
        delta += mass(i % nodes) * (model.rate[i][2] - unstaggered[i][2]);
    }
    verify(delta, 0);
    // A transfer across any one interface must simultaneously conserve
    // particles and cancel charge work, including a mixed-order face.
    const int left = 8 * at(LCFS - 2, 0, 3) + 1, right = 8 * at(LCFS - 1, 0, 3);
    for (int j = 0; j < 3; j++) {
        int a = j == 0 ? left : j == 1 ? right : right + 1;
        int c = j == 0 ? right : j == 1 ? right + 1 : 8 * at(LCFS, 0, 3);
        model.phi[a] = -.3;
        model.phi[c] = .5;
        if (!j)
            model.phi[a ^ 1] = .9;
        for (int s = 0; s < 2; s++) {
            std::fill(model.rate.begin(), model.rate.end(), Row<D>{});
            Ledger now;
            if (!j)
                model.template paired<false, true>(s, 0, a, c, .37, f, now);
            else
                model.template paired<true, true>(s, 0, a, c, .37, f, now);
            double charge = 0, total = 0;
            for (int pos : {a, c, j ? -1 : a ^ 1}) {
                if (pos < 0)
                    continue;
                const auto &r = model.rate[s * nodes + pos];
                charge += r[0];
                total += r[2] + (s ? 1 : -1) * model.phi[pos] * r[0];
            }
            verify(charge, 0);
            verify(total, 0);
            verify(now.face_work, now.dual_work);
        }
    }
    // One dual face: with zero central number flux the electric work
    // splits the Joule debit in proportion to the two nodal pressures.
    {
        int u = right, v = right + 1;
        auto pair = f;
        pair[u] = ladder::inject<D>(1.);
        pair[v] = ladder::inject<D>(2.);
        for (auto &q : pair[v])
            q *= 2.;
        model.inspect(pair);
        model.faces[0][u] = {Row<D>{}, 2.};
        model.faces[0][v] = {Row<D>{}, 2.};
        model.phi[u] = 0.;
        model.phi[v] = .5;
        std::fill(model.rate.begin(), model.rate.end(), Row<D>{});
        Ledger now;
        model.template paired<true, true>(0, 0, u, v, 1., pair, now);
        double energy = -2 * (pair[v][2] - pair[u][2]) / dx;
        double debit = -1. / dx;
        verify(model.rate[u][2] + energy, .2 * debit);
        verify(model.rate[v][2] - energy, .8 * debit);
        verify(now.redistributed, .3 * std::abs(debit) * cell_node);
        model.inspect(f);
    }
    // A constant field with matching adjacent traces must have zero
    // transport inside a dual pair, across the seam and for interior DG.
    auto uniform = f;
    for (auto &u : uniform)
        u = ladder::inject<D>(1.);
    for (int k = 0; k < 3; k++) {
        for (auto &face : model.faces[k]) {
            face.wave = 2.;
            face.flux = ladder::inject<D>(.75);
        }
        std::fill(model.phi.begin(), model.phi.end(), 0.);
        std::fill(model.rate.begin(), model.rate.end(), Row<D>{});
        Ledger now;
        model.interior(0, k, uniform, now);
        for (int x = 1; x < X - 1; x++)
            for (int z = 1; z < Z - 1; z++)
                for (int i = 0; i < 8; i++)
                    for (double r : model.rate[8 * at(x, 0, z) + i])
                        verify(r, 0, 2.e-12);
    }
    // Affine potential, constant perpendicular number flux (1,-1,0).
    // For electrons, volume y work cancels x work locally, not merely in
    // the integral. The DG side must receive none of the seam drop.
    for (int x = 0; x < X; x++)
        for (int y = 0; y < Y; y++)
            for (int z = 0; z < Z; z++)
                for (int n = 0; n < 8; n++) {
                    const int i = 8 * at(x, y, z) + n;
                    model.phi[i] = (x + .5 + ((n & 1) ? 1 : -1) * .5 / rt3) * dx +
                                   (y + .5 + ((n & 2) ? 1 : -1) * .5 / rt3) * dy;
                    model.faces[0][i].flux[0] = 1.;
                    model.faces[1][i].flux[0] = -1.;
                }
    model.inspect(uniform);
    for (bool split : {false, true}) {
        model.pressure_split = split;
        std::fill(model.rate.begin(), model.rate.end(), Row<D>{});
        for (int i = 0; i < nodes; i++)
            model.rate[i][2] = dual(i / 8, 0) ? -1. : 0.;
        Ledger now;
        model.interior(0, 0, uniform, now);
        model.interior(0, 1, uniform, now);
        for (int x = 1; x < X - 1; x++)
            for (int i = 0; i < 8; i++) {
                verify(model.rate[8 * at(x, 1, 1) + i][2], 0., 2.e-12);
            }
    }
}
#ifndef GF_CHECK_LIBRARY
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    Geo g(M);
    Grid<3> p(2 * nodes);
    read_packet(argv[1], g, p);
    measure<2>(g, p);
    measure<3>(g, p);
    std::cout << "limiter checks passed " << Y << "\n";
}
#endif
