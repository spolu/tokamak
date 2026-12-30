// Evaluate the last accepted state of a failed shared-work case; no trajectory reset.
#define GF_TEST
#include "four.cpp"

int main(int argc, char **argv) {
    using namespace gf;
    if (argc != 7) {
        std::cerr << "sheath_check INPUT FAILURE X Y Z SUBSTEPS\n";
        return 2;
    }
    int x = std::stoi(argv[3]), y = std::stoi(argv[4]), z = std::stoi(argv[5]),
        ns = std::stoi(argv[6]);
    if (x < LCFS || x >= X || y < 0 || y >= Y || (z != 0 && z != Z - 1) || ns < 1)
        return 2;
    int i = at(x, y, z);
    Geo g(M);
    Field f(2 * N), stage(2 * N), rhs(2 * N);
    std::ifstream in(argv[1], std::ios::binary);
    read(in, g, f);
    std::ifstream failure(argv[2], std::ios::binary);
    for (auto *target : {&f, &stage})
        failure.read(reinterpret_cast<char *>(target->data()), target->size() * sizeof(V));
    if (!failure || failure.peek() != EOF)
        throw std::runtime_error("failure packet");
    Model m(g, .5, 1., true);
    V a = primitive(f[i]), b = primitive(f[N + i]);
    double dt = cs * 2.e-6 / ns;
    std::cout << std::setprecision(15)
              << "n,Tpar,Tperp,phi_cell,phi_face,dt_nu,loss_face,loss_path,Tpar_face,Tpar_path,"
                 "Tpar_saved\n";
    m.rhs(f, rhs);
    V trial = primitive(f[i] + rhs[i] * dt);
    double center = m.phi[i], edge = m.planes.real[face(x, y, z ? Z : 0)];
    double vt = scalar(a);
    double nu_dt = dt * (nu(mu, mu, a.n, vt, vt) + nu(mu, 1, b.n, vt, scalar(b)));
    V flux = sheath(a, edge, -1, z ? 1 : -1, 1.),
      path = orbit_sheath(a, center, edge, -1, z ? 1 : -1, 1.);
    m.orbit = true;
    m.rhs(f, rhs);
    V revised = primitive(f[i] + rhs[i] * dt);
    std::cout << a.n << ',' << a.h << ',' << a.p << ',' << center << ',' << edge << ',' << nu_dt
              << ',' << flux.n << ',' << path.n << ',' << trial.h << ',' << revised.h << ','
              << primitive(stage[i]).h << '\n';
}
