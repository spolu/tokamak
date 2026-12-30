// Diagnostic only. Evaluate, but never continue, a failed trial's last state.
#define GF_TEST
#include "four.cpp"

int main(int argc, char **argv) {
    using namespace gf;
    if (argc != 7) {
        std::cerr << "probe INPUT FAILURE SPECIES X Y Z\n";
        return 2;
    }
    int s = std::stoi(argv[3]), x = std::stoi(argv[4]), y = std::stoi(argv[5]),
        z = std::stoi(argv[6]);
    if (s < 0 || s >= 2 || x < 0 || x >= X || y < 0 || y >= Y || z < 0 || z >= Z)
        return 2;
    int i = at(x, y, z), j = s * N + i;
    Geo g(M);
    Field f(2 * N), stage(2 * N), before(2 * N), after(2 * N);
    std::ifstream in(argv[1], std::ios::binary);
    read(in, g, f);
    std::ifstream failure(argv[2], std::ios::binary);
    for (auto *target : {&f, &stage})
        failure.read(reinterpret_cast<char *>(target->data()), target->size() * sizeof(V));
    if (!failure || failure.peek() != EOF)
        throw std::runtime_error("failure packet");
    Model m(g, .5, 1.);
    m.rhs(f, before);
    m.share = true;
    m.rhs(f, after);
    V a = primitive(f[j]);
    auto rate = [&](V d) { return 2 * (d.h - d.p - a.m * d.m + .5 * a.m * a.m * d.n) / a.n; };
    const auto &w = m.work[j];
    double k = 2 / (a.n * g[i / Y].j);
    // Compare the reported failed first SSPRK stage, allowing for DFT roundoff.
    V check = f[j] + before[j] * (cs * 2.e-6 / 250);
    V err = check - stage[j];
    bool first =
        std::max({std::abs(err.n), std::abs(err.m), std::abs(err.h), std::abs(err.p)}) < 1.e-10;
    std::cout << std::setprecision(15)
              << "first_stage,n,u,Tpar,Tperp,stage_Tpar,face_rate,electric,magnetic,acceleration,"
                 "physical,residual,shared_rate\n"
              << first << ',' << a.n << ',' << a.m << ',' << a.h << ',' << a.p << ','
              << primitive(stage[j]).h << ',' << rate(before[j]) << ',' << k * w.electric << ','
              << k * w.magnetic << ',' << k * w.acceleration << ',' << k * w.physical << ','
              << k * w.defect() << ',' << rate(after[j]) << '\n';
}
