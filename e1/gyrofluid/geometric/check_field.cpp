#include "../spatial/poisson.hpp"

// Native f64: (x,z,20), (x,z,8,20), (x,z-face,3), then charge/phi (x,z,y,8).
template <typename T> void load(const char *path, std::vector<T> &values) {
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(T));
    if (!in || in.peek() != EOF)
        throw std::runtime_error("invalid field input size");
}

int main(int argc, char **argv) try {
    if (argc != 6) {
        std::cerr << "check_field BASE_GEOMETRY.bin NODAL.bin METRIC.bin CHARGE.bin PHI.bin\n";
        return 2;
    }
    gf::Geo base(gf::M), nodal(8 * gf::M);
    gf::Vec metric(3 * gf::X * (gf::Z + 1)), charge(8 * gf::N), phi(8 * gf::N);
    load(argv[1], base);
    load(argv[2], nodal);
    load(argv[3], metric);
    load(argv[4], charge);
    spatial::Poisson field(base, &nodal, &metric);
    field.solve(charge, phi);
    std::ofstream out(argv[5], std::ios::binary);
    out.write(reinterpret_cast<const char *>(phi.data()), phi.size() * sizeof(double));
    out.close();
    if (!out)
        throw std::runtime_error("field write error");
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
