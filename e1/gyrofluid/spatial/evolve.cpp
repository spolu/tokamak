#include "io.hpp"

namespace spatial {
struct Screen {
    double n = 1.e30, t = 1.e30;
    int bad_gram = 0, faces = 0, corners = 0, actual_faces = 0, actual_corners = 0;
};
template <int D> Screen screen(const Grid<D> &f, const Grid<D> &z) {
    Screen result;
    for (int i = 0; i < 2 * nodes; i++) {
        result.n = std::min(result.n, z[i][0]);
        result.t = std::min({result.t, z[i][2], z[i][3]});
        if constexpr (D == 3)
            result.bad_gram += !ladder::admissible<D>(z[i]);
    }
    for (int base = 0; base < nodes; base += 8) {
        bool bad[8] = {};
        for (int s = 0; s < 2; s++) {
            V v[8];
            for (int j = 0; j < 8; j++)
                v[j] = ladder::low(f[base + j + s * nodes]);
            for (int k = 1; k <= 4; k *= 2)
                for (int j = 0; j < 8; j++)
                    if (!(j & k)) {
                        V a = v[j], b = v[j + k];
                        v[j] = a * near_weight + b * far_weight;
                        v[j + k] = b * near_weight + a * far_weight;
                    }
            for (int j = 0; j < 8; j++)
                bad[j] |= !positive(primitive(v[j]));
        }
        const bool fv = dual(base / 8, 0);
        for (bool value : bad) {
            result.corners += value;
            if (!fv)
                result.actual_corners += value;
        }
        for (int k = 1; k <= 4; k *= 2)
            for (int j = 0; j < 8; j++) {
                bool fail = false;
                for (int s = 0; s < 2; s++) {
                    int a = base + j + s * nodes;
                    V q = ladder::low(f[a]) * near_weight + ladder::low(f[a ^ k]) * far_weight;
                    fail |= !positive(primitive(q));
                }
                result.faces += fail;
                // FV sides expose a volume node. Remaining corner traces
                // in the collar are y extrapolations at fixed x,z nodes.
                if (!fv || k == 2)
                    result.actual_faces += fail;
                if (fv && k == 2)
                    result.actual_corners += fail;
            }
    }
    return result;
}
// One-sided amplitudes at every saved prefix, including stopped trajectories.
// The input is the full DG state; use only the y-odd and constant coefficients.
template <int D> void spectrum(std::ostream &o, int it, const Grid<D> &f, const Vec &phi) {
    for (int k : {7, 11, 22}) {
        if (k >= K)
            continue;
        double power[3] = {};
        C base[Y];
        for (int y = 0; y < Y; y++)
            base[y] = std::polar(1., -2 * PI * k * y / Y);
        for (int cell = 0; cell < M; cell++) {
            C modes[3] = {};
            double ref[3] = {};
            for (int y = 0; y < Y; y++) {
                double a[3] = {};
                for (int b = 0; b < 8; b++) {
                    int i = (cell * Y + y) * 8 + b;
                    double sign = (b & 2) ? 1. : -1.;
                    a[0] += f[i][0];
                    a[1] += sign * f[i][0];
                    a[2] += sign * phi[i];
                }
                for (int l = 0; l < 3; l++) {
                    if (!y)
                        ref[l] = a[l];
                    modes[l] += base[y] * (a[l] - ref[l]);
                }
            }
            for (int l = 0; l < 3; l++)
                power[l] += std::norm(modes[l]);
        }
        o << it << ',' << k;
        for (double p : power)
            o << ',' << std::sqrt(2 * p / M) / (8 * Y);
        o << std::endl;
    }
}
template <int D, bool Hybrid> struct Unfiltered : DG<D, Hybrid> {
    using DG<D, Hybrid>::DG;
    void report() const {}
    const Grid<D> &failure(const Grid<D> &f) const {
        return this->phase == 2 || this->phase == 3 ? this->stage : f;
    }
};
template <int D, bool Hybrid = false, template <int, bool> class Solver = Unfiltered>
int integrate(const Geo &geom, const Grid<3> &packet, int sub, double seconds, bool split = false,
              const Subcell *detail = nullptr) {
    auto f = input<D>(packet);
    Solver<D, Hybrid> model(geom, detail);
    model.pressure_split = split;
    const double dt = cs * seconds / sub;
    Ledger b;
    std::ofstream stream("trace.csv"), spec("modes.csv");
    spec << std::setprecision(17) << "step,k,ne,ne_y,phi_y\n";
    stream << std::setprecision(17)
           << "step,elapsed_us,min_n,min_T,bad_gram,bad_face,bad_corner,"
              "number_e,number_i,particle_e,particle_i,kinetic,field,delta_total,energy_error,heat_"
              "e,heat_i,"
              "injected,lost,source_phi,lost_phi,work,face_work,abs_face,field_work,asymmetry,"
              "recycled,gram_step,gram_stage,gram_node,gram_hits";
    if constexpr (Hybrid)
        stream << ",actual_face,actual_corner,dual_work,abs_dual,redistributed,pressure_split";
    stream << "\n";
    int it = 0;
    try {
        auto ref = model.totals(f);
        const double scale = ref.thermal + ref.field;
        dump("origin.f64", model.phi);
        for (; it <= sub; it++) {
            model.step = it;
            if (it == 0 || it == 1 || it == 5 || it % 50 == 0) {
                const auto t = model.totals(f);
                const auto flag = screen<D>(f, model.z);
                stream << it << ',' << seconds * 1.e6 * it / sub << ',' << flag.n << ',' << flag.t
                       << ',' << flag.bad_gram << ',' << flag.faces << ',' << flag.corners;
                for (int s = 0; s < 2; s++)
                    stream << ',' << t.n[s];
                for (int s = 0; s < 2; s++)
                    stream << ',' << (t.n[s] - ref.n[s] - b.n[s]) / ref.n[s];
                double change = t.thermal + t.field - scale;
                double err = change - b.injection + b.loss - b.source_phi + b.lost_phi;
                stream << ',' << t.thermal << ',' << t.field << ',' << change / scale << ','
                       << err / scale;
                for (double u : b.heat)
                    stream << ',' << u * p0;
                for (double u : {b.injection, b.loss, b.source_phi, b.lost_phi, b.work, b.face_work,
                                 b.absolute_face, b.field_work, b.asymmetry})
                    stream << ',' << u / scale;
                stream << ',' << b.recycled / ref.n[1] << ',' << model.gram_step << ','
                       << model.gram_stage << ',' << model.gram_node << ',' << model.gram_hits;
                if constexpr (Hybrid)
                    stream << ',' << flag.actual_faces << ',' << flag.actual_corners << ','
                           << b.dual_work / scale << ',' << b.dual_absolute / scale << ','
                           << b.redistributed / scale << ',' << int(split);
                stream << std::endl;
                spectrum<D>(spec, it, f, model.phi);
                if (!stream || !spec)
                    throw std::runtime_error("trace error");
                std::cout << "step " << it << " min n,T " << flag.n << " " << flag.t << " traces "
                          << flag.faces << " " << flag.corners << std::endl;
            }
            if (it < sub)
                model.advance(f, dt, b);
        }
        dump("final.f64", f);
        dump("potential.f64", model.phi);
        model.report();
        std::cout << "complete " << sub << std::endl;
        return 0;
    } catch (const Stop &err) {
        model.report();
        std::cout << "gram " << model.gram_step << " " << model.gram_stage << " " << model.gram_node
                  << " " << model.gram_hits << std::endl;
        std::cout << std::setprecision(17) << "STOP " << it << " " << model.phase << " "
                  << err.reason << " " << err.s << " " << err.node << " " << err.v.n << " "
                  << err.v.m << " " << err.v.h << " " << err.v.p << std::endl;
        dump("failure.f64", model.failure(f));
        return 3;
    }
}
} // namespace spatial

template <bool Hybrid, template <int, bool> class Solver = spatial::Unfiltered>
int evolution(int argc, char **argv, const spatial::Subcell *detail = nullptr) {
    if (argc != (Hybrid ? 6 : 5))
        return 2;
    bool split = Hybrid && std::string(argv[5]) == "pressure";
    if (Hybrid && !split && std::string(argv[5]) != "equal")
        return 2;
    using namespace spatial;
    int order = std::stoi(argv[2]), sub = std::stoi(argv[3]);
    double seconds = std::stod(argv[4]);
    if ((sub != 1000 && sub != 2000) || !(1.98e-6 < seconds && seconds < 2.02e-6))
        return 2;
    Geo g(M);
    Grid<3> p(2 * nodes);
    read_packet(argv[1], g, p);
    if (order == 4)
        return integrate<2, Hybrid, Solver>(g, p, sub, seconds, split, detail);
    if (order == 6)
        return integrate<3, Hybrid, Solver>(g, p, sub, seconds, split, detail);
    return 2;
}
#ifndef GF_EVOLVE_LIBRARY
int main(int argc, char **argv) { return evolution<false>(argc, argv); }
#endif
