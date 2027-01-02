#pragma once
#include "../spatial/poisson.hpp"

namespace projected {
// Source data are upper-plane continuous Q1 nodes. Integrate their translates
// against the four orthogonal receiver tests and evaluate at receiver corners.
// A common row of weights per radial cell serves every binormal translation.
struct Stencil {
    static constexpr int Y = gf::Y;
    double w[4][2][Y]{};
    static double shift(int x) {
        constexpr double radius = .23018279736;
        double r = (radius + x * gf::dx - .04) / radius;
        return 1.5 * (1.2 + 1.4 * r * r) * Y;
    }
    void build(double lo, double hi) {
        // Split x whenever the donor index changes at the left y boundary.
        std::vector<double> cuts{0., 1.};
        for (int j = int(std::floor(std::min(lo, hi))) + 1; j < std::max(lo, hi); ++j)
            cuts.push_back((j - lo) / (hi - lo));
        std::sort(cuts.begin(), cuts.end());
        const double g = std::sqrt(.6);
        const double xx[] = {-g, 0., g}, ww[] = {5. / 9, 8. / 9, 5. / 9};
        for (size_t j = 1; j < cuts.size(); ++j) {
            double a = cuts[j - 1], b = cuts[j];
            // After integrating the quadratic in y, the integrand in x has
            // degree at most five, including the moving integration bounds.
            for (int i = 0; i < 3; ++i) {
                double x = (a + b + (b - a) * xx[i]) / 2;
                double s = lo + x * (hi - lo);
                int p = int(std::floor(s));
                double f = s - p;
                for (int second : {0, 1}) {
                    double l = second ? 1 - f : 0, r = second ? 1 : 1 - f;
                    for (int sign : {-1, 1}) {
                        double y = (l + r + (r - l) * sign / std::sqrt(3.)) / 2;
                        double t = y + f - second;
                        double weight = ww[i] * (b - a) * (r - l) / 4;
                        for (int k = 0; k < 4; ++k) {
                            double tx = 1 + 3 * (2 * x - 1) * ((k & 1) ? 1 : -1);
                            double ty = 1 + 3 * (2 * y - 1) * ((k & 2) ? 1 : -1);
                            for (int bx : {0, 1})
                                for (int by : {0, 1}) {
                                    int index = ((p + second + by) % Y + Y) % Y;
                                    w[k][bx][index] +=
                                        weight * tx * ty * (bx ? x : 1 - x) * (by ? t : 1 - t);
                                }
                        }
                    }
                }
            }
        }
        for (int k = 0; k < 4; ++k)
            for (int bx : {0, 1}) {
                double sum = 0;
                for (double value : w[k][bx])
                    sum += value;
                if (!(std::abs(sum - (bx == (k & 1))) < 1.e-12))
                    throw std::runtime_error("projection of zonal field");
            }
    }
    void apply(int y, const double *left, const double *right, double *dest) const {
        // Reproduce every zonal x polynomial exactly: integrate differences
        // from the unshifted y node and add the known zonal action explicitly.
        for (int k = 0; k < 4; ++k) {
            double out = (k & 1) ? right[y] : left[y];
            for (int j = 0; j < Y; ++j) {
                int i = (y + j) % Y;
                out += w[k][0][j] * (left[i] - left[y]) + w[k][1][j] * (right[i] - right[y]);
            }
            dest[k] = out;
        }
    }
};
inline void lower(int x, int y, const double *left, const double *right, double *out) {
    static const auto matrices = [] {
        std::array<Stencil, gf::LCFS> m{};
        for (int i = 0; i < gf::LCFS; ++i)
            m[i].build(Stencil::shift(i), Stencil::shift(i + 1));
        return m;
    }();
    matrices[x].apply(y, left, right, out);
}
} // namespace projected
