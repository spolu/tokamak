#pragma once
#include "../four.hpp"

namespace spatial {
// all8: continuous Q1 projection and plane solves, then the closed-line post-shift.
// This one-sided overwrite is not a symmetric field closure.
class Poisson {
  public:
    enum class Ends { Cell, Straight, Free, Reverse, Node };
    using LowerTrace = void (*)(int, int, const double *, const double *, double *);
    void set_ends(Ends rule) { ends = rule; lower = nullptr; }
    // A projected trace need not have common corner values in adjacent cells.
    void set_lower(LowerTrace map) { ends = Ends::Cell; lower = map; }

  private:
    Ends ends = Ends::Cell;
    LowerTrace lower = nullptr;
    using C = gf::C;
    static constexpr int X = gf::X, Y = gf::Y, Z = gf::Z, K = gf::K;
    static constexpr int stride = Z + 1, rows = (X - 1) * stride;
    gf::Vec weight, nodes, inv;
    std::vector<C> upper, modes;
    double axial_inv[Z + 1], fraction[gf::LCFS];
    int offset[gf::LCFS];
#ifdef FFTW
    fftw_plan forward, backward;
#else
    C basis[K][Y];
#endif

    // Q1 evaluation at the two Gauss points is symmetric, so the same tensor
    // map integrates the load against each corner hat (quadrature weight J/8).
    static void tensor(double *v) {
        constexpr double h = (1 - 0.57735026918962576451) / 2;
        for (int step : {1, 2, 4})
            for (int i = 0; i < 8; i += 2 * step)
                for (int j = i; j < i + step; j++) {
                    double d = h * (v[j + step] - v[j]);
                    v[j] += d;
                    v[j + step] -= d;
                }
    }

    double *row(int x, int z) { return nodes.data() + (x * stride + z) * Y; }

    void project(const gf::Vec &charge) {
        std::fill(nodes.begin(), nodes.end(), 0.);
        for (int x = 0; x < X; x++)
            for (int z = 0; z < Z; z++) {
                double *p = row(x, z);
                const double *w = weight.data() + 8 * (x * Z + z);
                for (int y = 0; y < Y; y++) {
                    double v[8];
                    for (int b = 0; b < 8; b++)
                        v[b] = w[b] * charge[8 * gf::at(x, y, z) + b];
                    tensor(v);
                    for (int bz = 0; bz < 2; bz++)
                        for (int bx = 0; bx < 2; bx++) {
                            double *r = p + (bx * stride + bz) * Y;
                            r[y] += v[bx + 4 * bz];
                            r[(y + 1) % Y] += v[bx + 4 * bz + 2];
                        }
                }
            }
        // Consistent z mass inversion commutes with x,y load assembly. Keep
        // the ends free here, including at the limiter; ground it in planes().
        for (int x = 1; x < X; x++) {
            for (int z = 1; z <= Z; z++) {
                double *p = row(x, z);
                for (int y = 0; y < Y; y++)
                    p[y] -= (axial_inv[z - 1] / 6) * p[y - Y];
            }
            for (int y = 0; y < Y; y++)
                row(x, Z)[y] *= axial_inv[Z];
            for (int z = Z - 1; z >= 0; z--) {
                double *p = row(x, z);
                for (int y = 0; y < Y; y++)
                    p[y] = axial_inv[z] * (p[y] - p[y + Y] / 6);
            }
        }
        std::fill_n(row(0, 0), stride * Y, 0.);
        std::fill_n(row(X, 0), stride * Y, 0.);
    }

    static gf::Vec averaged_metric(const gf::Geo &base) {
        gf::Vec metric(3 * X * stride);
        for (int x = 0; x < X; x++)
            for (int z = 0; z <= Z; z++) {
                const auto &l = base[x * Z + std::max(0, z - 1)];
                const auto &r = base[x * Z + std::min(Z - 1, z)];
                int i = 3 * (x * stride + z);
                metric[i] = .5 * (l.xx + r.xx);
                metric[i + 1] = .5 * (l.xy + r.xy);
                metric[i + 2] = .5 * (l.yy + r.yy);
            }
        return metric;
    }

    void factor(const gf::Vec &metric) {
        using gf::dx;
        using gf::dy;
        for (int k = 0; k < K; k++) {
            double angle = 2 * gf::PI * k / Y;
            double wave = std::sin(angle) / dy, lap = 4 * std::pow(std::sin(angle / 2) / dy, 2);
            for (int z = 0; z <= Z; z++) {
                double previous = 0;
                for (int x = 0; x < X; x++) {
                    int i = 3 * (x * stride + z);
                    double ax = metric[i] * (2 + std::cos(angle)) / (3 * dx * dx);
                    double cy = metric[i + 2] * lap;
                    double diag = ax + cy / 3;
                    // Rows store interior x nodes only. Zero inverse and outgoing
                    // coupling pin the limiter node at the two end planes.
                    if (x > 0 && !(x == gf::LCFS && (z == 0 || z == Z))) {
                        int j = ((x - 1) * stride + z) * K + k;
                        upper[j] = C(-ax + cy / 6, -metric[i + 1] * wave / dx);
                        double pivot = previous + diag;
                        if (x > 1)
                            pivot -= std::norm(upper[j - stride * K]) * inv[j - stride * K];
                        if (!(pivot > 0))
                            throw std::runtime_error("indefinite Q1 polarization");
                        inv[j] = 1 / pivot;
                    }
                    previous = diag;
                }
            }
        }
    }

    void planes() {
#ifdef FFTW
        fftw_execute(forward);
#else
        for (int i = 0; i < rows; i++)
            for (int k = 0; k < K; k++) {
                C v = 0;
                for (int y = 0; y < Y; y++)
                    v += row(1, 0)[i * Y + y] * basis[k][y];
                modes[i * K + k] = v;
            }
#endif
        constexpr int step = stride * K;
        for (int i = step; i < rows * K; i++)
            modes[i] -= std::conj(upper[i - step]) * inv[i - step] * modes[i - step];
        for (int i = rows * K - 1; i >= 0; i--) {
            if (i + step < rows * K)
                modes[i] -= upper[i] * modes[i + step];
            modes[i] *= inv[i];
        }
        for (auto &v : modes)
            v /= Y;
#ifdef FFTW
        fftw_execute(backward);
#else
        for (int i = 0; i < rows; i++)
            for (int y = 0; y < Y; y++) {
                double v = 0;
                for (int k = 0; k < K; k++)
                    v += (k == 0 || k == Y / 2 ? 1 : 2) *
                         (modes[i * K + k] * std::conj(basis[k][y])).real();
                row(1, 0)[i * Y + y] = v;
            }
#endif
    }

    // Diagnostic alternatives. Free and Reverse retain the Cell rule for k=0.
    // The pinned endpoints x=0 and x=LCFS vanish on both planes.
    void replace_ends() {
        for (int x = 1; x < gf::LCFS; x++) {
            double *lo = row(x, 0), *hi = row(x, Z);
            if (ends == Ends::Straight) {
                std::copy_n(hi, Y, lo);
            } else if (ends == Ends::Node) {
                constexpr double radius = .23018279736;
                double r = (radius + x * gf::dx - .04) / radius;
                double s = 1.5 * (1.2 + 1.4 * r * r) * Y;
                int a = int(s);
                double f = s - a;
                for (int y = 0; y < Y; y++)
                    lo[y] = (1 - f) * hi[(y + a) % Y] + f * hi[(y + a + 1) % Y];
            } else {
                double delta = 0;
                for (int y = 0; y < Y; y++)
                    delta += hi[y] - lo[y];
                for (int y = 0; y < Y; y++)
                    lo[y] += delta / Y;
            }
        }
    }

    void evaluate(gf::Vec &phi) {
        if (ends != Ends::Cell)
            replace_ends();
        for (int x = 0; x < X; x++)
            for (int z = 0; z < Z; z++)
                for (int y = 0; y < Y; y++) {
                    double *v = phi.data() + 8 * gf::at(x, y, z);
                    for (int bz = 0; bz < 2; bz++)
                        for (int bx = 0; bx < 2; bx++) {
                            const double *r = row(x + bx, z + bz);
                            v[bx + 4 * bz] = r[y];
                            v[bx + 4 * bz + 2] = r[(y + 1) % Y];
                        }
                    // The shift commutes with in-cell interpolation, but differs
                    // per x cell. Both corners must use this cell's offset.
                    if (lower && x < gf::LCFS && z == 0) {
                        lower(x, y, row(x, Z), row(x + 1, Z), v);
                    } else if (ends == Ends::Cell && x < gf::LCFS && z == 0) {
                        int a = (y + offset[x]) % Y, b = (a + 1) % Y, c = (b + 1) % Y;
                        double f = fraction[x];
                        for (int bx = 0; bx < 2; bx++) {
                            const double *r = row(x + bx, Z);
                            v[bx] = (1 - f) * r[a] + f * r[b];
                            v[bx + 2] = (1 - f) * r[b] + f * r[c];
                        }
                    } else if (ends == Ends::Reverse && x < gf::LCFS && z == Z - 1) {
                        int b = (y + Y - offset[x] % Y) % Y;
                        int a = (b + Y - 1) % Y, c = (b + 1) % Y;
                        double f = fraction[x];
                        for (int bx = 0; bx < 2; bx++) {
                            const double *r = row(x + bx, 0);
                            v[bx + 4] = (1 - f) * r[b] + f * r[a];
                            v[bx + 6] = (1 - f) * r[c] + f * r[b];
                        }
                    }
                    tensor(v);
                }
    }

  public:
    explicit Poisson(const gf::Geo &base) : Poisson(base, nullptr, nullptr) {}

    // Optional pair: J at (x,z,Gauss) and plane polarization at (x,z-face,XX/XY/YY).
    Poisson(const gf::Geo &base, const gf::Geo *nodal, const gf::Vec *metric)
        : weight(8 * gf::M), nodes((X + 1) * stride * Y), inv(rows * K), upper(rows * K),
          modes(rows * K) {
        if (base.size() != gf::M || (nodal == nullptr) != (metric == nullptr) ||
            (nodal && nodal->size() != 8 * gf::M) || (metric && metric->size() != 3 * X * stride))
            throw std::runtime_error("wrong Poisson geometry");
        for (int i = 0; i < 8 * gf::M; i++) {
            double j = nodal ? (*nodal)[i].j : base[i / 8].j;
            if (nodal && (!std::isfinite(j) || j <= 0))
                throw std::runtime_error("invalid Poisson Jacobian");
            weight[i] = j / 8;
        }
        if (metric) {
            for (int i = 0; i < 3 * X * stride; i += 3) {
                double xx = (*metric)[i], xy = (*metric)[i + 1], yy = (*metric)[i + 2];
                if (!std::isfinite(xx) || !std::isfinite(xy) || !std::isfinite(yy) ||
                    !(xx > 0 && xx * yy > xy * xy))
                    throw std::runtime_error("invalid Poisson metric");
            }
            factor(*metric);
        } else {
            factor(averaged_metric(base));
        }
        for (int x = 0; x < gf::LCFS; x++) {
            constexpr double radius = .23018279736;
            double r = (radius + (x + .5) * gf::dx - .04) / radius;
            double cells = 1.5 * (1.2 + 1.4 * (r * r)) * Y;
            offset[x] = static_cast<int>(cells);
            fraction[x] = cells - offset[x];
        }
        axial_inv[0] = 3;
        for (int z = 1; z <= Z; z++)
            axial_inv[z] = 1 / ((z == Z ? 1. : 2.) / 3 - axial_inv[z - 1] / 36);
#ifdef FFTW
        int n = Y;
        auto p = reinterpret_cast<fftw_complex *>(modes.data());
        forward = fftw_plan_many_dft_r2c(1, &n, rows, row(1, 0), nullptr, 1, Y, p, nullptr, 1, K,
                                         FFTW_ESTIMATE);
        backward = fftw_plan_many_dft_c2r(1, &n, rows, p, nullptr, 1, K, row(1, 0), nullptr, 1, Y,
                                          FFTW_ESTIMATE);
        if (!forward || !backward) {
            if (forward)
                fftw_destroy_plan(forward);
            if (backward)
                fftw_destroy_plan(backward);
            throw std::runtime_error("Poisson FFT plan");
        }
#else
        for (int k = 0; k < K; k++)
            for (int y = 0; y < Y; y++)
                basis[k][y] = std::polar(1., -2 * gf::PI * k * y / Y);
#endif
    }
    Poisson(const Poisson &) = delete;
    Poisson &operator=(const Poisson &) = delete;
    ~Poisson() {
#ifdef FFTW
        fftw_destroy_plan(forward);
        fftw_destroy_plan(backward);
#endif
    }

    // Unweighted ni-ne in, potential out. Both use 8*gf::at(x,y,z) + bx + 2*by + 4*bz.
    void solve(const gf::Vec &charge, gf::Vec &phi) {
        if (charge.size() != 8 * gf::N || phi.size() != 8 * gf::N)
            throw std::runtime_error("wrong Poisson Gauss grid");
        project(charge);
        planes();
        evaluate(phi);
    }
};
} // namespace spatial
