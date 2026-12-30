#define GF_TEST
#include "four.cpp"
using namespace gf;
void near(double a, double b, double tol = 1e-10) {
    if (!(std::abs(a - b) <= tol))
        throw std::runtime_error("check failed: " + std::to_string(a) + " != " + std::to_string(b));
}
int main() {
    // Maxwellian on a half line, including reflected stress at a high barrier.
    V h = tail(0, 1, 0);
    near(h.n, .5);
    near(h.m, 1 / std::sqrt(2 * PI));
    near(h.h, .5);
    near(h.p, 2 * h.m);
    auto trapped = sheath({1, 0, 1, 1}, 100, -1, 1, 1);
    near(trapped.n, 0);
    near(trapped.h, 0);
    near(trapped.m, 1);
    // Exact Maxwellian flux ratio for a stationary gas and a 2T barrier.
    for (double sign : {-1., 1.})
        for (double side : {-1., 1.}) {
            V gas{1., 0., 1., 1.};
            auto q = orbit_sheath(gas, -sign * 2, -sign, sign, side, 1.);
            near(q.n, std::exp(-2.) / std::sqrt(2 * PI));
            near(q.h, 4 * q.n);
            auto peak = orbit_sheath(gas, 0, sign * 2, sign, side, 1.);
            near(peak.n, q.n);
            for (double center : {-3., -1., .5, 2.})
                for (double edge : {-3., 0., 2.}) {
                    auto loss = orbit_sheath({1., .15, .42, .8}, center, edge, sign, side, 1.);
                    if (!(loss.n >= 0 && loss.h + sign * center * loss.n >= 0))
                        throw std::runtime_error("negative energy reaches grounded wall");
                }
        }
    V a{1.7, -.11, 2.4, .64}, b{1.69, .2, 1.3, 1.4}, da{}, db{};
    collide(a, b, da, db);
    near(da.h + db.h, 0);
    near(da.m * std::sqrt(mu) + db.m, 0);
    V f = conserved(a);
    near(primitive(f).p, a.p);
    near(primitive(f).h, a.h);
    auto parallel = physical(a, 0, 1, 0, 0, .2, -.05).f;
    near(parallel.n, f.m);
    near(parallel.m, a.n * (a.m * a.m + a.h));
    near(parallel.p, a.m * f.p - .05);
    near(parallel.h, .5 * (a.n * a.m * (a.m * a.m + 3 * a.h) + .2) + parallel.p);
    // Invert an independently constructed real-space 9-point divergence.
    Geo g(M);
    Vec ref(N);
    for (int x = 0; x < X; x++)
        for (int z = 0; z < Z; z++) {
            auto &m = g[x * Z + z];
            m.j = m.line = m.b = 1;
            m.ex[2] = .00145;
            m.xx = .000003 * (1 + .01 * x);
            m.xy = .0000009 * std::sin(.1 * x + .4 * z);
            m.yy = .000002;
            m.core[0] = m.core[1] = m.recycle = 1 / (N * volume);
            for (int y = 0; y < Y; y++)
                ref[at(x, y, z)] =
                    std::sin(.113 * (x + 1)) *
                    (.2 + std::cos(.4 * x + 4 * PI * y / Y + z) + .1 * (y % 2 ? 1 : -1));
        }
    Polarization<Z> base(g);
    Model model(g, .5, 1.);
    Field state(2 * N), rhs(2 * N);
    auto gy = [&](int i) {
        int j = i - i % Y;
        return (ref[j + (i + 1) % Y] - ref[j + (i + Y - 1) % Y]) / (2 * dy);
    };
    for (int i = 0; i < N; i++) {
        int j = i / Y, x = j / Z;
        const auto &m = g[j];
        double v = ref[i];
        double d =
            m.yy * (2 * v - ref[j * Y + (i + 1) % Y] - ref[j * Y + (i + Y - 1) % Y]) / (dy * dy);
        for (int dir : {-1, 1}) {
            if (x + dir < 0 || x + dir >= X) {
                d += 2 * m.xx * v / (dx * dx);
                continue;
            }
            const auto &nb = g[j + dir * Z];
            int k = i + dir * Y * Z;
            d += .5 * (m.xx + nb.xx) * (v - ref[k]) / (dx * dx) -
                 dir * .5 * (m.xy + nb.xy) * gy(k) / dx;
        }
        base.real[i] = d;
        state[i] = conserved({1., .04 * v, 1. + v * .01, 1.2});
        state[i + N] = conserved({1. + .04 * d, .1, 1.2, 1.});
    }
    base.solve();
    for (int i = 0; i < N; i++)
        near(base.real[i], ref[i], 2e-12);
    // End-plane corner grounding isolates the two radial subdomains at the face.
    model.planes.real[face(LCFS - 1, 4, Z)] = 1.;
    model.planes.solve();
    near(model.planes.real[face(LCFS, 4, Z)], 0.);
    // The full projection including the twist must be self-adjoint.
    Field alt = state;
    for (int i = 0; i < N; i++)
        alt[N + i].n = alt[i].n + .003 * std::sin(.34 * i);
    model.project(alt);
    double uv = 0, vu = 0;
    for (int i = 0; i < N; i++)
        uv += model.phi[i] * (state[N + i].n - state[i].n);
    auto balance = model.rhs(state, rhs);
    double count[2] = {}, power = 0;
    for (int i = 0; i < N; i++) {
        vu += model.phi[i] * (alt[N + i].n - alt[i].n);
        for (int s = 0; s < 2; s++)
            count[s] += rhs[s * N + i].n * volume;
        power += volume * (rhs[i].h + rhs[N + i].h + model.phi[i] * (rhs[N + i].n - rhs[i].n));
    }
    for (int s = 0; s < 2; s++)
        near(count[s], balance.n[s], 1.e-10);
    near(uv, vu, 1.e-10);
    near(power, balance.energy, 1.e-10);
    // A work split is not a change to the conserved fluxes, nor a temperature repair.
    Model shared(g, .5, 1., true);
    Field corrected(2 * N);
    auto adjusted = shared.rhs(state, corrected);
    near(adjusted.energy, balance.energy);
    double sum = 0;
    for (int i = 0; i < 2 * N; i++) {
        V a = primitive(state[i]), diff = corrected[i] - rhs[i];
        const Work &w = shared.work[i];
        near(diff.n, 0);
        near(diff.m, 0);
        near(diff.h, 0);
        near(diff.p, w.exchange(a));
        near(w.defect() - diff.p, w.defect() * a.h / (a.h + 2 * a.p));
        sum += std::abs(diff.p) * volume;
    }
    near(sum, adjusted.absolute[0] + adjusted.absolute[1]);
    if (!(sum > 0))
        throw std::runtime_error("missing work exchange");
    Model path(g, .5, 1., true, true);
    auto boundary = path.rhs(state, corrected);
    double flow = 0;
    for (int i = 0; i < N; i++)
        flow += volume * (corrected[i].h + corrected[i + N].h +
                          path.phi[i] * (corrected[i + N].n - corrected[i].n));
    near(flow, boundary.energy);
    Work stress{-3., -4., 2., 0.};
    near(stress.exchange({1, 1, 1.e-15, 2}), -5.);
    near(stress.exchange({1, 1, 2, 1.e-15}), 0.);
    std::cout << "field, moment, sheath, collision and semidiscrete budget checks passed\n";
}
