#pragma once
#include "../twist/connection.hpp"
#include <fstream>

namespace flux {
using namespace spatial;
using Model = DG<2, true>;

// The left cell identifies the face. Nothing on the x0 wall is switched.
inline FaceRule rule(char arm, int k, int x) {
  if (x >= 2 || k == 2)
    return {};
  if (k == 0)
    return {arm == 'X' || arm == 'M' || (arm == 'I' && x == 0) ||
                (arm == 'O' && x == 1),
            arm == 'D' ? .5 : 1.};
  return {arm == 'Y' || arm == 'M', arm == 'B' ? .5 : 1.};
}

// All terms contribute additively. Apply the Jacobian division at each
// receiving test node, before averaging. A simple difference of two face means
// would miss the volume terms when J differs between the two nodes of a line.
enum Term {
  Drive,
  Zonal,
  Product,
  Stream,
  Magnetic,
  Jump,
  DriveChange,
  OtherChange,
  Width
};
enum Group {
  XVolume,
  InnerFace,
  OuterFace,
  Binormal,
  ZVolume,
  Parallel,
  Groups
};
constexpr int loss = Width * Groups, source = loss + 1, total = source + 1,
              cols = total + 1;
constexpr int cells = 2 * Y * Z;
using Parts = std::array<double, Width>;
using Row = std::array<double, cols>;
using Block = std::vector<Row>;
struct Node {
  Parts terms{};
  double n = 0, speed = 0, drift = 0, dn = 0, da = 0;
};

inline Parts transfer(const Node &a, const Node &b, const Node &c,
                      const Node &d, FaceRule mode) {
  Parts out{};
  for (int j = 0; j < Jump; j++)
    out[j] = near_weight * (a.terms[j] + c.terms[j]) +
             far_weight * (b.terms[j] + d.terms[j]);
  double wave = std::max({a.speed, b.speed, c.speed, d.speed});
  out[Jump] = -mode.penalty * wave *
              (near_weight * (c.n - a.n) + far_weight * (d.n - b.n));
  if (mode.product) {
    // Independent of product_delta: multiply face traces first and subtract the
    // extrapolated volume product. Keep the fluctuating-field subset separate.
    auto split = [&](const Node &u, const Node &v) {
      auto t = [](double i, double j) {
        return near_weight * i + far_weight * j;
      };
      double drive = t(u.da, v.da) * t(u.n - u.dn, v.n - v.dn) -
                     t(u.terms[Drive], v.terms[Drive]);
      double delta =
          t(u.drift, v.drift) * t(u.n, v.n) - t(u.drift * u.n, v.drift * v.n);
      out[DriveChange] += drive;
      out[OtherChange] += delta - drive;
    };
    split(a, b);
    split(c, d);
  }
  return out;
}

struct Budget {
  char arm = 0;
  int steps = 0, count = 0, phases = 0;
  double second_drive = 1.;
  Block rhs = Block(cells), pending = Block(cells), saved = Block(11 * cells);
  std::vector<Node> field = std::vector<Node>(3 * Z * Y * 8);
  static void add(Row &r, Group g, const Parts &v, double scale) {
    for (int j = 0; j < Width; j++)
      r[g * Width + j] += scale * v[j];
  }
  void axis(const Model &m, const Model::State &f, int k) {
    const int bit = 1 << k;
    for (int i = 0; i < int(field.size()); i += Y * 8)
      for (int l = 0; l < 8; l++) {
        double flow = 0, mean = 0;
        for (int y = 0; y < Y; ++y) {
          int j = i + l + y * 8;
          flow += m.drift[j].ex[k] / Y;
          mean += f[j][0] / Y;
        }
        const auto &g = m.point(i + l);
        double parallel = k == 2 ? velocity(0) * g.line : 0.;
        for (int y = 0; y < Y; y++) {
          int j = i + l + y * 8;
          auto &p = field[j];
          const auto &u = f[j];
          p.n = u[0];
          p.drift = m.drift[j].ex[k];
          p.dn = p.n - mean;
          p.da = p.drift - flow;
          p.speed = penalty(ladder::low(m.z[j]), p.drift, parallel, -g.curv[k],
                            -g.gb[k]);
          p.terms[Drive] = p.da * mean;
          double mean_drift = k == 1 && j < int(m.binormal_shift.size())
                                  ? flow + m.binormal_shift[j]
                                  : flow;
          p.terms[Zonal] = mean_drift * p.n;
          p.terms[Product] = p.da * p.dn;
          p.terms[Stream] = parallel * u[1];
          p.terms[Magnetic] = -2 * g.curv[k] * (u[2] - u[3]) - g.gb[k] * u[3];
        }
      }
    auto weight = [&](int i) { return 1. / (8 * h[k] * m.point(i).j); };
    for (int i = 0; i < 8 * cells; i++)
      if (!(i & bit)) {
        double scale = rt3 * (weight(i + bit) - weight(i));
        if (k == 1) {
          if (scale != 0)
            throw std::runtime_error("unexpected binormal Jacobian");
          continue;
        }
        auto group = k == 0 ? XVolume : ZVolume;
        add(rhs[i / 8], group, field[i].terms, scale);
        add(rhs[i / 8], group, field[i + bit].terms, scale);
      }
    for (auto e : m.edges[k]) {
      if (e.left >= cells) {
        if (e.right < cells)
          throw std::runtime_error("untracked incoming edge");
        continue;
      }
      int x = e.left / (Y * Z);
      Group group = k == 2   ? Parallel
                    : k == 1 ? Binormal
                    : x      ? OuterFace
                             : InnerFace;
      for (int j = 0; j < 4; j++) {
        int a = line(e.left, k, j) + bit, b = a - bit, c = line(e.right, k, j),
            d = c + bit;
        auto v =
            transfer(field[a], field[b], field[c], field[d], rule(arm, k, x));
        if (group == OuterFace)
          v[Drive] *= second_drive;
        auto lift = [&](int l, int r) {
          return e.fraction *
                 (near_weight * weight(l) + far_weight * weight(r));
        };
        add(rhs[e.left], group, v, -lift(a, b));
        if (e.right < cells)
          add(rhs[e.right], group, v, lift(c, d));
      }
    }
  }
  void record(const Model &m, const Model::State &f, const Ledger &b,
              const Loss &core) {
    if (m.step != count || m.phase != phases + 1 || phases >= 3 ||
        count >= steps)
      throw std::runtime_error("RHS order");
    std::fill(rhs.begin(), rhs.end(), Row{});
    for (int k = 0; k < 3; k++)
      axis(m, f, k);
    for (int i = 0; i < cells * 8; i++) {
      auto &r = rhs[i / 8];
      const auto &g = m.point(i);
      if (i < Z * Y * 8 && !(i & 1)) {
        double sink = std::max(0., g.curv[0]) * 2 * (f[i][2] - f[i][3]) +
                      std::max(0., g.gb[0]) * f[i][3];
        r[loss] -= sink * (near_weight / g.j + far_weight / m.point(i + 1).j) /
                   (4 * dx);
      }
      r[source] += (g.core[0] * core.n + g.recycle * b.recycled) / 8;
      r[total] += m.rate[i][0] / 8;
    }
    for (int i = 0; i < cells; i++) {
      double sum = 0, flux = 0;
      for (int j = 0; j < total; j++) {
        sum += rhs[i][j];
        flux += std::abs(rhs[i][j]);
      }
      if (!(std::abs(sum - rhs[i][total]) <= 2.e-11 * (1 + flux)))
        throw std::runtime_error("density budget");
      if (!count && !phases)
        saved[i] = rhs[i];
      for (int j = 0; j < cols; j++)
        pending[i][j] += (phases == 2 ? 4. : 1.) * rhs[i][j];
    }
    ++phases;
  }
  void commit(int step, double dt) {
    if (step != count || phases != 3 || !(dt > 0))
      throw std::runtime_error("accepted budget order");
    int offset = (1 + step / (steps / 10)) * cells;
    for (int i = 0; i < cells; i++) {
      for (int j = 0; j < cols; j++)
        saved[offset + i][j] += (dt / 6) * pending[i][j];
      pending[i] = {};
    }
    ++count;
    phases = 0;
  }
  void write() const {
    static_assert(sizeof(Row) == 51 * sizeof(double));
    std::ofstream out("budget.f64", std::ios::binary);
    out.write(reinterpret_cast<const char *>(saved.data()),
              saved.size() * sizeof(Row));
    out.close();
    if (!out)
      throw std::runtime_error("budget write");
    std::cout << "BUDGET " << count << " " << phases << '\n';
  }
};

inline Budget budget;
inline void configure(Model &m, char arm) {
  twist::configure(m, 'N');
  budget.arm = arm;
  m.face_rule = [](int k, int x) { return rule(budget.arm, k, x); };
  m.observe = [](const Model &op, const Model::State &f, const Ledger &b,
                 const Loss &core) { budget.record(op, f, b, core); };
}
inline void accepted(int step, double dt) { budget.commit(step, dt); }
} // namespace flux
