#pragma once
#include "../flux/budget.hpp"

namespace odd {
using namespace spatial;
using Model = flux::Model;
constexpr int fields = flux::cells * 8;
constexpr int y_volume = flux::Groups * flux::Width;
constexpr int loss = y_volume + flux::Width, source = loss + 1,
              edit = source + 1, total = edit + 1, cols = total + 1;
using Rates = std::array<double, cols>;
using Block = std::vector<Rates>;
using Pair = std::array<double, 2>;
using Spectrum = std::array<Pair, cols>;
constexpr int lines[] = {0, 1, 4, 5};
static_assert(cols == 60 && Y == 24 && Z == 16 &&
              sizeof(Spectrum) == 120 * sizeof(double));

inline double selected(const Rates &r, char arm) {
  using namespace flux;
  switch (arm) {
  case 'N':
    return 0;
  case 'A':
    return r[Binormal * Width + Zonal] + r[y_volume + Zonal];
  case 'D':
    return r[Binormal * Width + Drive] + r[y_volume + Drive];
  case 'I':
    return r[InnerFace * Width + Drive];
  case 'O':
    return r[OuterFace * Width + Drive];
  case 'V':
    return r[Parallel * Width + Stream] + r[ZVolume * Width + Stream];
  case 'X':
    return r[InnerFace * Width + Jump] + r[OuterFace * Width + Jump];
  case 'Y':
    return r[Binormal * Width + Jump];
  case 'Z':
    return r[Parallel * Width + Jump];
  default:
    throw std::runtime_error("unknown odd trial");
  }
}

// A transfer of electron number from minus to plus. Both sites have the
// same J. Each receives half the energy offset to the charge work.
inline void transfer(Model &m, Ledger &b, int i, double change) {
  const int j = i + 2;
  double jac = m.point(i).j;
  if (jac != m.point(j).j)
    throw std::runtime_error("unequal y weights");
  double work = .5 * change * (m.phi[j] - m.phi[i]);
  m.rate[i][0] -= change;
  m.rate[j][0] += change;
  m.rate[i][2] += work;
  m.rate[j][2] += work;
  b.work += 2 * cell_node * jac * work;
  for (int l : {i, j})
    m.charge_rate[l] = m.rate[nodes + l][0] - m.rate[l][0];
}

struct LedgerBook {
  int count = 0, phases = 0, steps = 0;
  char arm = 0;
  double mismatch = 0, work = 0, mean = 0;
  Block rhs = Block(fields), pending = Block(fields),
        accumulated = Block(fields);
  std::vector<flux::Node> points = std::vector<flux::Node>(3 * Y * Z * 8);
  std::vector<Spectrum> saved = std::vector<Spectrum>(11 * 2 * Z * 5);

  // Keep the nodal rates: the mean lift alone would erase the y-volume term.
  void axis(const Model &m, const Model::State &f, int k) {
    const int bit = 1 << k;
    for (int base = 0; base < int(points.size()); base += Y * 8)
      for (int l = 0; l < 8; ++l) {
        double flow = 0, density = 0;
        for (int y = 0; y < Y; ++y) {
          const int j = base + l + 8 * y;
          flow += m.drift[j].ex[k] / Y;
          density += f[j][0] / Y;
        }
        const auto &g = m.point(base + l);
        const double parallel = k == 2 ? velocity(0) * g.line : 0;
        for (int y = 0; y < Y; ++y) {
          const int j = base + l + 8 * y;
          auto &p = points[j];
          const auto &u = f[j];
          p.n = u[0];
          p.drift = m.drift[j].ex[k];
          p.da = p.drift - flow;
          p.dn = p.n - density;
          p.speed = penalty(ladder::low(m.z[j]), p.drift, parallel, -g.curv[k],
                            -g.gb[k]);
          p.terms[flux::Drive] = p.da * density;
          p.terms[flux::Zonal] = flow * p.n;
          p.terms[flux::Product] = p.da * p.dn;
          p.terms[flux::Stream] = parallel * u[1];
          p.terms[flux::Magnetic] =
              -2 * g.curv[k] * (u[2] - u[3]) - g.gb[k] * u[3];
        }
      }
    auto add = [&](int i, int offset, const flux::Parts &v,
                   double coefficient) {
      double scale = coefficient / (h[k] * m.point(i).j);
      for (int j = 0; j <= flux::Jump; ++j)
        rhs[i][offset + j] += scale * v[j];
    };
    const int volume_slot =
        k == 1 ? y_volume
               : (k == 0 ? flux::XVolume : flux::ZVolume) * flux::Width;
    for (int i = 0; i < fields; ++i)
      if (!(i & bit)) {
        flux::Parts q{};
        for (int j = 0; j < flux::Jump; ++j)
          q[j] = points[i].terms[j] + points[i + bit].terms[j];
        add(i, volume_slot, q, -rt3);
        add(i + bit, volume_slot, q, rt3);
      }
    for (auto e : m.edges[k]) {
      if (e.left >= flux::cells) {
        if (e.right < flux::cells)
          throw std::runtime_error("untracked incoming edge");
        continue;
      }
      const int slot = flux::Width * (k == 2           ? flux::Parallel
                                      : k == 1         ? flux::Binormal
                                      : e.left < Z * Y ? flux::InnerFace
                                                       : flux::OuterFace);
      for (int t = 0; t < 4; ++t) {
        int a = line(e.left, k, t) + bit, c = line(e.right, k, t);
        auto q = flux::transfer(points[a], points[a - bit], points[c],
                                points[c + bit], {});
        if (m.jump_width && k == 0 && e.left < Z * Y)
          q[flux::Jump] = m.electron_jump[a][0];
        add(a, slot, q, -e.fraction * near_weight);
        add(a - bit, slot, q, -e.fraction * far_weight);
        if (e.right < flux::cells) {
          add(c, slot, q, e.fraction * near_weight);
          add(c + bit, slot, q, e.fraction * far_weight);
        }
      }
    }
  }

  // Store the constant test and each of the four independent odd y tests.
  // Subtract the first cell before the direct harmonic sum to reject DC.
  void (*snapshot)(const Block &, int) = nullptr;
  void save(const Block &values, int bin) {
    if (snapshot)
      snapshot(values, bin);
    for (int ring = 0; ring < 2 * Z; ++ring) {
      for (int y = 1; y < Y; ++y) {
        double angle = 2 * gf::PI * 11 * y / Y;
        double re = std::sqrt(2.) / Y * std::cos(angle),
               im = -std::sqrt(2.) / Y * std::sin(angle);
        auto *out = &saved[(bin * 2 * Z + ring) * 5];
        int start = ring * 8 * Y;
        for (int j = 0; j < cols; ++j) {
          double avg = 0;
          for (int l = 0; l < 4; ++l) {
            int a = start + lines[l], b = a + 8 * y;
            double lo = values[b][j] - values[a][j],
                   hi = values[b + 2][j] - values[a + 2][j];
            double slope = .5 * (hi - lo);
            out[1 + l][j][0] += slope * re;
            out[1 + l][j][1] += slope * im;
            avg += (lo + hi) / 8;
          }
          out[0][j][0] += avg * re;
          out[0][j][1] += avg * im;
        }
      }
    }
  }

  void record(Model &m, const Model::State &f, Ledger &b, const Loss &core) {
    if (count != m.step || count >= steps || phases >= 3 ||
        phases + 1 != m.phase)
      throw std::runtime_error("slope stage order");
    std::fill(rhs.begin(), rhs.end(), Rates{});
    for (int k = 0; k < 3; ++k)
      axis(m, f, k);
    for (int i = 0; i < fields; ++i) {
      const auto &g = m.point(i);
      if (i < 8 * Z * Y && !(i & 1)) {
        double sink = std::max(0., g.curv[0]) * 2 * (f[i][2] - f[i][3]) +
                      std::max(0., g.gb[0]) * f[i][3];
        rhs[i][loss] = -2 * near_weight * sink / (dx * g.j);
        rhs[i + 1][loss] = -2 * far_weight * sink / (dx * m.point(i + 1).j);
      }
      rhs[i][source] = g.core[0] * core.n + g.recycle * b.recycled;
    }
    for (int i = 0; i < fields; ++i)
      if (!(i & 2)) {
        const int j = i + 2;
        double u = m.rate[i][0], v = m.rate[j][0];
        double delta = -.05 * (selected(rhs[j], arm) - selected(rhs[i], arm));
        rhs[i][edit] = -delta;
        rhs[j][edit] = delta;
        if (delta != 0.)
          transfer(m, b, i, delta);
        double err = std::abs((m.rate[i][0] - u) + (m.rate[j][0] - v)) /
                     (1 + std::abs(u) + std::abs(v));
        if (!(err < 1.e-12))
          throw std::runtime_error("mean changed");
        mean = std::max(mean, err);
      }
    for (int i = 0; i < fields; ++i) {
      auto &r = rhs[i];
      r[total] = m.rate[i][0];
      double sum = 0, scale = 1;
      for (int j = 0; j < total; ++j) {
        sum += r[j];
        scale += std::abs(r[j]);
      }
      double err = std::abs(sum - r[total]) / scale;
      if (!(err < 2.e-11))
        throw std::runtime_error("nodal budget");
      mismatch = std::max(mismatch, err);
      for (int j = 0; j < cols; ++j)
        pending[i][j] += (phases == 2 ? 4. : 1.) * r[j];
    }
    if (!count && !phases)
      save(rhs, 0);
    ++phases;
  }
  void commit(int step, double dt) {
    if (step != count || phases != 3 || !(dt > 0))
      throw std::runtime_error("slope commit order");
    for (int i = 0; i < fields; ++i)
      for (int j = 0; j < cols; ++j) {
        accumulated[i][j] += pending[i][j] * (dt / 6);
        pending[i][j] = 0;
      }
    ++count;
    phases = 0;
    if (count % (steps / 10) == 0) {
      save(accumulated, count / (steps / 10));
      std::fill(accumulated.begin(), accumulated.end(), Rates{});
    }
  }
  void write() {
    if (count % (steps / 10))
      save(accumulated, 1 + count / (steps / 10));
    std::ofstream out("slope.f64", std::ios::binary);
    out.write(reinterpret_cast<const char *>(saved.data()),
              saved.size() * sizeof(Spectrum));
    out.close();
    if (!out)
      throw std::runtime_error("slope write");
    std::cout << "SLOPE " << count << ' ' << phases << ' ' << work << ' '
              << mismatch << ' ' << mean << '\n';
  }
};
inline LedgerBook bank;
inline void configure(Model &m, char arm) {
  twist::configure(m, 'N');
  bank.arm = arm;
  m.transfer_rate = [](Model &op, const Model::State &f, Ledger &b,
                       const Loss &core) { bank.record(op, f, b, core); };
  m.observe = [](const Model &, const Model::State &, const Ledger &b,
                 const Loss &) {
    double error = std::abs(b.work + b.field_work - b.source_phi + b.lost_phi);
    double scale = 1 + std::abs(b.work) + std::abs(b.field_work) +
                   std::abs(b.source_phi) + std::abs(b.lost_phi);
    if (!std::isfinite(error / scale))
      throw std::runtime_error("nonfinite work");
    bank.work = std::max(bank.work, error / scale);
  };
}
inline void accepted(int step, double dt) { bank.commit(step, dt); }
} // namespace odd
