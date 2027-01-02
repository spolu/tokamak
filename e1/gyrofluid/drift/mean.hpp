#pragma once
#include "../flux/budget.hpp"

namespace advection {
using namespace spatial;
using Model = flux::Model;
constexpr int ring = Y * Z * 8;
struct Scales {
  double common, shear, second;
};
inline Scales scales(char arm) {
  switch (arm) {
  case 'N':
    return {1, 1, 1};
  case 'Z':
    return {0, 0, 1};
  case 'C':
    return {1, 0, 1};
  case 'S':
    return {0, 1, 1};
  case 'L':
    return {.9, .9, 1};
  case 'H':
    return {1.1, 1.1, 1};
  case 'R':
    return {1, 1, .9};
  case 'T':
    return {1, 1, 1.1};
  default:
    throw std::runtime_error("unknown drift trial");
  }
}
inline Scales mode = scales('N');
inline double shift(double here, double other, Scales a) {
  return .5 *
         ((a.common - 1) * (here + other) + (a.shear - 1) * (here - other));
}

// One pass per species, before building the volume flux. Keep the electric
// drift itself for the original characteristic bound and force terms.
inline void prepare(Model &m, int s, const Model::State &f) {
  for (int z = 0; z < Z; z++)
    for (int l = 0; l < 8; l++) {
      int a = z * Y * 8 + l;
      if (!m.binormal_shift.empty()) {
        double v[2] = {};
        for (int x = 0; x < 2; x++) {
          int b = x * ring + a;
          for (int y = 0; y < Y; y++)
            v[x] += m.drift[b + 8 * y].ex[1];
          v[x] /= Y * m.point(b).j;
        }
        for (int x = 0; x < 2; x++) {
          int b = x * ring + a;
          double d = m.point(b).j * shift(v[x], v[1 - x], mode);
          for (int y = 0; y < Y; y++)
            m.binormal_shift[b + 8 * y] = d;
        }
      }
      if (!m.second_face.empty())
        for (int x = 1; x <= 2; x++) {
          int b = x * ring + a;
          Model::R u{};
          double flow = 0;
          for (int y = 0; y < Y; y++) {
            int j = b + 8 * y;
            flow += m.drift[j].ex[0] / Y;
            for (int i = 0; i < Model::width; i++)
              u[i] += f[s * nodes + j][i] / Y;
          }
          for (int y = 0; y < Y; y++) {
            int j = b + 8 * y;
            double delta = (mode.second - 1) * (m.drift[j].ex[0] - flow);
            for (int i = 0; i < Model::width; i++)
              m.second_face[j][i] = delta * u[i];
          }
        }
    }
}

// Independent, cell-centered difference of the mean electric flux. Even
// and odd parts refer to the y node pair of the product, not to k parity.
using Four = std::array<double, 4>;
struct Split {
  std::vector<Four> saved = std::vector<Four>(11 * flux::cells),
                    pending = std::vector<Four>(flux::cells);
  double work = 0, mismatch = 0;
  int calls = 0;
  void record(const Model &m, const Model::State &f, const Ledger &b) {
    const auto &bank = flux::budget;
    double err = std::abs(b.work + b.field_work - b.source_phi + b.lost_phi);
    double scale = 1 + std::abs(b.work) + std::abs(b.field_work) +
                   std::abs(b.source_phi) + std::abs(b.lost_phi);
    if (!std::isfinite(err / scale))
      throw std::runtime_error("nonfinite work");
    work = std::max(work, err / scale);
    ++calls;
    for (int x = 0; x < 2; x++)
      for (int z = 0; z < Z; z++) {
        double vel[2][8] = {};
        int base = x * ring + z * Y * 8;
        for (int l = 0; l < 8; l++) {
          double v[2] = {};
          for (int r = 0; r < 2; r++)
            for (int y = 0; y < Y; y++) {
              int j = r * ring + (z * Y + y) * 8 + l;
              v[r] += m.drift[j].ex[1] / m.point(j).j / Y;
            }
          vel[0][l] = mode.common * .5 * (v[0] + v[1]);
          vel[1][l] = mode.shear * .5 * (v[x] - v[1 - x]);
        }
        for (int y = 0; y < Y; y++) {
          int cell = base / 8 + y;
          Four rates{};
          for (int r = 0; r < 2; r++)
            for (int l : {0, 1, 4, 5}) {
              auto node = [&](int dy, int k) {
                return vel[r][k] * f[base + 8 * ((y + dy + Y) % Y) + k][0];
              };
              auto even = [&](int j) {
                return .5 * (node(j, l + 2) + node(j, l));
              };
              auto odd = [&](int j) {
                return .5 * (node(j, l + 2) - node(j, l));
              };
              rates[2 * r] -= (even(1) - even(-1)) / (8 * dy);
              rates[2 * r + 1] -=
                  rt3 * (2 * odd(0) - odd(1) - odd(-1)) / (8 * dy);
            }
          double diff =
              -bank.rhs[cell][flux::Binormal * flux::Width + flux::Zonal];
          double norm = 1;
          for (int i = 0; i < 4; i++) {
            diff += rates[i];
            norm += std::abs(rates[i]);
            pending[cell][i] += (m.phase == 3 ? 4. : 1.) * rates[i];
          }
          if (!(std::abs(diff) <= 1.e-10 * norm))
            throw std::runtime_error("advection split");
          mismatch = std::max(mismatch, std::abs(diff) / norm);
          if (!m.step && m.phase == 1)
            saved[cell] = rates;
        }
      }
  }
  void commit(int step, double dt) {
    int offset = (1 + step / (flux::budget.steps / 10)) * flux::cells;
    for (int j = 0; j < flux::cells; j++) {
      for (int i = 0; i < 4; i++)
        saved[offset + j][i] += pending[j][i] * (dt / 6);
      pending[j] = {};
    }
  }
  void write() const {
    static_assert(sizeof(Four) == 4 * sizeof(double));
    std::ofstream out("flow.f64", std::ios::binary);
    out.write(reinterpret_cast<const char *>(saved.data()),
              saved.size() * sizeof(Four));
    out.close();
    if (!out)
      throw std::runtime_error("flow write");
    std::cout << "FLOW " << calls << " " << work << " " << mismatch << '\n';
  }
};
inline Split split;
inline void configure(Model &m, char arm) {
  mode = scales(arm);
  flux::configure(m, 'N');
  flux::budget.second_drive = mode.second;
  if (mode.common != 1 || mode.shear != 1)
    m.binormal_shift.resize(2 * ring);
  if (mode.second != 1)
    m.second_face.resize(3 * ring);
  if (arm != 'N')
    m.central = prepare;
  m.observe = [](const Model &op, const Model::State &f, const Ledger &b,
                 const Loss &core) {
    flux::budget.record(op, f, b, core);
    split.record(op, f, b);
  };
}
inline void accepted(int step, double dt) {
  flux::accepted(step, dt);
  split.commit(step, dt);
}
} // namespace advection
