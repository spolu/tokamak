#pragma once
#include "../spatial/dg.hpp"

namespace twist {
using namespace spatial;

// Keep the exact work, penalty and lift paths. For a straight connection,
// replace the two overlaps from each upper cell by one unit-weight edge.
inline void configure(DG<2, true> &m, char arm) {
    using E = Poisson::Ends;
    switch (arm) {
    case 'C':
    case 'T':
        m.potential.set_ends(E::Cell);
        break;
    case 'Z':
    case 'F':
        m.potential.set_ends(E::Straight);
        break;
    case 'O':
        m.potential.set_ends(E::Free);
        break;
    case 'R':
        m.potential.set_ends(E::Reverse);
        break;
    case 'N':
        m.potential.set_ends(E::Node);
        break;
    default:
        throw std::runtime_error("unknown twist contrast");
    }
    if (arm != 'T' && arm != 'Z')
        return;
    auto &source = m.edges[2];
    std::vector<Edge> straight;
    int donor = -1, count = 0;
    for (auto e : source) {
        if (e.left / Y % Z != Z - 1) {
            straight.push_back(e);
        } else if (e.left != donor) {
            donor = e.left;
            straight.push_back({donor, at(donor / (Z * Y), donor % Y, 0), 1.});
            count++;
        }
    }
    if (count != LCFS * Y || straight.size() + count != source.size())
        throw std::runtime_error("unexpected twist edge count");
    source.swap(straight);
}
} // namespace twist
