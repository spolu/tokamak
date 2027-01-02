// One autonomous frame-4 to frame-5 evolution. Zero budget: inspect the origin
// only.
#define GF_INNER_LIBRARY
#include "../inner/evolve.cpp"
#include "mean.hpp"

int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  std::string scheme = argv[4];
  int sub = std::stoi(argv[5]), limit = std::stoi(argv[6]);
  if (scheme.size() != 1 ||
      std::string("NZCSLHRT").find(scheme) == std::string::npos ||
      (sub != 1000 && sub != 2000) || limit < 0 || limit > 9000)
    return 2;
  flux::budget.steps = sub;
  int code =
      inner::solve(argv[1], argv[2], argv[3], true, sub, limit, true, false,
                   advection::configure, scheme[0], advection::accepted);
  flux::budget.write();
  advection::split.write();
  return code;
}
