// One frozen two-microsecond NT interval per process.
#define GF_INNER_LIBRARY
#include "../inner/evolve.cpp"
#include "budget.hpp"

int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  std::string scheme = argv[4];
  int sub = std::stoi(argv[5]), limit = std::stoi(argv[6]);
  if (scheme.size() != 1 ||
      std::string("NIOXYMDB").find(scheme) == std::string::npos ||
      (sub != 1000 && sub != 2000) || limit < 0 || limit > 9000)
    return 2;
  flux::budget.steps = sub;
  int code = inner::solve(argv[1], argv[2], argv[3], true, sub, limit, true,
                          false, flux::configure, scheme[0], flux::accepted);
  flux::budget.write();
  return code;
}
