// One fixed face rule and electrostatic map per process.
#define GF_INNER_LIBRARY
#include "../inner/evolve.cpp"
#include "face.hpp"

int main(int argc, char **argv) {
    if (argc != 7)
        return 2;
    std::string scheme = argv[4], path = argv[1];
    const auto name = path.substr(path.find_last_of('/') + 1);
    int sub = std::stoi(argv[5]), limit = std::stoi(argv[6]);
    if ((scheme != "N" && scheme != "P" && scheme != "X" && scheme != "M") ||
        (sub != 1000 && sub != 2000) || limit < 0 || limit > 9000)
        return 2;
    if (name == "00194_radial.bin") {
        odd::bank.steps = sub;
        int code = inner::solve(argv[1], argv[2], argv[3], true, sub, limit, true, false,
                                mixing::measured, scheme[0], mixing::accepted);
        projected::write();
        mixing::book.write();
        return code;
    }
    if (name != "00194_cold.bin" && name != "00194_k4_1_plus.bin" &&
        name != "00194_k4_1_minus.bin" &&
        !(sub == 1000 && (name == "00194_k4_2_plus.bin" || name == "00194_k4_2_minus.bin")))
        return 2;
    int code = inner::solve(argv[1], argv[2], argv[3], true, sub, limit, true, true, mixing::probe,
                            scheme[0]);
    std::cout << "JUMP_CALLS " << mixing::book.calls << '\n';
    std::cout << "PROBE_WORK " << odd::bank.work << '\n';
    return code;
}
