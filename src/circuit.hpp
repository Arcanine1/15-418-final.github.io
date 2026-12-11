#pragma once

#include <chrono>
#include <cmath>
#include <complex>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

using Complex = std::complex<double>;
using State = std::vector<Complex>;
using json = nlohmann::json;
struct H {
    int target;
};
struct T {
    int target;
    bool adjoint = false;
};
struct CNOT {
    int control;
    int target;
};
using Gate = std::variant<H, T, CNOT>;
struct Circuit {
    int num_qubits;
    std::vector<Gate> gates;
};

[[nodiscard]] Circuit read_circuit(const std::string& path);
void write_state(const State& state, const std::string& path);
