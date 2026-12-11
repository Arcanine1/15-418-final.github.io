#pragma once
#include "circuit.hpp"
#include <cstddef>
#include <variant>
#include <vector>

struct Matrix {
    int target;
    Complex m00{1, 0}, m01{0, 0}, m10{0, 0}, m11{1, 0};
    std::size_t gate_count = 0; // Number of source gates represented.
};

using FusedGate = std::variant<H, T, CNOT, Matrix>;
[[nodiscard]] std::vector<FusedGate> fuse_gates(const std::vector<Gate>& gates, bool enabled = true);