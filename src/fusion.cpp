#include "fusion.hpp"
#include <optional>

static std::optional<int> single_target(const Gate& gate) noexcept {
    if (const auto* h = std::get_if<H>(&gate))
        return h->target;
    if (const auto* t = std::get_if<T>(&gate))
        return t->target;
    return std::nullopt;
}

std::vector<FusedGate> fuse_gates(const std::vector<Gate>& gates, bool enabled) {
    std::vector<FusedGate> result;
    if (!enabled) {
        result.reserve(gates.size());
        for (const auto& gate : gates)
            std::visit([&](const auto& g) { result.emplace_back(g); }, gate);
        return result;
    }
    // 1/sqrt(2); std::sqrt is not constexpr in C++17.
    constexpr double scale = 0.70710678118654752440;
    for (std::size_t begin = 0; begin < gates.size();) {
        const auto target = single_target(gates[begin]);
        if (!target) {
            result.emplace_back(std::get<CNOT>(gates[begin++]));
            continue;
        }
        Matrix matrix{*target};
        std::size_t end = begin;
        while (end < gates.size() && single_target(gates[end]) == target) {
            // Left-multiply: the next gate acts after the accumulated matrix.
            if (std::holds_alternative<H>(gates[end])) {
                const auto a = matrix.m00, b = matrix.m01;
                const auto c = matrix.m10, d = matrix.m11;
                matrix.m00 = (a + c) * scale;
                matrix.m01 = (b + d) * scale;
                matrix.m10 = (a - c) * scale;
                matrix.m11 = (b - d) * scale;
            } else {
                const auto& t = std::get<T>(gates[end]);
                const Complex phase{scale, t.adjoint ? -scale : scale};
                matrix.m10 *= phase;
                matrix.m11 *= phase;
            }
            ++end;
        }
        matrix.gate_count = end - begin;
        if (matrix.gate_count == 1)
            std::visit([&](const auto& gate) { result.emplace_back(gate); }, gates[begin]);
        else
            result.emplace_back(matrix);
        begin = end;
    }
    return result;
}