#include "circuit.hpp"

static int bounded_integer(const json& value, int low, int high) {
    if (!value.is_number_integer() || value < low || value > high)
        throw std::runtime_error("expected integer in [" + std::to_string(low) + ", " + std::to_string(high) + "]");
    return value.get<int>();
}

static Gate parse_gate(const json& g, int n) {
    if (!g.is_array() || g.empty())
        throw std::runtime_error("gate must be a nonempty array");
    const auto name = g.at(0).get<std::string>();
    const size_t arity = name == "CNOT" ? 3 : 2;
    if (g.size() != arity)
        throw std::runtime_error("wrong argument count for " + name);
    const int a = bounded_integer(g.at(1), 0, n - 1);
    if (name == "H")
        return H{a};
    if (name == "T")
        return T{a};
    if (name == "TDG" || name == "tdg")
        return T{a, true};
    if (name == "CNOT") {
        const int b = bounded_integer(g.at(2), 0, n - 1);
        if (a == b)
            throw std::runtime_error("CNOT control equals target");
        return CNOT{a, b};
    }
    throw std::runtime_error("unknown gate: " + name);
}

Circuit read_circuit(const std::string& path) {
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("cannot open circuit: " + path);
    const json data = json::parse(input);
    Circuit circuit{bounded_integer(data.at("qubits"), 1, 30), {}};
    const auto& gates = data.at("gates");
    if (!gates.is_array())
        throw std::runtime_error("gates must be an array");
    for (const auto& g : gates)
        circuit.gates.push_back(parse_gate(g, circuit.num_qubits));
    return circuit;
}

void write_state(const State& state, const std::string& path) {
    std::ofstream output(path, std::ios::binary);
    if (!output)
        throw std::runtime_error("cannot open state output: " + path);
    for (const auto& amplitude : state) {
        const double pair[] = {amplitude.real(), amplitude.imag()};
        output.write(reinterpret_cast<const char*>(pair), sizeof(pair));
    }
    output.close();
    if (!output)
        throw std::runtime_error("failed to write state vector");
}
