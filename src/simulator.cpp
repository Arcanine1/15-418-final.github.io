#include "fusion.hpp"
#include "scheduler.hpp"
#include "simulation_stats.hpp"
#include <type_traits>

template <class Real> using CpuComplex = std::complex<Real>;
template <class Real> using CpuState = std::vector<CpuComplex<Real>>;

// Qubit q is bit q of the amplitude index (q0 is least significant).
template <class Real>
void apply_gate(CpuState<Real>& state, const H& gate) {
    const size_t stride = size_t{1} << gate.target;
    const Real scale = Real{1} / std::sqrt(Real{2});
    for (size_t base = 0; base < state.size(); base += 2 * stride)
        for (size_t offset = 0; offset < stride; ++offset) {
            const size_t i = base + offset, j = i + stride;
            const auto a = state[i], b = state[j];
            state[i] = (a + b) * scale;
            state[j] = (a - b) * scale;
        }
}

template <class Real>
void apply_gate(CpuState<Real>& state, const T& gate) {
    const size_t stride = size_t{1} << gate.target;
    const Real scale = Real{1} / std::sqrt(Real{2});
    const CpuComplex<Real> phase{scale, gate.adjoint ? -scale : scale};
    for (size_t base = 0; base < state.size(); base += 2 * stride)
        for (size_t offset = 0; offset < stride; ++offset)
            state[base + stride + offset] *= phase;
}

template <class Real>
void apply_gate(CpuState<Real>& state, const CNOT& gate) {
    const size_t control = size_t{1} << gate.control;
    const size_t target = size_t{1} << gate.target;
    for (size_t i = 0; i < state.size(); ++i)
        if ((i & control) && !(i & target))
            std::swap(state[i], state[i | target]);
}

template <class Real>
void apply_gate(CpuState<Real>& state, const Matrix& group) {
    const size_t stride = size_t{1} << group.target;
    const auto m00 = static_cast<CpuComplex<Real>>(group.m00);
    const auto m01 = static_cast<CpuComplex<Real>>(group.m01);
    const auto m10 = static_cast<CpuComplex<Real>>(group.m10);
    const auto m11 = static_cast<CpuComplex<Real>>(group.m11);
    for (size_t base = 0; base < state.size(); base += 2 * stride)
        for (size_t offset = 0; offset < stride; ++offset) {
            const size_t i = base + offset, j = i + stride;
            const auto a = state[i], b = state[j];
            state[i] = m00 * a + m01 * b;
            state[j] = m10 * a + m11 * b;
        }
}

template <class Real>
int run_simulation(const Circuit& circuit, const std::optional<std::string>& output_file,
                   bool progress, bool schedule, bool fuse) {
    using Clock = std::chrono::steady_clock;
    SimulationStats stats{schedule, false};
    stats.precision = std::is_same_v<Real, float> ? "single" : "double";
    const auto start = Clock::now();
    if (schedule) {
        scheduling::Scheduler scheduler(circuit, fuse);
        const auto planned = Clock::now();
        scheduling::GroupResults<CpuState<Real>> results(scheduler.group_count());
        size_t completed_tasks = 0;
        while (auto ready = scheduler.take_ready()) {
            std::visit(
                [&](const auto& op) {
                    using Op = std::decay_t<decltype(op)>;
                    if constexpr (std::is_same_v<Op, scheduling::Initialize>) {
                        CpuState<Real> state(size_t{1} << scheduler.group(op.output).qubits.size(),
                                         CpuComplex<Real>{0.0f, 0.0f});
                        state[0] = 1.0f;
                        results[op.output].emplace(std::move(state));
                    } else if constexpr (std::is_same_v<Op, scheduling::ApplyBatch>) {
                        CpuState<Real>& state = results[op.group].value();
                        for (const auto& gate : op.gates) {
                            std::visit([&](const auto& g) { apply_gate(state, g); }, gate);
                            stats.fused_groups += std::holds_alternative<Matrix>(gate);
                            ++stats.gate_operations;
                        }
                    } else if constexpr (std::is_same_v<Op, scheduling::Merge>) {
                        const CpuState<Real>& left = results[op.left].value();
                        const CpuState<Real>& right = results[op.right].value();
                        const size_t left_qubits = scheduler.group(op.left).qubits.size();
                        CpuState<Real> merged(left.size() * right.size());
                        for (size_t r = 0; r < right.size(); ++r)
                            for (size_t l = 0; l < left.size(); ++l)
                                merged[(r << left_qubits) | l] = left[l] * right[r];
                        results[op.output].emplace(std::move(merged));
                        results[op.left].reset();
                        results[op.right].reset();
                        ++stats.merge_operations;
                    }
                },
                ready->task.operation);
            scheduler.complete(ready->id);
            if (progress)
                std::cerr << ++completed_tasks << " tasks completed\n";
        }
        if (!scheduler.finished())
            throw std::logic_error("scheduler stalled");
        const auto end = Clock::now();

        if (output_file) {
            scheduling::GroupResults<State> double_results(scheduler.group_count());
            for (scheduling::GroupId id : scheduler.final_groups()) {
                const auto& src = results[id].value();
                double_results[id].emplace(src.begin(), src.end());
            }
            scheduling::write_grouped_state(scheduler, double_results, circuit.num_qubits, *output_file);
        }
        stats.record_times(start, planned, planned, end);
        stats.groups_created = scheduler.group_count();
        stats.final_groups = scheduler.final_groups().size();
    } else {
        std::vector<FusedGate> gates;
        if (fuse) {
            gates = fuse_gates(circuit.gates);
        } else {
            gates.reserve(circuit.gates.size());
            for (const auto& gate : circuit.gates)
                std::visit([&](const auto& g) { gates.emplace_back(g); }, gate);
        }
        const auto planned = Clock::now();
        CpuState<Real> state(size_t{1} << circuit.num_qubits, CpuComplex<Real>{0.0f, 0.0f});
        state[0] = 1.0f;
        const auto initialized = Clock::now();
        const size_t total = circuit.gates.size();
        size_t last_percent = 0;
        size_t completed_gates = 0;
        for (const auto& gate : gates) {
            std::visit([&](const auto& g) { apply_gate(state, g); }, gate);
            const auto* matrix = std::get_if<Matrix>(&gate);
            completed_gates += matrix ? matrix->gate_count : 1;
            stats.fused_groups += matrix != nullptr;
            ++stats.gate_operations;
            const size_t percent = 100 * completed_gates / total;
            if (progress && percent > last_percent) {
                std::cerr << percent << "% of gates completed\n";
                last_percent = percent;
            }
        }
        if (progress && total == 0)
            std::cerr << "100% of gates completed (empty circuit)\n";
        const auto end = Clock::now();

        if (output_file) {
            State double_state(state.begin(), state.end());
            write_state(double_state, *output_file);
        }
        stats.record_times(start, planned, initialized, end);
    }
    std::cout << stats.to_json(circuit).dump() << '\n';
    return 0;
}

int main(int argc, char** argv) {
    try {
        bool progress = false;
        bool schedule = true;
        bool fuse = true;
        std::string precision = "double";
        while (argc > 1 && std::string(argv[1]).rfind("--", 0) == 0) {
            const std::string option = argv[1];
            if (option == "--progress")
                progress = true;
            else if (option == "--no-schedule")
                schedule = false;
            else if (option == "--no-fusion")
                fuse = false;
            else if (option == "--precision") {
                if (argc <= 2)
                    throw std::runtime_error("--precision requires single or double");
                precision = argv[2];
                if (precision != "single" && precision != "double")
                    throw std::runtime_error("--precision requires single or double");
                ++argv;
                --argc;
            } else
                throw std::runtime_error("unknown option: " + option);
            ++argv;
            --argc;
        }
        if (argc != 2 && argc != 3)
            throw std::runtime_error(
                "usage: simulator [--progress] [--no-schedule] [--no-fusion] [--precision single|double] CIRCUIT.json [STATE.bin]");
        const Circuit circuit = read_circuit(argv[1]);
        const std::optional<std::string> output_file = argc == 3 ? std::optional<std::string>{argv[2]} : std::nullopt;

        if (precision == "single")
            return run_simulation<float>(circuit, output_file, progress, schedule, fuse);
        return run_simulation<double>(circuit, output_file, progress, schedule, fuse);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
