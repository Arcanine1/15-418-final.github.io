#include "scheduler.hpp"
#include "union_find.hpp"
#include <algorithm>
#include <type_traits>
#include <utility>

namespace scheduling {
Scheduler::ExecutionPlan Scheduler::build_plan(const Circuit& circuit, bool fuse) {
    ExecutionPlan plan;
    UnionFind components(circuit.num_qubits);
    // Union-find roots may change; group IDs remain stable.
    std::vector<GroupId> root_group(circuit.num_qubits);
    std::vector<int> local_bit(circuit.num_qubits, 0);
    std::vector<TaskId> tail;
    std::vector<std::vector<Gate>> pending;
    std::vector<bool> live;
    // initialize all data structures for each qubit in the circuit
    for (int q = 0; q < circuit.num_qubits; q++) {
        const GroupId id = plan.groups.size();
        root_group[q] = id;
        plan.groups.push_back({{q}});
        tail.push_back(plan.tasks.size());
        plan.tasks.push_back({Initialize{id}, {}});
        pending.emplace_back();
        live.push_back(true);
    }
    const auto flush = [&](GroupId id) {
        if (pending[id].empty())
            return;
        const TaskId next = plan.tasks.size();
        std::vector<Operation> operations;
        if (fuse) {
            operations = fuse_gates(pending[id]);
        } else {
            operations.reserve(pending[id].size());
            for (const auto& g : pending[id])
                std::visit([&](const auto& gate) { operations.emplace_back(gate); }, g);
        }
        plan.tasks.push_back({ApplyBatch{id, std::move(operations)}, {tail[id]}});
        tail[id] = next;
        std::vector<Gate>().swap(pending[id]);
    };
    for (const auto& gate : circuit.gates) {
        if (const auto* cx = std::get_if<CNOT>(&gate)) {
            const GroupId left = root_group[components.find(cx->control)];
            const GroupId right = root_group[components.find(cx->target)];
            GroupId output = left;
            if (left != right) {
                flush(left);
                flush(right);
                auto qubits = plan.groups[left].qubits;
                const auto& right_qubits = plan.groups[right].qubits;
                qubits.insert(qubits.end(), right_qubits.begin(), right_qubits.end());
                output = plan.groups.size();
                plan.groups.push_back({std::move(qubits)});
                pending.emplace_back();
                live.push_back(true);
                live[left] = live[right] = false;
                const TaskId merge = plan.tasks.size();
                plan.tasks.push_back({Merge{left, right, output}, {tail[left], tail[right]}});
                tail.push_back(merge);
                root_group[components.unite(cx->control, cx->target)] = output;
                for (std::size_t bit = 0; bit < plan.groups[output].qubits.size(); ++bit)
                    local_bit[plan.groups[output].qubits[bit]] = static_cast<int>(bit);
            }
            pending[output].emplace_back(CNOT{local_bit[cx->control], local_bit[cx->target]});
        } else {
            std::visit(
                [&](const auto& g) {
                    using G = std::decay_t<decltype(g)>;
                    if constexpr (!std::is_same_v<G, CNOT>) {
                        const GroupId id = root_group[components.find(g.target)];
                        auto local = g;
                        local.target = local_bit[g.target];
                        pending[id].emplace_back(local);
                    }
                },
                gate);
        }
    }
    for (GroupId id = 0; id < plan.groups.size(); ++id) {
        if (live[id]) {
            flush(id);
            plan.final_groups.push_back(id);
        }
    }
    return plan;
}

Scheduler::Scheduler(const Circuit& circuit, bool fuse)
    : plan_(build_plan(circuit, fuse)), successors_(plan_.tasks.size()), remaining_(plan_.tasks.size()),
      status_(plan_.tasks.size(), Status::Pending) {
    for (TaskId id = 0; id < plan_.tasks.size(); ++id) {
        auto dependencies = plan_.tasks[id].dependencies;
        std::sort(dependencies.begin(), dependencies.end());
        if (std::adjacent_find(dependencies.begin(), dependencies.end()) != dependencies.end())
            throw std::invalid_argument("duplicate task dependency");
        for (auto dependency : dependencies) {
            if (dependency >= id)
                throw std::invalid_argument("dependencies must precede their task");
            successors_[dependency].push_back(id);
        }
        remaining_[id] = dependencies.size();
        if (dependencies.empty()) {
            status_[id] = Status::Ready;
            ready_.push(id);
        }
    }
}

std::optional<ReadyTask> Scheduler::take_ready() {
    if (ready_.empty())
        return std::nullopt;
    const auto id = ready_.front();
    ready_.pop();
    status_[id] = Status::Running;
    return ReadyTask{id, plan_.tasks[id]};
}

const GroupInfo& Scheduler::group(GroupId id) const { return plan_.groups.at(id); }

void Scheduler::complete(TaskId id) {
    if (status_.at(id) != Status::Running)
        throw std::logic_error("only an in-flight task can complete");
    status_[id] = Status::Complete;
    ++completed_;
    for (auto successor : successors_[id]) {
        if (--remaining_[successor] == 0) {
            status_[successor] = Status::Ready;
            ready_.push(successor);
        }
    }
}

bool Scheduler::finished() const { return completed_ == plan_.tasks.size(); }

void write_grouped_state(const Scheduler& scheduler, const GroupResults<State>& results, int num_qubits,
                         const std::string& path) {
    std::ofstream output(path, std::ios::binary);
    if (!output)
        throw std::runtime_error("cannot open state output: " + path);
    // Stream the tensor product instead of allocating a full global state.
    for (size_t index = 0; index < (size_t{1} << num_qubits); ++index) {
        Complex amplitude{1, 0};
        for (auto id : scheduler.final_groups()) {
            const auto& qubits = scheduler.group(id).qubits;
            size_t local = 0;
            for (size_t bit = 0; bit < qubits.size(); ++bit)
                local |= ((index >> qubits[bit]) & size_t{1}) << bit;
            amplitude *= results.at(id).value().at(local);
        }
        const double pair[] = {amplitude.real(), amplitude.imag()};
        output.write(reinterpret_cast<const char*>(pair), sizeof(pair));
    }
    output.close();
    if (!output)
        throw std::runtime_error("failed to write state vector");
}
} // namespace scheduling