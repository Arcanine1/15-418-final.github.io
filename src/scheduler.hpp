#pragma once
#include "fusion.hpp"
#include <cstddef>
#include <optional>
#include <queue>

namespace scheduling {
using TaskId = std::size_t;
using GroupId = std::size_t;

struct GroupInfo {
    // Local bit -> original qubit.
    std::vector<int> qubits;
};

using Operation = FusedGate;

struct Initialize {
    GroupId output;
};

struct ApplyBatch {
    GroupId group;
    std::vector<Operation> gates; // Local qubit indices; executed in order.
};

struct Merge {
    GroupId left;
    GroupId right;
    GroupId output;
};

struct Task {
    std::variant<Initialize, ApplyBatch, Merge> operation;
    std::vector<TaskId> dependencies;
};

struct ReadyTask {
    TaskId id;
    const Task& task; // Valid while the scheduler remains alive and unmoved.
};

// Single-coordinator API; executors own state and run tasks.
class Scheduler {
  public:
    explicit Scheduler(const Circuit& circuit, bool fuse = true);

    // Claim one task; nullopt means none is currently ready.
    std::optional<ReadyTask> take_ready();
    const GroupInfo& group(GroupId id) const;
    std::size_t group_count() const { return plan_.groups.size(); }
    const std::vector<GroupId>& final_groups() const { return plan_.final_groups; }

    // Call after results are ready (CUDA event completion, not submission).
    void complete(TaskId id);
    bool finished() const; // Includes in-flight tasks.

  private:
    struct ExecutionPlan {
        std::vector<GroupInfo> groups;
        std::vector<Task> tasks;
        std::vector<GroupId> final_groups;
    };
    static ExecutionPlan build_plan(const Circuit& circuit, bool fuse);

    enum class Status { Pending, Ready, Running, Complete };
    ExecutionPlan plan_;
    std::vector<std::vector<TaskId>> successors_;
    std::vector<std::size_t> remaining_;
    std::vector<Status> status_;
    std::queue<TaskId> ready_;
    std::size_t completed_ = 0;
};

// Preallocate one slot per group. Retire merge inputs only after completion.
template <class Buffer> using GroupResults = std::vector<std::optional<Buffer>>;

// Export final tensor factors in original (q0 least-significant) qubit order.
void write_grouped_state(const Scheduler& scheduler, const GroupResults<State>& results, int num_qubits,
                         const std::string& path);

} // namespace scheduling