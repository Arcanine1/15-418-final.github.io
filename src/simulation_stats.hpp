#pragma once
#include "circuit.hpp"

// Shared output schema for the CPU and CUDA executors.
struct SimulationStats {
    using Clock = std::chrono::steady_clock;
    bool scheduled;
    bool cuda;
    size_t gate_operations = 0, fused_groups = 0, merge_operations = 0;
    size_t groups_created = 0, final_groups = 0;
    size_t cuda_streams = 0;
    const char* precision = "double";
    double planning_seconds = 0, kernel_seconds = 0, simulation_seconds = 0;

    void record_times(Clock::time_point start, Clock::time_point planned, Clock::time_point kernel_start,
                      Clock::time_point end) {
        planning_seconds = std::chrono::duration<double>(planned - start).count();
        kernel_seconds = std::chrono::duration<double>(end - kernel_start).count();
        simulation_seconds = std::chrono::duration<double>(end - start).count();
    }

    json to_json(const Circuit& circuit) const {
        json result{{"qubits", circuit.num_qubits},
                    {"gates", circuit.gates.size()},
                    {"scheduled", scheduled},
                    {"precision", precision},
                    {"fusion", scheduled ? "scheduled_entanglement_groups" : "precomputed_same_target"},
                    {cuda ? "gate_kernel_launches" : "gate_operations", gate_operations},
                    {"fused_groups", fused_groups},
                    {scheduled ? "schedule_seconds" : "fusion_seconds", planning_seconds},
                    {"kernel_seconds", kernel_seconds},
                    {"simulation_seconds", simulation_seconds}};
        if (scheduled) {
            result["groups_created"] = groups_created;
            result["final_groups"] = final_groups;
            result[cuda ? "merge_kernel_launches" : "merge_operations"] = merge_operations;
        }
        if (cuda && scheduled) {
            result["cuda_streams"] = cuda_streams;
        }
        return result;
    }
};
