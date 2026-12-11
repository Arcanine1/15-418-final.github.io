#include "circuit.hpp"
#include "fusion.hpp"
#include "scheduler.hpp"
#include "simulation_stats.hpp"
#include <algorithm>
#include <cuda_runtime.h>
#include <thread>
#include <type_traits>

namespace {
void check(cudaError_t result, const char* operation = "CUDA operation") {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

template <class V> using Scalar = decltype(V{}.x);

template <class V>
__host__ __device__ V make_value(Scalar<V> real, Scalar<V> imag) { return V{real, imag}; }

template <class V>
struct DeviceState {
    V* data = nullptr;
    explicit DeviceState(size_t bytes) {
        const auto result = cudaMalloc(reinterpret_cast<void**>(&data), bytes);
        if (result != cudaSuccess) {
            size_t available = 0, total = 0;
            std::string message = "cudaMalloc requesting " + std::to_string(bytes) +
                                  " bytes: " + cudaGetErrorString(result);
            if (cudaMemGetInfo(&available, &total) == cudaSuccess)
                message += " (free " + std::to_string(available) + " of " + std::to_string(total) + " bytes)";
            throw std::runtime_error(message);
        }
    }
    // All streams must be drained before destroying any remaining buffers.
    ~DeviceState() {
        if (data)
            cudaFree(data);
    }
    DeviceState(const DeviceState&) = delete;
    DeviceState& operator=(const DeviceState&) = delete;
};

struct StreamSlot {
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    std::optional<scheduling::ReadyTask> task;
    size_t next_gate = 0;

    StreamSlot() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create CUDA stream");
        const auto result = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
        if (result != cudaSuccess) {
            cudaStreamDestroy(stream);
            check(result, "create CUDA completion event");
        }
    }
    ~StreamSlot() {
        // Also drains partially submitted tasks when an exception unwinds execution.
        cudaStreamSynchronize(stream);
        cudaEventDestroy(done);
        cudaStreamDestroy(stream);
    }
    StreamSlot(const StreamSlot&) = delete;
    StreamSlot& operator=(const StreamSlot&) = delete;
};

// Insert a zero at the target bit: each k owns exactly one disjoint pair.
__device__ size_t pair_index(size_t k, size_t stride) {
    const size_t mask = stride - 1;
    return ((k & ~mask) << 1) | (k & mask);
}

template <class V>
struct DeviceMatrix2 {
    V m00, m01, m10, m11;
};

template <class V>
__device__ V multiply(V a, V b) { return make_value<V>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

template <class V>
__device__ V add(V a, V b) { return make_value<V>(a.x + b.x, a.y + b.y); }

template <class V>
__global__ void fused_single(V* state, size_t pairs, size_t stride, DeviceMatrix2<V> matrix) {
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x; k < pairs; k += size_t(blockDim.x) * gridDim.x) {
        const size_t i = pair_index(k, stride), j = i + stride;
        const V a = state[i], b = state[j];
        state[i] = add(multiply(matrix.m00, a), multiply(matrix.m01, b));
        state[j] = add(multiply(matrix.m10, a), multiply(matrix.m11, b));
    }
}

template <class V>
__global__ void initialize(V* state, size_t count) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(blockDim.x) * gridDim.x)
        state[i] = make_value<V>(i == 0 ? 1.0f : 0.0f, 0.0f);
}

template <class V>
__global__ void hadamard(V* state, size_t pairs, size_t stride) {
    const Scalar<V> scale = static_cast<Scalar<V>>(0.70710678118654752440);
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x; k < pairs; k += size_t(blockDim.x) * gridDim.x) {
        const size_t i = pair_index(k, stride), j = i + stride;
        const V a = state[i], b = state[j];
        state[i] = make_value<V>((a.x + b.x) * scale, (a.y + b.y) * scale);
        state[j] = make_value<V>((a.x - b.x) * scale, (a.y - b.y) * scale);
    }
}

template <class V>
__global__ void phase(V* state, size_t pairs, size_t stride, bool adjoint) {
    const Scalar<V> real = static_cast<Scalar<V>>(0.70710678118654752440);
    const Scalar<V> imag = adjoint ? -real : real;
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x; k < pairs; k += size_t(blockDim.x) * gridDim.x) {
        const size_t j = pair_index(k, stride) + stride;
        const V a = state[j];
        state[j] = make_value<V>(a.x * real - a.y * imag, a.x * imag + a.y * real);
    }
}

template <class V>
__global__ void controlled_not(V* state, size_t pairs, size_t stride, size_t control) {
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x; k < pairs; k += size_t(blockDim.x) * gridDim.x) {
        const size_t i = pair_index(k, stride);
        if (i & control) {
            const size_t j = i + stride;
            const V a = state[i];
            state[i] = state[j];
            state[j] = a;
        }
    }
}

template <class V>
__global__ void merge_states(V* output, const V* left, const V* right, size_t total,
                             size_t left_qubits) {
    const size_t left_mask = (size_t{1} << left_qubits) - 1;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += size_t(blockDim.x) * gridDim.x)
        output[idx] = multiply(left[idx & left_mask], right[idx >> left_qubits]);
}

// Bound pending launch metadata independently of circuit size.
constexpr size_t launches_per_chunk = 256;
constexpr unsigned threads = 256;
unsigned blocks_for(size_t count) {
    return static_cast<unsigned>(std::min(size_t{65535}, (count + threads - 1) / threads));
}

template <class V>
void apply_gate(V* state, size_t pairs, const H& gate, cudaStream_t stream = nullptr) {
    hadamard<V><<<blocks_for(pairs), threads, 0, stream>>>(state, pairs, size_t{1} << gate.target);
}
template <class V>
void apply_gate(V* state, size_t pairs, const T& gate, cudaStream_t stream = nullptr) {
    phase<V><<<blocks_for(pairs), threads, 0, stream>>>(state, pairs, size_t{1} << gate.target, gate.adjoint);
}
template <class V>
void apply_gate(V* state, size_t pairs, const CNOT& gate, cudaStream_t stream = nullptr) {
    controlled_not<V><<<blocks_for(pairs), threads, 0, stream>>>(state, pairs, size_t{1} << gate.target, size_t{1} << gate.control);
}
template <class V>
void apply_gate(V* state, size_t pairs, const Matrix& group, cudaStream_t stream = nullptr) {
    const auto convert = [](Complex value) {
        return make_value<V>(static_cast<Scalar<V>>(value.real()), static_cast<Scalar<V>>(value.imag()));
    };
    const DeviceMatrix2<V> matrix{convert(group.m00), convert(group.m01), convert(group.m10), convert(group.m11)};
    fused_single<V><<<blocks_for(pairs), threads, 0, stream>>>(state, pairs, size_t{1} << group.target, matrix);
}

// Chunked export avoids allocating another full state vector on the CPU.
template <class V>
void write_device_state(const V* state, size_t count, const std::string& path) {
    std::ofstream output(path, std::ios::binary);
    if (!output)
        throw std::runtime_error("cannot open state output: " + path);
    const size_t chunk_size = std::min(count, size_t{65536});
    std::vector<V> chunk(chunk_size);
    std::vector<Complex> converted(chunk_size);
    static_assert(sizeof(V) == 2 * sizeof(Scalar<V>));
    for (size_t offset = 0; offset < count; offset += chunk.size()) {
        const size_t current = std::min(chunk.size(), count - offset);
        check(cudaMemcpy(chunk.data(), state + offset, current * sizeof(V), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < current; ++i)
            converted[i] = Complex(chunk[i].x, chunk[i].y);
        output.write(reinterpret_cast<const char*>(converted.data()), current * sizeof(Complex));
    }
    output.close();
    if (!output)
        throw std::runtime_error("failed to write state vector");
}
template <class V>
int run_simulation(const Circuit& circuit, const std::optional<std::string>& output_file,
                   bool progress, bool schedule, bool fuse, size_t stream_count) {
    // Create the CUDA context before timing
    check(cudaFree(nullptr), "initialize CUDA context");
    using Clock = std::chrono::steady_clock;
    SimulationStats stats{schedule, true};
    stats.precision = std::is_same_v<V, float2> ? "single" : "double";
    const auto start = Clock::now();
    if (schedule) {
        scheduling::Scheduler scheduler(circuit, fuse);
        const auto planned = Clock::now();
        scheduling::GroupResults<DeviceState<V>> results(scheduler.group_count());
        // Declared after results so every stream drains before buffers are destroyed.
        std::vector<StreamSlot> slots(std::min(stream_count, size_t(circuit.num_qubits)));
        stats.cuda_streams = slots.size();
        size_t completed_tasks = 0;
        const auto submit_batch_chunk = [&](StreamSlot& slot, const scheduling::ApplyBatch& batch) {
            V* state = results[batch.group]->data;
            const size_t pairs = size_t{1} << (scheduler.group(batch.group).qubits.size() - 1);
            const size_t end = slot.next_gate + std::min(launches_per_chunk, batch.gates.size() - slot.next_gate);
            for (; slot.next_gate < end; ++slot.next_gate) {
                const auto& gate = batch.gates[slot.next_gate];
                std::visit([&](const auto& g) { apply_gate(state, pairs, g, slot.stream); }, gate);
                check(cudaGetLastError(), "launch gate kernel");
                stats.fused_groups += std::holds_alternative<Matrix>(gate);
                ++stats.gate_operations;
            }
        };
        while (!scheduler.finished()) {
            bool advanced = false;
            // Reap all completed work before dispatching newly ready dependencies.
            for (auto& slot : slots) {
                if (!slot.task)
                    continue;
                const auto status = cudaEventQuery(slot.done);
                if (status == cudaErrorNotReady)
                    continue;
                check(status, "query task completion event");
                // A chunk completing does not release the DAG task's dependents.
                if (const auto* batch = std::get_if<scheduling::ApplyBatch>(&slot.task->task.operation)) {
                    if (slot.next_gate < batch->gates.size()) {
                        submit_batch_chunk(slot, *batch);
                        check(cudaEventRecord(slot.done, slot.stream), "record batch chunk completion");
                        advanced = true;
                        continue;
                    }
                }
                // Inputs stay alive until the merge completion event succeeds.
                if (const auto* merge = std::get_if<scheduling::Merge>(&slot.task->task.operation)) {
                    results[merge->left].reset();
                    results[merge->right].reset();
                }
                scheduler.complete(slot.task->id);
                slot.task.reset();
                advanced = true;
                if (progress)
                    std::cerr << ++completed_tasks << " tasks completed\n";
            }
            for (auto& slot : slots) {
                if (slot.task)
                    continue;
                const auto ready = scheduler.take_ready();
                if (!ready)
                    break;
                slot.task.emplace(*ready);
                slot.next_gate = 0;
                const auto stream = slot.stream;
                std::visit(
                    [&](const auto& op) {
                        using Op = std::decay_t<decltype(op)>;
                        if constexpr (std::is_same_v<Op, scheduling::Initialize>) {
                            const size_t count = size_t{1} << scheduler.group(op.output).qubits.size();
                            results[op.output].emplace(count * sizeof(V));
                            initialize<V><<<blocks_for(count), threads, 0, stream>>>(results[op.output]->data, count);
                            check(cudaGetLastError(), "launch CUDA kernel");
                        } else if constexpr (std::is_same_v<Op, scheduling::ApplyBatch>) {
                            submit_batch_chunk(slot, op);
                        } else if constexpr (std::is_same_v<Op, scheduling::Merge>) {
                            const size_t left_qubits = scheduler.group(op.left).qubits.size();
                            const size_t total = size_t{1} << scheduler.group(op.output).qubits.size();
                            results[op.output].emplace(total * sizeof(V));
                            merge_states<V><<<blocks_for(total), threads, 0, stream>>>(
                                results[op.output]->data, results[op.left]->data, results[op.right]->data, total,
                                left_qubits);
                            check(cudaGetLastError(), "launch CUDA kernel");
                            ++stats.merge_operations;
                        }
                    },
                    ready->task.operation);
                check(cudaEventRecord(slot.done, stream), "record task completion");
                advanced = true;
            }
            if (!advanced && !scheduler.finished()) {
                const bool running = std::any_of(slots.begin(), slots.end(),
                                                 [](const auto& slot) { return slot.task.has_value(); });
                if (!running)
                    throw std::logic_error("scheduler stalled");
                // An empty ready queue can mean dependencies are still running.
                std::this_thread::yield();
            }
        }
        const auto end = Clock::now();
        if (output_file) {
            static_assert(sizeof(V) == 2 * sizeof(Scalar<V>));
            scheduling::GroupResults<State> host_results(scheduler.group_count());
            for (scheduling::GroupId id : scheduler.final_groups()) {
                const size_t count = size_t{1} << scheduler.group(id).qubits.size();
                std::vector<V> device_copy(count);
                check(cudaMemcpy(device_copy.data(), results[id]->data, count * sizeof(V), cudaMemcpyDeviceToHost));
                State host(count);
                for (size_t i = 0; i < count; ++i)
                    host[i] = Complex(device_copy[i].x, device_copy[i].y);
                host_results[id].emplace(std::move(host));
            }
            scheduling::write_grouped_state(scheduler, host_results, circuit.num_qubits, *output_file);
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
        const size_t count = size_t{1} << circuit.num_qubits;
        DeviceState<V> state(count * sizeof(V));
        initialize<V><<<blocks_for(count), threads>>>(state.data, count);
        check(cudaGetLastError(), "launch CUDA kernel");
        check(cudaDeviceSynchronize());
        const auto initialized = Clock::now();
        size_t last_percent = 0;
        size_t completed_gates = 0;
        for (const auto& gate : gates) {
            std::visit([&](const auto& g) { apply_gate(state.data, count / 2, g); }, gate);
            check(cudaGetLastError(), "launch CUDA kernel");
            const auto* matrix = std::get_if<Matrix>(&gate);
            completed_gates += matrix ? matrix->gate_count : 1;
            stats.fused_groups += matrix != nullptr;
            ++stats.gate_operations;
            if (stats.gate_operations % launches_per_chunk == 0)
                check(cudaStreamSynchronize(nullptr), "complete unscheduled gate chunk");
            const size_t percent = 100 * completed_gates / circuit.gates.size();
            if (progress && percent > last_percent) {
                std::cerr << percent << "% of gates submitted\n";
                last_percent = percent;
            }
        }
        // Include execution, not merely asynchronous launch time.
        check(cudaDeviceSynchronize());
        const auto end = Clock::now();
        if (progress)
            std::cerr << "100% of gates completed\n";
        if (output_file)
            write_device_state(state.data, count, *output_file);
        stats.record_times(start, planned, initialized, end);
    }
    std::cout << stats.to_json(circuit).dump() << '\n';
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        bool progress = false;
        bool schedule = true;
        bool fuse = true;
        std::string precision = "double";
        size_t stream_count = 4;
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
            } else if (option == "--streams") {
                if (argc <= 2)
                    throw std::runtime_error("--streams requires an integer in [1, 64]");
                const std::string value = argv[2];
                if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
                    throw std::runtime_error("--streams requires an integer in [1, 64]");
                stream_count = std::stoul(value);
                if (stream_count < 1 || stream_count > 64)
                    throw std::runtime_error("--streams requires an integer in [1, 64]");
                ++argv;
                --argc;
            } else
                throw std::runtime_error("unknown option: " + option);
            ++argv;
            --argc;
        }
        if (argc != 2 && argc != 3)
            throw std::runtime_error(
                "usage: simulator_cuda [--progress] [--no-schedule] [--no-fusion] [--streams N] [--precision single|double] CIRCUIT.json [STATE.bin]");
        const Circuit circuit = read_circuit(argv[1]);
        const std::optional<std::string> output_file = argc == 3 ? std::optional<std::string>{argv[2]} : std::nullopt;
        if (precision == "single")
            return run_simulation<float2>(circuit, output_file, progress, schedule, fuse, stream_count);
        return run_simulation<double2>(circuit, output_file, progress, schedule, fuse, stream_count);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
