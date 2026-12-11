#!/usr/bin/env python3
"""Always check the selected circuit against Qiskit Aer CPU, then measure its runtime."""

import argparse
import json
import os
import random
import statistics
import subprocess
import tempfile
import time
from itertools import islice
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

ROOT = Path(__file__).resolve().parent


def build(implementation="serial"):
    cuda = implementation == "cuda"
    binary = ROOT / ("simulator_cuda" if cuda else "simulator")
    source = ROOT / ("simulator_cuda.cu" if cuda else "simulator.cpp")
    modules = ("circuit", "fusion", "scheduler", "union_find")
    common_sources = [ROOT / f"{name}.cpp" for name in modules]
    dependencies = [
        source,
        *common_sources,
        *(ROOT / f"{name}.hpp" for name in modules),
        ROOT / "simulation_stats.hpp",
        ROOT / "include/nlohmann/json.hpp",
    ]
    if not binary.exists() or any(
        p.stat().st_mtime > binary.stat().st_mtime for p in dependencies
    ):
        subprocess.run(
            [
                (
                    os.environ.get("NVCC", "nvcc")
                    if cuda
                    else os.environ.get("CXX", "c++")
                ),
                "-O3",
                "-std=c++17",
                *(["-Xcompiler=-Wall,-Wextra"] if cuda else ["-Wall", "-Wextra"]),
                "-I",
                str(ROOT / "include"),
                str(source),
                *map(str, common_sources),
                "-o",
                str(binary),
            ],
            check=True,
        )
    return binary


def read_circuit(path):
    data = json.loads(path.read_text())
    n = data["qubits"]
    if type(n) is not int or not 1 <= n <= 30:
        raise ValueError("qubit count must be an integer between 1 and 30")
    gates = data["gates"]
    if not isinstance(gates, list):
        raise ValueError("gates must be an array")
    for g in gates:
        if isinstance(g, list) and g and g[0] == "tdg":
            g[0] = "TDG"
        if not isinstance(g, list) or not g or g[0] not in ("H", "T", "TDG", "CNOT"):
            raise ValueError(f"invalid gate: {g}")
        if len(g) != (3 if g[0] == "CNOT" else 2):
            raise ValueError(f"wrong argument count: {g}")
        if any(type(q) is not int or not 0 <= q < n for q in g[1:]):
            raise ValueError(f"invalid qubit index: {g}")
        if g[0] == "CNOT" and g[1] == g[2]:
            raise ValueError("CNOT control equals target")
    return n, gates


def write_circuit(path, n, gates):
    path.write_text(json.dumps({"qubits": n, "gates": gates}, indent=2) + "\n")


def random_gates(n, count, seed):
    rng = random.Random(seed)
    gates = []
    for _ in range(count):
        name = rng.choice(("H", "T", "TDG", "CNOT") if n > 1 else ("H", "T", "TDG"))
        qs = rng.sample(range(n), 2) if name == "CNOT" else [rng.randrange(n)]
        gates.append((name, *qs))
    return gates


def reference_circuit(n, gates, initial_state=None):
    circuit = QuantumCircuit(n)
    if initial_state is not None:
        circuit.set_statevector(initial_state)
    for name, *qs in gates:
        {"H": circuit.h, "T": circuit.t, "TDG": circuit.tdg, "CNOT": circuit.cx}[name](
            *qs
        )
    circuit.save_statevector()
    return circuit


def backend(threads=0):
    return AerSimulator(
        method="statevector",
        device="CPU",
        precision="double",
        max_parallel_threads=threads,
        max_parallel_experiments=1,
        max_parallel_shots=1,
        fusion_enable=True,
        enable_truncation=False,
        zero_threshold=0,
    )


def run_cpp(
    binary,
    circuit,
    output=None,
    progress=False,
    cuda_streams=None,
    schedule=True,
    fusion=True,
    precision=None,
):
    command = [str(binary)]
    if progress:
        command.append("--progress")
    if not schedule:
        command.append("--no-schedule")
    if not fusion:
        command.append("--no-fusion")
    if cuda_streams is not None:
        command.extend(["--streams", str(cuda_streams)])
    if precision is not None:
        command.extend(["--precision", precision])
    command.append(str(circuit))
    if output is not None:
        command.append(str(output))
    start = time.perf_counter()
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    wall = time.perf_counter() - start
    return json.loads(result.stdout), wall


def run_reference(sim, circuit):
    start = time.perf_counter()
    result = sim.run(circuit, shots=1).result()
    if not result.success:
        raise RuntimeError(f"Aer failed: {result.status}")
    state = np.asarray(result.get_statevector(circuit), dtype=np.complex128)
    return state, time.perf_counter() - start


def run_reference_chunked(sim, n, gates, chunk_size, progress=False):
    if chunk_size < 1:
        raise ValueError("reference chunk size must be positive")
    start = time.perf_counter()
    state = None
    pending = iter(gates)
    total = max(1, (len(gates) + chunk_size - 1) // chunk_size)
    for index in range(total):
        circuit = reference_circuit(n, islice(pending, chunk_size), state)
        state, _ = run_reference(sim, circuit)
        # Release the circuit, including its input state, before building the next.
        del circuit
        if progress:
            print(f"Aer reference chunk {index + 1}/{total} completed", flush=True)
    return state, time.perf_counter() - start


def compare(actual, expected, atol=1e-8):
    if actual.shape != expected.shape:
        raise AssertionError(f"shape mismatch: {actual.shape} vs {expected.shape}")
    # Exact gate conventions should agree even without global-phase alignment.
    error = float(np.max(np.abs(actual - expected)))
    passed = bool(np.all(np.isfinite(actual)) and error <= atol)
    return {"passed": passed, "max_amplitude_error": error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("serial", "cuda"),
        default="serial",
        help="simulator to build, validate against Aer CPU, and benchmark (default: serial)",
    )
    parser.add_argument(
        "--no-schedule",
        action="store_true",
        help="disable entanglement-partitioned scheduling in the simulator",
    )
    parser.add_argument(
        "--no-fusion",
        action="store_true",
        help="disable single-qubit gate fusion in the simulator",
    )
    parser.add_argument(
        "--circuit",
        type=Path,
        help="input circuit; otherwise generate a seeded random circuit",
    )
    parser.add_argument(
        "--cuda-streams",
        type=int,
        default=None,
        help="CUDA scheduler stream count (1..64; default: 4)",
    )
    parser.add_argument(
        "--precision", choices=("single", "double"), default="double",
        help="simulator state precision for either backend (default: double)",
    )
    parser.add_argument("--qubits", type=int, default=16)
    parser.add_argument("--gates", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--progress",
        action="store_true",
        help="show simulator progress during warmups and timed runs",
    )
    parser.add_argument(
        "--reference-threads",
        type=int,
        default=0,
        help="Aer CPU thread limit (default: 0, use available CPU cores)",
    )
    parser.add_argument(
        "--reference-chunk-gates",
        type=int,
        default=100_000,
        help="maximum gates per Aer reference circuit (default: 100000)",
    )
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument(
        "--json", type=Path, help="save all timing samples and correctness metrics"
    )
    args = parser.parse_args()
    if (
        not 1 <= args.qubits <= 30
        or args.gates < 0
        or args.repeats < 1
        or args.warmups < 0
    ):
        parser.error(
            "require 1..30 qubits, nonnegative gates/warmups, and positive repeats"
        )
    if args.cuda_streams is not None:
        if args.backend != "cuda" or not 1 <= args.cuda_streams <= 64:
            parser.error(
                "--cuda-streams requires --backend cuda and a value in [1, 64]"
            )
    if args.reference_chunk_gates < 1:
        parser.error("--reference-chunk-gates must be positive")
    if args.reference_threads < 0:
        parser.error("--reference-threads must be nonnegative")
    if not np.isfinite(args.atol) or args.atol <= 0:
        parser.error("atol must be finite and positive")
    binary = build(args.backend)
    print(f"{args.backend} binary ready")
    timing_prefix = "cuda" if args.backend == "cuda" else "cpp"
    use_schedule = not args.no_schedule
    use_fusion = not args.no_fusion
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        path = args.circuit
        if path is None:
            path = tmp / "circuit.json"
            write_circuit(
                path, args.qubits, random_gates(args.qubits, args.gates, args.seed)
            )
        n, gates = read_circuit(path)
        reference_setup_start = time.perf_counter()
        sim = backend(args.reference_threads)
        chunked_reference = len(gates) > args.reference_chunk_gates
        circuit = None if chunked_reference else reference_circuit(n, gates)
        reference_setup_seconds = time.perf_counter() - reference_setup_start
        print(f"Running {len(gates)} gates on {n} qubits")
        samples = []
        for run_index in range(args.warmups + args.repeats):
            # Reuse the first execution for validation, including a warmup if present.
            output = tmp / "state.bin" if run_index == 0 else None
            cpp, wall = run_cpp(
                binary,
                path,
                output,
                progress=args.progress,
                cuda_streams=args.cuda_streams,
                schedule=use_schedule,
                fusion=use_fusion,
                precision=args.precision,
            )
            if chunked_reference:
                expected, aer = run_reference_chunked(
                    sim, n, gates, args.reference_chunk_gates, progress=args.progress
                )
            else:
                expected, aer = run_reference(sim, circuit)
            if run_index == 0:
                actual = np.fromfile(output, dtype=np.complex128)
                correctness = compare(actual, expected, args.atol)
                correctness["aer_run_wall_s"] = aer
                del actual
                if not correctness["passed"]:
                    raise AssertionError(f"correctness check failed: {correctness}")
                print(f"Reference validation: {aer:.6f} s", flush=True)
            del expected
            if run_index < args.warmups:
                continue
            samples.append(
                {
                    f"{timing_prefix}_kernel_s": cpp["kernel_seconds"],
                    f"{timing_prefix}_simulation_s": cpp["simulation_seconds"],
                    f"{timing_prefix}_process_wall_s": wall,
                    "aer_run_wall_s": aer,
                }
            )
        report = {
            "backend": args.backend,
            "schedule": use_schedule,
            "fusion": use_fusion,
            "warmups": args.warmups,
            "validation_run": "warmup" if args.warmups else "sample",
            "state_export_sample_indices": [] if args.warmups else [0],
            "qubits": n,
            "gates": len(gates),
            "seed": args.seed if args.circuit is None else None,
            "reference_options": {
                "max_parallel_threads": args.reference_threads,
                "mode": "chunked" if chunked_reference else "whole_circuit",
                "chunk_gate_limit": args.reference_chunk_gates,
                "chunk_count": max(
                    1,
                    (len(gates) + args.reference_chunk_gates - 1)
                    // args.reference_chunk_gates,
                ),
                "run_timing_includes_chunk_setup": chunked_reference,
                "fusion_enable": True,
                "enable_truncation": False,
            },
            "reference_setup_s": reference_setup_seconds,
            "correctness": correctness,
            "execution": {
                key: cpp[key]
                for key in (
                    "schedule",
                    "fusion",
                    "gate_kernel_launches",
                    "gate_operations",
                    "merge_operations",
                    "fused_groups",
                    "groups_created",
                    "final_groups",
                    "cuda_streams",
                    "precision",
                )
                if key in cpp
            },
            "samples": samples,
            "median_seconds": {
                k: statistics.median(s[k] for s in samples) for k in samples[0]
            },
        }
        print(json.dumps(report, indent=2))
        if args.json:
            args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
