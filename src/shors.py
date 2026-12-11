"""Export an MQT Bench Shor instance or an OpenQASM 2 circuit as simulator JSON."""

import argparse
import json
from functools import lru_cache
from itertools import islice
from math import gcd
from pathlib import Path
from tempfile import NamedTemporaryFile

from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit.library import PhaseGate, RZGate, UGate

GATE_NAMES = {"h": "H", "t": "T", "tdg": "TDG", "cx": "CNOT"}


def compile_operation(op):
    local = QuantumCircuit(op.num_qubits)
    local.append(op, local.qubits)
    compiled = transpile(
        local, basis_gates=list(GATE_NAMES), optimization_level=1, seed_transpiler=1
    )
    return [
        (
            GATE_NAMES[i.operation.name],
            tuple(compiled.find_bit(q).index for q in i.qubits),
        )
        for i in compiled.data
        if i.operation.name != "barrier"
    ]


@lru_cache(maxsize=2048)
def compile_rotation(gate_class, params):
    return compile_operation(gate_class(*params))


def iter_gates(circuit):
    if not 1 <= circuit.num_qubits <= 30:
        raise ValueError(
            f"unsupported circuit width: {circuit.num_qubits} (expected 1..30)"
        )
    unitary = circuit.remove_final_measurements(inplace=False)
    for inst in unitary.data:
        op = inst.operation
        if op.name == "barrier":
            continue
        if inst.clbits or op.name in {"measure", "reset", "initialize", "delay"}:
            raise ValueError(f"unsupported state-vector instruction: {op.name}")
        indices = [unitary.find_bit(q).index for q in inst.qubits]
        if op.name in GATE_NAMES:
            yield [GATE_NAMES[op.name], *indices]
            continue
        if op.base_class in (UGate, PhaseGate, RZGate):
            expansion = compile_rotation(op.base_class, tuple(op.params))
        else:
            expansion = compile_operation(op)
        for name, qubits in expansion:
            yield [name, *(indices[i] for i in qubits)]


def to_simulator_json(circuit):
    return {"qubits": circuit.num_qubits, "gates": list(iter_gates(circuit))}


def write_json(circuit, path):
    # Large Shor instances expand to millions of gates. Keep only one batch in memory.
    gates = iter_gates(circuit)
    count = 0
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as output:
        temp = Path(output.name)
        try:
            output.write('{"qubits": %d, "gates": [' % circuit.num_qubits)
            while batch := list(islice(gates, 4096)):
                if count:
                    output.write(",")
                output.write(json.dumps(batch, separators=(",", ":"))[1:-1])
                count += len(batch)
            output.write("]}\n")
            output.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("N", nargs="?", type=int, help="odd modulus for order finding")
    parser.add_argument(
        "--base", type=int, help="modular exponentiation base (default 2)"
    )
    parser.add_argument("-o", "--output", type=Path, default=Path("gates.json"))
    args = parser.parse_args()
    n = args.N
    if n < 3 or n % 2 == 0:
        parser.error("MQT order finding requires an odd modulus of at least 3")
    base = 2 if args.base is None else args.base
    if not 1 < base < n or gcd(base, n) != 1:
        parser.error("--base must be between 2 and N-1 and coprime to N")
    width = 4 * n.bit_length() + 2
    if width > 30:
        parser.error(f"MQT needs {width} qubits for N={n}. The simulator supports 30.")
    from mqt.bench.benchmarks.shor import create_circuit_from_num_and_coprime

    circuit = create_circuit_from_num_and_coprime(n, base)
    count = write_json(circuit, args.output)
    print(f"Wrote {count} gates on {circuit.num_qubits} qubits to {args.output}")


if __name__ == "__main__":
    main()
