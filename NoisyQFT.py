import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit_aer.primitives import SamplerV2 as Sampler

# QFT
def make_qft(n):
    qft = QuantumCircuit(n, name="QFT")
    for i in reversed(range(n)):
        qft.h(i)
        for j in range(i):
            qft.cp(np.pi / 2 ** (i - j), j, i)
    for k in range(n // 2):
        qft.swap(k, n - k - 1)
    return qft

# Noisy signal
rng = np.random.default_rng(42)
n = 4
N = 2 ** n
f = 3
t = np.arange(N)

signal = np.sin(2 * np.pi * f * t / N) + rng.normal(0, 0.3, N)
x = signal / np.linalg.norm(signal)
# plt.plot(t, signal)
# plt.title("Noisy input signal")
# plt.xlabel("Time")
# plt.ylabel("Amplitude")
# plt.show()

# show this if you want to see the waveform of the input signal

circuit = QuantumCircuit(n)
circuit.append(StatePreparation(x), range(n))
circuit.compose(make_qft(n), inplace=True)

# Exact QFT
p_exact = Statevector(x).evolve(make_qft(n)).probabilities()

# Noise model from IBM tutorial
noise_model = NoiseModel()
noise_model.add_all_qubit_quantum_error(depolarizing_error(0.02, 2), ["cx"])
# Sampling
measured = circuit.copy()
measured.measure_all()
isa_circuit = generate_preset_pass_manager(3, AerSimulator(noise_model=noise_model)).run(measured)

def sample(sampler, shots=10_000):
    counts = sampler.run([isa_circuit], shots=shots).result()[0].data.meas.get_counts()
    p = np.zeros(N)
    for bits, c in counts.items():
        p[int(bits, 2)] = c / shots
    return p

p_ideal = sample(Sampler())                                                     # shot noise
p_noisy = sample(Sampler(options=dict(backend_options=dict(noise_model=noise_model))))  # shot + gate noise

# Statistical error - total variation from exact
tvd = lambda p, q: 0.5 * np.abs(p - q).sum()
print(f"cx count: {isa_circuit.count_ops().get('cx', 0)}")
print(f"TVD, shot noise only: {tvd(p_ideal, p_exact):.4f}")
print(f"TVD, with cx noise  : {tvd(p_noisy, p_exact):.4f}")
print(f"Exact peak bin: {p_exact.argmax()}, noisy peak bin: {p_noisy.argmax()}")
