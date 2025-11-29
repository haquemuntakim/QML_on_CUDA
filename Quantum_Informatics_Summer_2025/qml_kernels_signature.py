import inspect
from qiskit_machine_learning.kernels import FidelityQuantumKernel, fidelity_statevector_kernel
print('FidelityQuantumKernel:', FidelityQuantumKernel)
print('signature:', inspect.signature(FidelityQuantumKernel))
print('\nFidelity function:', fidelity_statevector_kernel)
print('fidelity_statevector_kernel signature:', inspect.signature(fidelity_statevector_kernel))
