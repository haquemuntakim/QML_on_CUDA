from qiskit_machine_learning.kernels import fidelity_statevector_kernel as fsv
print('module file:', fsv.__file__)
print([name for name in dir(fsv) if 'Fidelity' in name or 'fidelity' in name.lower()])
for name in dir(fsv):
    if 'fidelity' in name.lower() or 'Fidelity' in name:
        print(name, getattr(fsv, name))
