import qiskit_machine_learning.kernels as km
print('module:', km)
print('attrs:', [a for a in dir(km) if not a.startswith('_')])
