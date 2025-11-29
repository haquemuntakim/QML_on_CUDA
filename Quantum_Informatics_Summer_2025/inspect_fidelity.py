import inspect
from qiskit_machine_learning.kernels import fidelity_statevector_kernel as fsv
print('module file:', fsv.__file__)
print('attrs:', [a for a in dir(fsv) if not a.startswith('_')])
# try to show help for possible callable
for name in dir(fsv):
    if not name.startswith('_'):
        attr = getattr(fsv, name)
        if inspect.isfunction(attr) or inspect.isclass(attr):
            try:
                print('\nNAME:', name)
                print(inspect.getsource(attr))
            except Exception as e:
                print('could not show source for', name, e)
