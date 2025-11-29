import importlib, sys
print('python:', sys.executable)

def try_import(name):
    try:
        m = importlib.import_module(name)
        print(f'OK: {name} ->', getattr(m, '__version__', str(type(m))))
        return True
    except Exception as e:
        print(f'FAIL: {name} ->', type(e).__name__, e)
        return False

# core qiskit
try_import('qiskit')
# Aer via top-level
try:
    from qiskit import Aer
    print('Aer from qiskit OK:', Aer)
except Exception as e:
    print('Aer from qiskit FAIL:', type(e).__name__, e)
# Aer via providers
try:
    from qiskit.providers.aer import Aer
    print('Aer from qiskit.providers.aer OK:', Aer)
except Exception as e:
    print('Aer from qiskit.providers.aer FAIL:', type(e).__name__, e)
# BasicAer fallback
try:
    from qiskit import BasicAer
    print('BasicAer OK:', BasicAer)
except Exception as e:
    print('BasicAer FAIL:', type(e).__name__, e)

# qiskit_machine_learning
try_import('qiskit_machine_learning.kernels')
try_import('qiskit_machine_learning')

# check qiskit-aer version
try:
    import pkgutil
    if pkgutil.find_loader('qiskit_aer'):
        import qiskit_aer
        print('qiskit_aer import OK')
    else:
        print('qiskit_aer not found')
except Exception as e:
    print('qiskit_aer check error:', e)
