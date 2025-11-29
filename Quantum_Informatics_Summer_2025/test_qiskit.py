import sys
try:
    import qiskit
    print('QISKIT_OK', qiskit.__version__)
except Exception as e:
    print('QISKIT_FAIL', type(e).__name__, str(e))
print('python_executable:', sys.executable)
