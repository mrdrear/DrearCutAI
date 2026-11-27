import sys; sys.path.insert(0,'.')
from drearcut.core.hardware import detect_hardware
h=detect_hardware()
print(h)
