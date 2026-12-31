"""Build only the local arithmetic helper, never the old native accelerator."""
import hashlib,platform,subprocess
from pathlib import Path
d=Path(__file__).resolve().parent
lib=d.parent/'.work'/'planes.so'
lib.parent.mkdir(exist_ok=True)
src=d/'planes.cpp'
flags=['-std=c++17','-O3','-fPIC','-fsanitize=signed-integer-overflow','-fsanitize-trap=signed-integer-overflow']
flags+=['-dynamiclib' if platform.system()=='Darwin' else '-shared']
print(subprocess.check_output(['clang++','--version'],text=True).splitlines()[0])
print('flags',flags,'source sha256',hashlib.sha256(src.read_bytes()).hexdigest())
subprocess.run(['clang++',*flags,str(src),'-o',str(lib)],check=True)
print('binary sha256',hashlib.sha256(lib.read_bytes()).hexdigest())
