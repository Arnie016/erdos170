"""Run both truncated-power input checks and the stricter candidate enclosures."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import triangle as a
T=a.F(a.read('profile')['T'])
for tag,x in [('v2-profile',None),('profile',None),('profile',T-a.F(12,10**38))]:
 d=a.evaluate(tag,override=x)
 b=a.F(d['certified_floor']);m=a.F(d['mass']);floor=a.F(d['floor'])
 print(tag,'goal',a.dec(floor),d['lag_cells'],d['subdivisions'],d['depth'],'cost using goal',a.dec(m*m/floor))
 if x:
  key=a.digest(str(b).encode())
  print('lower coefficient sha256',key,'T-safe',a.dec(T-b))
  assert key=='0dd201f5dc451c3c01b4a2125fa1e404b7696545f8014fef18044815e27bce3b'
  assert m*m/floor<a.F('2.436776637802091835934739846898604421')
try:
 a.evaluate('profile',override=T-a.F(11,10**38))
except ValueError as e:
 assert e.args[0]=='failed endpoint or depth limit' and e.args[1]<60
 print('expected negative control',e)
else:raise AssertionError('unexpected pass')
