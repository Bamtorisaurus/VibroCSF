from pathlib import Path
import sys,json,csv
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
out=Path(__file__).resolve().parent
root=out.parent
sys.path.insert(0,str(root/'experiment_program'))
from core.vibrocsf import analysis_window,luminance,window_grid,kelly_S
designs=json.load(open(root/'model_calc/sec6.json'))['designs']
N=120
T,G=analysis_window(N)
x,y=np.meshgrid(*[np.fft.fftfreq(N)*60]*2)
R=np.hypot(x,y)
m=(R>=1)&(R<10)
r=R[m]; x=abs(x[m]);y=abs(y[m]);a=(y*y-x*x)/r**2
def get(k='C3',off=(0,0),step=60):
 L=luminance(np.asarray(Image.open(root/designs[k]['path']).convert('RGB')))
 indices=[]; cs=[]
 for i in range(off[0],L.shape[0]-N+1,step):
  for j in range(off[1],L.shape[1]-N+1,step):
   p=L[i:i+N,j:j+N]; u=max(p.mean(),1e-6)
   F=abs(np.fft.fft2((p-u)*T))[m]
   if (F**2).sum()<=1e-20*(N*N*u)**2:continue
   indices.append((i,j));cs.append(2*F/(N*N*u*G))
 C=np.array(cs);E=C*C;w=E/E.sum(1,keepdims=True)
 return indices,C,w
def score(C,w,v=5,scale=1):
 t=[window_grid(N,60,v,ax)[1][m] for ax in 'hv']
 H,V=[(scale*C>=q)*w*100 for q in t]
 return H,V,H-V

# D is horizontal minus vertical survival in percentage points.
frequencies = np.arange(5,46)
def fit_inputs(key):
    _,c,w=get(key)
    d=score(c,w)[2].sum(1)
    mask=abs(d)>10
    estimates=np.array([100*(w*((5*x<=f).astype(float)-(5*y<=f))).sum(1) for f in frequencies])
    mae=abs(estimates-d).mean(1)
    signs=((estimates*d>0)&mask).sum(1)
    weighted=((d*(w*a*r).sum(1)>0)&mask).sum()
    return len(d),int(mask.sum()),weighted,mae,signs
stats={k:fit_inputs(k) for k in designs}
rows=[]
for k,(n,strong,weighted,mae,signs) in stats.items():
    train=np.mean([s[3] for key,s in stats.items() if key!=k],axis=0)
    i=train.argmin()
    rows.append([k,n,strong,weighted,signs[18],signs[i],frequencies[i],mae[i]])
    print(k,*rows[-1][1:])
assert np.array_equal(np.sum([row[1:6] for row in rows],axis=0),[1952,991,938,828,847])
print('Screen-balanced held-out MAE (pp)',np.mean([row[-1] for row in rows]))
with (out/'leave_one_screen_out.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('screen eligible strong weighted fixed23 cv fit_Hz heldout_MAE_pp'.split())
    writer.writerows(rows)
