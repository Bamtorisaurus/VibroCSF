from pathlib import Path
import sys,json,csv
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
out=Path.cwd()
root=out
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
idx,C,w=get()
H,V,D=score(C,w);d=D.sum(1);z=(w*a).sum(1)
big=abs(d)>10;bad=big&(d*z<0);ok=big&~bad
assert len(idx)==74 and bad.sum()==29 and abs(d.mean()-designs['C3']['direction']['mean'])<1e-6
def compare(b,q=d,sel=big):
 return [round(spearmanr(q,b).statistic,3),int((b*q>0).sum()),int(((b*q>0)&sel).sum())]


# Single constant contrast gate applied to existing temporal cutoff
errs=[]; data=[]
for k in designs:
 idx,C,w=get(k)
 K=score(C,w)[2].sum(1)
 f=(5*x<=23).astype(float)-(5*y<=23)
 A=100*w*f
 ts=np.r_[0,np.logspace(-4,-.3,50)]
 def pred(a):return (A*(C>=a)).sum(1)
 if k!='C3':errs.append([abs(pred(t)-K).mean() for t in ts])
 data.append((k,C,w,A))
t=ts[np.argmin(np.mean(errs,axis=0))]
print('threshold',t)
for a in [1,.5,.25,.1,.05]:
 ma=[]
 for k,C,w,A in data:
  d=score(C,w,5,a)[2].sum(1)
  b=A.sum(1);g=(A*(C*a>=t)).sum(1)
  ma.append([abs(d-b).mean(),abs(d-g).mean()])
 print(a,'other8',np.mean(ma[:8],0),'C3',ma[-1])

