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

f4=np.fft.fftfreq(480)*60;X,Y=np.meshgrid(f4,f4);r4=np.hypot(X,Y);m4=(r4>=1)&(r4<10)
th4=np.array([1/kelly_S(r4[m4],5*q[m4]/r4[m4]) for q in [abs(X),abs(Y)]])
allB=[];worst=100;dens=[];ctr=0;top=0
for k in designs:
 idx,C,w=get(k)
 H,V,D=score(C,w)
 h,v,d=[a.sum(1) for a in [H,V,D]]
 assert abs(d.mean()-designs[k]['direction']['mean'])<1e-7
 L=luminance(np.asarray(Image.open(root/designs[k]['path']).convert('RGB')))
 p4=[]
 for i,j in idx:
  p=L[i:i+120,j:j+120];u=max(p.mean(),1e-6)
  mag=abs(np.fft.fft2((p-u)*T,s=(480,480))[m4]);E=mag**2
  p4.append(100*((2*mag/(120**2*G*u)>=th4)*E).sum(1)/E.sum())
 h4,v4=np.array(p4).T;d4=h4-v4
 print(k,len(h),round(v.min(),2),round(d.mean(),3),round(d4.mean(),3))
 dens.extend(zip(d,d4,v,v4))
 ctr+=sum(v<46.55);top+=sum(v>94.934)
 allB.extend(zip(d,score(C,w,5,.1)[2].sum(1),(w*a*r).sum(1)))
d,d4,v,v4=np.array(dens).T
print('dense medians, strong, opposite',np.median(abs(d-d4)),np.median(abs(v-v4)),sum(abs(d4)>10),sum((abs(d4)>10)&(d*d4<=0)))
print('less survival than B',ctr,'above A',top)
d,b,z1=np.array(allB).T
print('strong, agrees, contrast',sum(abs(d)>10),sum((abs(d)>10)&(z1*d>0)),abs(d-b).mean())

