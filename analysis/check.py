"""Run from the repository root. Positive D means better survival under horizontal motion.
Baseline Z is the energy-weighted difference between squared direction cosines.
All counts are descriptive. Loss and difference units are percentage points.
"""
import sys,json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from PIL import Image
sys.path.insert(0,'experiment_program')
from core.vibrocsf import analysis_window,luminance,window_grid
N=120
T,G=analysis_window(N)
f=np.fft.fftfreq(N)*60
x,y=np.meshgrid(f,f)
r=np.hypot(x,y)
m=(r>=1)&(r<10)
a=((y*y-x*x)[m]/r[m]**2)
thr=np.stack([window_grid(N,60,v,ax)[1][m] for v,ax in [(0,'h'),(5,'h'),(5,'v')]])
pool=[]
print("screen n mean_D spearman_D_Z absD_gt10 same_sign_within_gt10 gain_H gain_V neither_loses_within_gt10")
def stats(k,b):
 d,z,h,v=b.T
 big=abs(d)>10
 print(k,len(d),round(d.mean(),2),round(spearmanr(d,z).statistic,3),big.sum(),(d[big]*z[big]>0).sum(),(h<0).sum(),(v<0).sum(),(np.maximum(h,v)[big]<=0).sum())
for k,o in json.load(open('model_calc/sec6.json'))['designs'].items():
 L=luminance(np.asarray(Image.open(o['path']).convert('RGB')))
 rows=[]
 for i in range(0,L.shape[0]-N+1,60):
  for j in range(0,L.shape[1]-N+1,60):
   p=L[i:i+N,j:j+N]; u=max(p.mean(),1e-6)
   F=abs(np.fft.fft2((p-u)*T))[m];E=F**2
   if E.sum()<=1e-20*(N*N*u)**2:continue
   b,h,v=100*((2*F/(N*N*u*G)>=thr)*E).sum(axis=1)/E.sum()
   rows.append([h-v,(E*a).sum()/E.sum(),b-h,b-v])
 rows=np.array(rows)
 assert abs(rows[:,0].mean()-o['direction']['mean'])<1e-6 and len(rows)==o['direction']['n']
 stats(k,rows);pool.extend(rows)
stats('all',np.array(pool))
d,z,h,v=np.array(pool).T
print("Both gain within gt10:", ((abs(d)>10)&(np.maximum(h,v)<-1e-7)).sum())
print("Same sign all:",(d*z>0).sum())
