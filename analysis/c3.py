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
idx,C,w=get()
H,V,D=score(C,w);d=D.sum(1);z=(w*a).sum(1)
big=abs(d)>10;bad=big&(d*z<0);ok=big&~bad
assert len(idx)==74 and bad.sum()==29 and abs(d.mean()-designs['C3']['direction']['mean'])<1e-6
def compare(b,q=d,sel=big):
 return [round(spearmanr(q,b).statistic,3),int((b*q>0).sum()),int(((b*q>0)&sel).sum())]
def ft(w,v,f):
 return 100*(w*((x*v<=f).astype(float)-(y*v<=f))).sum(1)
def write(name,header,rows):
 with open(out/(name+'.csv'),'w',newline='',encoding='utf-8-sig') as file:
  writer=csv.writer(file);writer.writerow(header.split());writer.writerows(rows)
speeds=[1,2,3,4,5,6,8,10,15,20]
others=[]
for k in designs:
 if k=='C3':continue
 _,cc,ww=get(k)
 dd=score(cc,ww)[2].sum(1)
 others.append([np.mean(abs(dd-ft(ww,5,f))) for f in range(5,46)])
cut=int(np.argmin(np.mean(others,0)))+5
print('exploratory cutoff, trained on other eight at 5 only, screen-balanced MAE',cut)
bands=[(1,3),(3,6),(6,10)]
def band(arr,lo,hi):
 return arr[:,(r>=lo)&(r<hi)].sum(1)
def avg(arr):return round(float(np.mean(arr[bad])),4)
table=[]
for l,h in bands:
 table.append([l,h,*[avg(band(t,l,h)) for t in [100*w,100*w*a,H,V,D]]])
print(table)
write('bands','lo hi_exclusive E_pct Z_times100 H_pp V_pp D_pp',table)
P0=score(C,w,0)[0].sum(1)
print('rest H V',avg(P0),avg(H.sum(1)),avg(V.sum(1)))
sweep=[];lines=[];ds=[]
for v in speeds:
 B=score(C,w,v)[2];u=B.sum(1);ds.append(u)
 q=ft(w,v,cut);sel=abs(u)>10
 parts=[avg(band(B,l,h)) for l,h in bands];lines.append(parts)
 sweep.append([v,avg(u),*parts,sum(u[bad]>0),sum(u[bad]>10),sum(u[bad]<-10),avg(q),round(float(np.mean(abs(q-u))),3),sum(sel),sum(sel&(q*u>0))])
print(*sweep,sep='\n')
write('speed','v D29 low29 mid29 high29 pos29 gt10_29 ltMinus10_29 ft29 ft_MAE74 strong74 ft_agreeStrong',sweep)
Z1=(w*a*r).sum(1);Z2=(w*a*r*r).sum(1)/(w*r*r).sum(1)
print('Z Z1 Z2 fine ft',*[compare(t) for t in (z,Z1,Z2,(w*a*(r>=6)).sum(1),ft(w,5,cut))])
print('bad high negative',sum((w*a*(r>=6)).sum(1)[bad]<0))
print('contrast>1',sum(C[bad].max(1)>1),'flag-only clip max pp',abs(((np.minimum(C,1)>=window_grid(N,60,5,'h')[1][m])*w*100-H)).sum(1).max())
write('windows','x y reversal strong Z Z1 Z2 rest H5 V5 ft5 '+' '.join('D'+str(v) for v in speeds),
 [[j,i,int(bad[n]),int(big[n]),z[n],Z1[n],Z2[n],P0[n],H[n].sum(),V[n].sum(),ft(w,5,cut)[n],*[v[n] for v in ds]] for n,(i,j) in enumerate(idx)])
counts=[]
for off in [(0,0),(0,60),(60,0),(60,60),(30,30),(90,90)]:
 _,c,u=get(off=off,step=120);p=score(c,u)[2].sum(1);q=abs(p)>10
 counts.append([*off,len(p),q.sum(),sum(q&(p*(u*a).sum(1)<0)),sum(q&(p*(u*a*r).sum(1)<0))])
write('offsets','y x n strong Z_opposite Z1_opposite',counts)
scales=[.05,.1,.25,.5,.75,1]
ct=[]
for t in scales:
 u=score(C,w,5,t)[2].sum(1)
 ct.append([t,avg(u),sum(u[bad]>0),sum(abs(u)>10),np.mean(abs(d-u))])
write('contrast','factor D29 pos29 strong74 delta_abs74',ct)
print(ct)
sys.path.insert(0,str(root/'model_calc'))
import stela_robustness as st
L=luminance(np.asarray(Image.open(root/designs['C3']['path']).convert('RGB')))
strows=[]
for model,lp,area in [('kelly',200,1)]+list(st.CONDS):
 P=np.array([st.patch_surv(L[i:i+N,j:j+N],60,model,lp,area) for i,j in idx])
 u=P[:,2]-P[:,1]
 if model=='kelly':assert np.allclose(d,u)
 strows.append([model,avg(u),int(sum(u[bad]<0)),int(sum(u[bad]<-10)),int(sum(big&(d*u>0))),round(float(np.mean(abs(u-d))),2)])
print(strows)
write('stela','model D29 neg29 ltMinus10_29 agreeStrong49 MAE74',strows)
rows=[]
for k in designs:
 _,cc,ww=get(k)
 dd=score(cc,ww)[2].sum(1);q=abs(dd)>10
 rows.append([k,len(dd),sum(q),*[sum(q&(dd*t>0)) for t in [(ww*a).sum(1),(ww*r*a).sum(1),ft(ww,5,cut)]]])
print(np.sum(np.array(rows)[:8,1:].astype(int),0))
write('screens','screen n strong agree_Z agree_Z1 agree_ft',rows)
fh=100*(w*(x*5<=cut)).sum(1);fv=100*(w*(y*5<=cut)).sum(1)
print('ft H V on 29',avg(fh),avg(fv),'MAE H V all',np.mean(abs(fh-H.sum(1))),np.mean(abs(fv-V.sum(1))))
print('ft threshold TP FP FN',sum(big&(abs(fh-fv)>10)),sum(~big&(abs(fh-fv)>10)),sum(big&(abs(fh-fv)<=10)))
print('clip V',abs(((np.minimum(C,1)>=window_grid(N,60,5,'v')[1][m])*w*100-V)).sum(1).max())
