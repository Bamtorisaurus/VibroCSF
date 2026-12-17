def save_print_figure(fig,path):
    # Render chart and background on a single opaque canvas at publication size.
    import io
    from PIL import Image
    import numpy as np
    import matplotlib.pyplot as plt
    with io.BytesIO() as buf:
        fig.savefig(buf,format='png',facecolor='white',transparent=False,dpi=410,bbox_inches='tight')
        frame=np.array(Image.open(buf).convert('RGB'))
    h,w=frame.shape[:2]
    paper=plt.figure(figsize=(w/410,h/410))
    paper.figimage(frame)
    paper.savefig(path,dpi=410)
    plt.close(paper)

"""Regenerate the English C3 figure and check the published values. Run from project root."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import csv
from scipy.stats import spearmanr
here=Path(__file__).resolve().parent
# Use the same window and threshold calculations as the exploratory analysis.
exec(compile((here/'c3.py').read_text(encoding='utf-8-sig').split('def compare(')[0], 'c3.py','exec'))
def read(name):
 return np.genfromtxt(here/(name+'.csv'),delimiter=',',names=True,encoding='utf-8-sig')
windows=read('windows')
assert np.allclose(d,windows['D5']) and np.allclose(z,windows['Z'])
sp=read('speed'); ct=read('contrast')
assert np.allclose([score(C,w,5,t)[2].sum(1)[bad].mean() for t in ct['factor']],ct['D29'],atol=.00006)
assert np.allclose([score(C,w,v)[2].sum(1)[bad].mean() for v in sp['v']],sp['D29'],atol=.00006)
print('alpha, overall |change|, mean PH PV D in 29, H/V mean all 74')
for t in ct['factor']:
 h,v,b=score(C,w,5,t)
 print(t, np.round([abs(b.sum(1)-d).mean(),*[s.sum(1)[bad].mean() for s in (h,v,b)],h.sum(1).mean(),v.sum(1).mean()],3))
# Descriptive comparison for all nine screens, without selecting on direction
with open(here/'all_contrast.csv','w',newline='') as file:
 wr=csv.writer(file);wr.writerow(['screen','alpha','n','mean_abs_change_D','mean_H','mean_V'])
 totals=[]
 for k in designs:
  _,cc,ww=get(k)
  b=score(cc,ww)[2].sum(1)
  for t in ct['factor']:
   h,v,dd=score(cc,ww,5,t)
   delta=abs(dd.sum(1)-b)
   wr.writerow([k,t,len(b),delta.mean(),h.sum(1).mean(),v.sum(1).mean()])
   if t==.1:totals.extend(delta)
 print('mean absolute D change at 10% contrast',len(totals),np.mean(totals))
navy='#123a58';orange='#bc4a19';green='#007e76';grey='#788494'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.7,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b3c1cb','text.color':'#172e40','axes.labelcolor':'#172e40','xtick.color':'#405564','ytick.color':'#405564','axes.titleweight':'bold','axes.titlesize':9,'legend.fontsize':8.6})
fig,aa=plt.subplots(2,2,figsize=(6.35,5.95))
fig.subplots_adjust(left=.11,right=.975,top=.94,bottom=.158,wspace=.42,hspace=.65)
for ax,lab in zip(aa.flat,['(a) C3 settings screen','(b) Energy by spatial frequency','(c) Speed at original contrast','(d) Contrast at 5 deg/s']):
 ax.set_title(lab,loc='left',pad=9)
 if ax!=aa[0,0]:
  ax.set_axisbelow(True);ax.tick_params(length=0,pad=4)
ax=aa[0,0]
ax.imshow(Image.open(root/designs['C3']['path']))
for n,(i,j) in enumerate(idx):
 if big[n]:ax.scatter(j+60,i+60,s=32 if bad[n] else 19,marker='o' if bad[n] else 's',facecolors='#fb5b27' if bad[n] else '#183448',edgecolors='white',linewidths=.9)
ax.axis('off')
ax=aa[0,1];b=read('bands')
for j,col,lab,key in [(-.24,grey,'Input','E_pct'),(0,orange,'Horizontal','H_pp'),(.24,navy,'Vertical','V_pp')]:
 ax.bar(np.arange(3)+j,b[key],.22,color=col,label=lab,hatch='//' if j==0 else None,edgecolor='white',lw=.65)
ax.set_xticks(range(3),['1–3','3–6','6–10']);ax.set_xlabel('Spatial frequency (c/deg)');ax.set_ylabel('Input energy (%)');ax.set_ylim(0,68);ax.legend(frameon=False,ncol=3,loc='upper center',columnspacing=.55,handlelength=.7)
for ax,xx,yy,cutoff,xt,xlab in [(aa[1,0],sp['v'],sp['D29'],sp['ft29'],[1,3,5,8,10,15,20],'Speed (deg/s)'),(aa[1,1],ct['factor']*100,ct['D29'],np.full(len(ct),sp['ft29'][sp['v']==5][0]),[10,25,50,75,100],'Retained contrast (%)')]:
 ax.axhline(0,lw=.85,c=grey)
 ax.plot(xx,yy,'o-',color=navy,label='Kelly',lw=1.9,ms=4.8)
 ax.plot(xx,cutoff,'s--',color=green,label='23 Hz cutoff',lw=1.6,ms=4,mfc='white')
 ax.set_xticks(xt);ax.set_xlabel(xlab);ax.set_ylabel('Mean $D$ (pp)');ax.set_ylim(-23,11);ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.27),ncol=2)
matplotlib.rcParams['pdf.fonttype']=42
save_print_figure(fig,root/'figures/Figure_8.pdf')
