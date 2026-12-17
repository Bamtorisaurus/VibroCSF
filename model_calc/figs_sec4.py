"""Figures 7 and 8 for section 4: the band profile and the direction distributions.

Both are built from sec6.json (written by recompute_sec6.py), so they carry exactly
the numbers the text quotes.

    python model_calc/figs_sec4.py        (run from the project root)
"""
import json
import os
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype']=42
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(os.path.join(ROOT, 'model_calc', 'sec6.json'), encoding='utf-8'))['designs']
OUT = os.path.join(ROOT, 'figures')
# non-overlapping-grid means and 95 % intervals, written by sens_analysis.py
U = json.load(open(os.path.join(ROOT, 'model_calc', 'sens.json'),
                   encoding='utf-8'))['uncertainty']
TAGS = ['S1', 'S2', 'S3', 'M1', 'M2', 'M3', 'C1', 'C2', 'C3']
SYS = {'S': ('SDS', '#4878CF'), 'M': ('M3', '#6ACC65'), 'C': ('Car', '#D65F5F')}
BANDS = ['2.7 – 10 c/deg\nbody text, line icons', '1.3 – 2.7\ninterface labels',
         '0.7 – 1.3\nheadings', '0.3 – 0.7\ncolour fields']
VS = [1, 2, 5, 10, 20]

# ---------------------------------------------------------------- Fig. 7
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

fig, ax = plt.subplots(2,2,figsize=(6.35,5.55),sharey=True)
ax=ax.ravel()
for b in range(4):
    for t in TAGS:
        c = SYS[t[0]][1]
        y = [100 * D[t]['profile'][str(v)][b] for v in VS]
        ax[b].plot(VS, y, {'S':'-o','M':'--s','C':':^'}[t[0]], color=c, ms=3.4, lw=1.4, alpha=.85)
    ax[b].set_xscale('log')
    ax[b].set_xticks(VS)
    ax[b].set_xticklabels([str(v) for v in VS])
    ax[b].set_ylim(0, 103)
    ax[b].axhline(78, ls=':', lw=1, color='.45')   # floor the three coarser bands hold at v = 5
    ax[b].set_title('('+chr(97+b)+') '+BANDS[b].replace('colour','color'), fontsize=9)
    
    ax[b].set_xlabel('Image velocity (deg/s)', fontsize=9)
ax[0].set_ylabel('in-band energy above\nthreshold  (%)', fontsize=9)
ax[2].set_ylabel('Survival (%)', fontsize=9)
fig.legend(handles=[plt.Line2D([],[],color=c,marker=mk,ls=ls,label=n) for (n,c),mk,ls in zip(SYS.values(),'os^',['-','--',':'])],loc='lower center',fontsize=9,ncol=3,frameon=False)
fig.tight_layout(rect=(0,.055,1,1))

save_print_figure(fig,'figures/Figure_5.pdf')
print('wrote fig5_band_profile.png')

# ---------------------------------------------------------------- Fig. 8
fig, ax = plt.subplots(figsize=(6.35, 5.1))
for i, t in enumerate(TAGS):
    d = D[t]['direction']
    y = len(TAGS) - 1 - i
    c = SYS[t[0]][1]
    ya, yb = y + .17, y - .23
    ax.plot([d['lo'], d['hi']], [ya, ya], color=c, lw=1.1, alpha=.55, zorder=1)
    ax.plot([d['lo'], d['hi']], [ya, ya], '|', color=c, ms=7, alpha=.8, zorder=1)
    ax.plot([d['p5'], d['p95']], [ya, ya], color=c, lw=7, alpha=.35,
            solid_capstyle='butt', zorder=2)
    ax.plot(d['mean'], ya, 'o', color=c, ms=7, mec='w', mew=1.2, zorder=4)
    u = U[t]
    ax.plot([u['lo'], u['hi']], [yb, yb], color='.15', lw=2.6,
            solid_capstyle='butt', zorder=5)
    ax.plot(u['mean'], yb, 's', color='.15', ms=4.2, mec='w', mew=.9, zorder=6)
    ax.text(92, y, f"{d['gt10']:.0f} %", va='center', ha='right', fontsize=9, color='.25')
ax.axvline(0, color='.2', lw=1)
_mu = [D[t]['direction']['mean'] for t in TAGS]
ax.axvspan(min(_mu), max(_mu), color='.85', alpha=.45, zorder=0)
ax.set_yticks(range(len(TAGS)))
ax.set_yticklabels(TAGS[::-1], fontsize=9)
ax.set_xlim(-60, 94)
ax.set_ylim(-1.85, len(TAGS) - .3)
ax.set_xlabel('direction sensitivity   (surviving under horizontal − under vertical motion, pp)', fontsize=9)
ax.text(92, len(TAGS) - .3, 'patches\n> 10 pp', ha='right', va='bottom', fontsize=9, color='.25')
ax.plot([], [], 'o', color='.55', ms=7, mec='w', mew=1.2,
        label='All windows')
ax.plot([], [], 's-', color='.15', ms=4.2, lw=2.6, mec='w', mew=.9,
        label='Nonoverlapping grid')
ax.legend(fontsize=9, ncol=2, loc='lower left', frameon=False, handlelength=1.8,
          numpoints=1, borderpad=0, labelspacing=.35)
ax.set_title('',
             fontsize=10.5)
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)

fig.tight_layout()
save_print_figure(fig,'figures/Figure_6.pdf')
print('wrote fig6_direction_spread.png')

m = [D[t]['direction']['mean'] for t in TAGS]
print(f'  means {min(m):+.1f} .. {max(m):+.1f} pp')
print(f"  extremes {min(D[t]['direction']['lo'] for t in TAGS):+.1f} .. "
      f"{max(D[t]['direction']['hi'] for t in TAGS):+.1f} pp")
print(f"  >10 pp  {min(D[t]['direction']['gt10'] for t in TAGS):.1f} .. "
      f"{max(D[t]['direction']['gt10'] for t in TAGS):.1f} %")
