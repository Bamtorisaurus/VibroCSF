"""Recompute every image-dependent figure in sections 3.4 and 6 from the
designs of model_calc/designs.py, so the tables and Fig. 7 describe the same
material.

    python model_calc/recompute_sec6.py            # compute, print, cache to model_calc/sec6.json
    python model_calc/recompute_sec6.py --figure   # redraw Fig. 7 from the images
"""
import sys, os, json
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiment_program'))
sys.path.insert(0, os.path.join(ROOT, 'model_calc'))
os.chdir(ROOT)  # image and figure paths below are relative to the project root
from core.vibrocsf import (luminance, analyse_patch, survival_map, analysis_window,
                           window_px, RHO_CAP, BANDS)
from designs import DESIGNS, SYSTEMS, EXCLUDE, mask_grid

PPD, V = 60.0, 5.0
VELOCITIES = (1, 2, 5, 10, 20)

_lum = {}


def lum(path):
    if path not in _lum:
        _lum[path] = luminance(np.asarray(Image.open(path).convert('RGB')))
    return _lum[path]


def _hits(oy, ox, N, boxes):
    return any(not (ox + N <= x0 or ox >= x1 or oy + N <= y0 or oy >= y1)
               for x0, y0, x1, y1 in boxes)


def band_profile(L, ppd, v, axis='v', cap=RHO_CAP, bands=BANDS, boxes=()):
    H, W = L.shape
    out = []
    for lo, hi, wdeg, label in bands:
        N = window_px(wdeg, ppd)
        if N > H or N > W:
            out.append(None)
            continue
        st = max(1, N // 2)
        num = den = 0.0
        for oy in range(0, H - N + 1, st):
            for ox in range(0, W - N + 1, st):
                if boxes and _hits(oy, ox, N, boxes):
                    continue
                r = analyse_patch(L, oy, ox, N, ppd, v, axis, lo, hi, cap=cap)
                if r:
                    num += r['survival'] * r['energy']
                    den += r['energy']
        out.append((num / den) if den else None)
    return out


def energy_fractions(L, ppd, edges=(0.67, 1.33)):
    H, W = L.shape
    n = 1 << int(np.floor(np.log2(min(W, H))))
    oy, ox = (H - n) // 2, (W - n) // 2
    w, _ = analysis_window(n)
    patch = L[oy:oy + n, ox:ox + n]
    E = np.abs(np.fft.fft2((patch - patch.mean()) * w)) ** 2
    f = np.fft.fftfreq(n, 1.0) * ppd
    fy, fx = np.meshgrid(f, f, indexing='ij')
    rho = np.hypot(fx, fy)
    E[0, 0] = 0.0
    tot = E.sum()
    return [100.0 * E[rho < e].sum() / tot for e in edges]


def direction_maps(L, tag, ppd=PPD, v=V, stride=None):
    mv = survival_map(L, ppd, v, 'v', 2.0, 1.0, RHO_CAP, stride=stride)
    mh = survival_map(L, ppd, v, 'h', 2.0, 1.0, RHO_CAP, stride=stride)
    N, st = mv['N'], mv['stride']
    sv = mask_grid(mv['surv'], tag, N, st)
    sh = mask_grid(mh['surv'], tag, N, st)
    cells = sv.size - int(np.isnan(mask_grid(np.zeros_like(sv), tag, N, st)).sum())
    return (sh - sv) * 100.0, sv, cells


def dstats(fin):
    return dict(n=int(fin.size), mean=float(fin.mean()),
                median=float(np.median(fin)),
                lo=float(fin.min()), hi=float(fin.max()),
                p5=float(np.percentile(fin, 5)), p95=float(np.percentile(fin, 95)),
                gt10=float(100 * (np.abs(fin) > 10).mean()),
                gt20=float(100 * (np.abs(fin) > 20).mean()))


# --------------------------------------------------------------------------
def compute():
    out = {'ppd': PPD, 'v': V, 'designs': {}, 'systems': {}}
    pooled = {s: [] for s in SYSTEMS}
    for tag, sysname, screen, path in DESIGNS:
        L = lum(path)
        H, W = L.shape
        boxes = EXCLUDE.get(tag, [])
        print('\n=== %s — %s %s  (%s)' % (tag, sysname, screen, path), flush=True)
        print('    %d x %d px = %.1f x %.1f deg at PPD %g'
              % (W, H, W / PPD, H / PPD, PPD))
        ef = energy_fractions(L, PPD)
        print('    energy below 0.67 / 1.33 c/deg : %.1f %% / %.1f %%' % tuple(ef))
        prof = {}
        for v in VELOCITIES:
            prof[str(v)] = band_profile(L, PPD, float(v), boxes=boxes)
        d, _, cells = direction_maps(L, tag)
        fin = d[np.isfinite(d)]
        ds = dstats(fin)
        ds['cells'] = cells
        ds['empty'] = cells - ds['n']
        pooled[sysname].append(fin)
        print('    direction: n %d of %d cells  mean %+.1f  median %+.1f  '
              '>10pp %.1f %%  range %+.1f .. %+.1f'
              % (ds['n'], cells, ds['mean'], ds['median'], ds['gt10'],
                 ds['lo'], ds['hi']), flush=True)
        out['designs'][tag] = dict(system=sysname, screen=screen, path=path,
                                   w=int(W), h=int(H), deg_w=W / PPD, deg_h=H / PPD,
                                   excluded=boxes, energy=ef, profile=prof,
                                   direction=ds)
    for s, parts in pooled.items():
        out['systems'][s] = dstats(np.concatenate(parts))
    json.dump(out, open('model_calc/sec6.json', 'w'), indent=1)

    print('\n\n================ TABLE 3 — band profile, PPD 60, vertical ========')
    print('%-3s %-13s %s' % ('', 'band (c/deg)',
                             ''.join('%9s' % ('v=%g' % v) for v in VELOCITIES)))
    for tag, *_ in DESIGNS:
        d = out['designs'][tag]
        for i, (lo, hi, _, label) in enumerate(BANDS):
            cells = ''
            for v in VELOCITIES:
                s = d['profile'][str(v)][i]
                cells += '%8.1f ' % (100 * s) if s is not None else '%8s ' % 'n/a'
            print('%-3s %-13s %s' % (tag if i == 0 else '',
                                     '%.1f-%.1f' % (lo, hi), cells))
    print('\n================ TABLE 5 — direction sensitivity =================')
    print('%-4s %6s %6s %8s %8s %16s %18s %8s %8s'
          % ('', 'n', 'empty', 'mean', 'median', 'p5/p95', 'range', '>10pp', '>20pp'))
    rows = [(t, out['designs'][t]['direction']) for t, *_ in DESIGNS] + \
           [(s, out['systems'][s]) for s in SYSTEMS]
    for tag, s in rows:
        print('%-4s %6d %6s %+7.1f %+8.1f %7.1f/%+6.1f %+8.1f..%+6.1f %7.1f%% %7.1f%%'
              % (tag, s['n'], s.get('empty', ''), s['mean'], s['median'],
                 s['p5'], s['p95'], s['lo'], s['hi'], s['gt10'], s['gt20']))
    return out


def figure():
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['pdf.fonttype']=42
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.colors import Normalize
    fig=plt.figure(figsize=(6.3,7.75))
    maps=[direction_maps(lum(p),t) for t,_,_,p in DESIGNS]
    lim=max(float(np.nanpercentile(np.abs(item[0]),99)) for item in maps)
    for x,title in zip([.218,.509,.8],['(a) Interface','(b) Vertical survival','(c) Difference']):
        fig.text(x,.972,title,ha='center',fontsize=9)
    for k,((tag,_,_,path),(d,sv,_)) in enumerate(zip(DESIGNS,maps)):
        y=.864-.096*k
        fig.text(.015,y+.04,tag,va='center',fontsize=9)
        fig.text(.993,y+.04,'%+.1f'%np.nanmean(d),va='center',ha='right',fontsize=8.7)
        H,W=lum(path).shape
        N=window_px(2.0,PPD)
        ext=(0,(d.shape[1]-1)*(N//2)+N,(d.shape[0]-1)*(N//2)+N,0)
        for c in range(3):
            ax=fig.add_axes([.088+.291*c,y,.26,.09])
            if c==0:
                ax.imshow(Image.open(path).convert('RGB'))
            else:
                ax.imshow(np.asarray(Image.open(path).convert('L'))*.9+25.5,cmap='gray',vmin=0,vmax=255)
                vals,cmap,norm=(sv*100,'RdYlBu',Normalize(0,100)) if c==1 else (d,'RdBu_r',Normalize(-lim,lim))
                ax.imshow(vals,cmap=cmap,norm=norm,extent=ext,alpha=.75,interpolation='nearest')
                ax.set(xlim=(0,W),ylim=(H,0))
            ax.axis('off')
    for x,cm,lo,hi,title in [(.09,'RdYlBu',0,100,'Survival (%)'),(.56,'RdBu_r',-lim,lim,'Horizontal minus vertical (pp)')]:
        cb=fig.colorbar(plt.cm.ScalarMappable(Normalize(lo,hi),cm),cax=fig.add_axes([x,.064,.35,.012]),orientation='horizontal',ticks=[0,50,100] if lo==0 else [-50,0,50])
        cb.ax.tick_params(labelsize=8.5,length=2)
        cb.set_label(title,fontsize=8.5,labelpad=1)
    # Render to an opaque RGB canvas so the two overlaid map layers remain aligned in print.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig.set_dpi(380)
    canvas=FigureCanvasAgg(fig)
    canvas.draw()
    frame=np.asarray(canvas.buffer_rgba())[:,:,:3].copy()
    paper=plt.figure(figsize=(6.3,7.75))
    paper.figimage(frame)
    paper.savefig('figures/Figure_7.pdf',dpi=380,facecolor='white')
    print('wrote figures/Figure_7.pdf')


if __name__ == '__main__':
    if '--figure' in sys.argv:
        figure()
    else:
        compute()
        figure()
