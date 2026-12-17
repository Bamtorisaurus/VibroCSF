"""Single-design figures of sections 3.4 and 6, computed on the reference
design of model_calc/designs.py:

  Table 2   window size vs band floor (mean surviving energy, patches < 50 %)
  Table 4   illustrative patches (mean rho, surviving energy, representative V)
  6.2       the matched pair: equal surviving fraction, V on opposite sides of 1
  6.3       fine-band direction residue at PPD 45 / 60 / 82
  6.4 / S2  fine-band figure capped vs uncapped, and at PPD 45 / 82

    python model_calc/sec6_extras.py      -> model_calc/sec6_extras.json
"""
import sys, os, json
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiment_program'))
sys.path.insert(0, os.path.join(ROOT, 'model_calc'))
os.chdir(ROOT)
from core.vibrocsf import luminance, analyse_patch, survival_map, window_px, RHO_CAP, BANDS
from designs import REFERENCE, path_of, mask_grid, EXCLUDE
from recompute_sec6 import band_profile

PPD, V = 60.0, 5.0
IMG = Image.open(path_of(REFERENCE)).convert('RGB')
L = luminance(np.asarray(IMG))
BOX = EXCLUDE.get(REFERENCE, [])
out = {'reference': REFERENCE}

# ---- Table 2 ----
t2 = []
for w in (1.0, 1.5, 2.0, 3.0):
    lo = 2.0 / w
    m = survival_map(L, PPD, V, 'v', w, lo, RHO_CAP)
    s = mask_grid(m['surv'], REFERENCE, m['N'], m['stride'])
    s = s[np.isfinite(s)]
    t2.append(dict(win=w, N=m['N'], floor=lo, mean=float(100 * s.mean()),
                   lt50=float(100 * (s < 0.5).mean())))
    print('Table 2  %.1f deg  N %3d  floor %.2f  mean surviving %.1f %%  <50%% %.1f %%'
          % (w, m['N'], lo, 100 * s.mean(), 100 * (s < 0.5).mean()), flush=True)
out['table2'] = t2

# ---- patch-level quantities at the reference condition ----
N = window_px(2.0, PPD)
st = N // 2
H, W = L.shape
patches = []
for j in range((H - N) // st + 1):
    for i in range((W - N) // st + 1):
        oy, ox = j * st, i * st
        if any(not (ox + N <= x0 or ox >= x1 or oy + N <= y0 or oy >= y1)
               for x0, y0, x1, y1 in BOX):
            continue
        r = analyse_patch(L, oy, ox, N, PPD, V, 'v', 1.0, RHO_CAP)
        if r:
            patches.append(dict(oy=oy, ox=ox, rho=r['mean_rho'],
                                surv=100 * r['survival'], V=r['V_rep'],
                                energy=r['energy']))
out['patches'] = patches
E = np.array([p['energy'] for p in patches])
content = [p for p in patches if p['energy'] > np.percentile(E, 25)]

# Table 4 candidates: content patches at the 5th/35th/65th/95th percentile of rho
rhos = np.array([p['rho'] for p in content])
t4 = []
for q in (5, 35, 65, 95):
    k = int(np.argmin(np.abs(rhos - np.percentile(rhos, q))))
    t4.append(content[k])
    p = content[k]
    print('Table 4  q%2d  at (%d,%d)  rho %.2f  surviving %.1f %%  V %.2f'
          % (q, p['ox'], p['oy'], p['rho'], p['surv'], p['V']))
out['table4'] = t4

# 6.2 matched pair: |surviving diff| < 0.3 pp, V on opposite sides of 1, max V ratio
best = None
for a in content:
    for b in content:
        if a is b or abs(a['surv'] - b['surv']) >= 0.3:
            continue
        if a['V'] < 1 <= b['V']:
            ratio = b['V'] / a['V']
            if best is None or ratio > best[2]:
                best = (a, b, ratio)
if best:
    a, b, ratio = best
    print('6.2 pair  fail (%d,%d) surv %.1f V %.2f  |  pass (%d,%d) surv %.1f V %.2f'
          % (a['ox'], a['oy'], a['surv'], a['V'], b['ox'], b['oy'], b['surv'], b['V']))
    out['pair'] = dict(fail=a, pass_=b)

# crops for naming the Table 4 and pair patches
os.makedirs('model_calc/_extras', exist_ok=True)
for k, p in enumerate(t4):
    IMG.crop((p['ox'], p['oy'], p['ox'] + N, p['oy'] + N)).save(f'model_calc/_extras/t4_{k}.png')
if best:
    for nm, p in (('fail', best[0]), ('pass', best[1])):
        IMG.crop((p['ox'], p['oy'], p['ox'] + N, p['oy'] + N)).save(f'model_calc/_extras/pair_{nm}.png')

# ---- 6.3 fine-band residue, 6.4 cap and viewing condition ----
fine = [b for b in BANDS if b[0] == 2.67]
res = {}
for ppd in (45.0, 60.0, 82.0):
    h = band_profile(L, ppd, V, 'h', bands=fine, boxes=BOX)[0]
    v = band_profile(L, ppd, V, 'v', bands=fine, boxes=BOX)[0]
    res[str(ppd)] = dict(fine_v=100 * v, residue=100 * (h - v))
    print('fine band  PPD %g  surviving (vertical) %.1f %%  residue h-v %+.1f pp'
          % (ppd, 100 * v, 100 * (h - v)), flush=True)
unc = band_profile(L, PPD, V, 'v', cap=PPD / 2, bands=[(2.67, PPD / 2, 0.75, 'fine')],
                   boxes=BOX)[0]
print('fine band  PPD 60  uncapped (to Nyquist) %.1f %%  vs capped %.1f %%'
      % (100 * unc, res['60.0']['fine_v']))
out['fine'] = res
out['fine_uncapped'] = 100 * unc
json.dump(out, open('model_calc/sec6_extras.json', 'w'), indent=1)
print('wrote model_calc/sec6_extras.json')
