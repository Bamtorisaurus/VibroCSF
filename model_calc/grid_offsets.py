# -*- coding: utf-8 -*-
"""Grid-offset sensitivity of the non-overlapping direction means (S6).

The confidence intervals quoted for the nine screens are computed on a grid that
starts at the top-left corner. This shifts that origin and recomputes each screen's
whole-screen direction mean and its 95 % interval, so that what survives the choice
of origin can be separated from what does not.

    python model_calc/grid_offsets.py        (run from the project root)
"""
import json, sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, 'experiment_program')
sys.path.insert(0, 'model_calc')
from core.vibrocsf import survival_map, window_px, luminance, RHO_CAP
from designs import DESIGNS as _D
PPD, V = 60.0, 5.0
DESIGNS = [(t, p) for t, _, _, p in _D]

N = window_px(2.0, PPD)
OFFSETS = [(0, 0), (0, N // 2), (N // 2, 0), (N // 2, N // 2),
           (N // 4, N // 4), (3 * N // 4, 3 * N // 4)]

def mean_ci(L, dy, dx):
    Lc = L[dy:, dx:]
    mv = survival_map(Lc, PPD, V, 'v', 2.0, 1.0, RHO_CAP, stride=N)['surv']
    mh = survival_map(Lc, PPD, V, 'h', 2.0, 1.0, RHO_CAP, stride=N)['surv']
    d = (np.asarray(mh, float) - np.asarray(mv, float)) * 100.0
    d = d[np.isfinite(d)]
    n = d.size
    se = d.std(ddof=1) / np.sqrt(n)
    return n, float(d.mean()), float(se)

out = {}
for tag, path in DESIGNS:
    L = luminance(np.asarray(Image.open(path).convert('RGB')))
    rows = []
    for dy, dx in OFFSETS:
        t0 = time.time()
        n, m, se = mean_ci(L, dy, dx)
        rows.append(dict(offset=[dy, dx], n=n, mean=m, se=se,
                         lo=m - 1.96 * se, hi=m + 1.96 * se))
        print('%-3s (%3d,%3d) n=%3d  mean %+6.2f  CI %+6.2f .. %+6.2f   [%.0fs]'
              % (tag, dy, dx, n, m, m - 1.96 * se, m + 1.96 * se, time.time() - t0),
              flush=True)
    mm = [r['mean'] for r in rows]
    signs = set(np.sign(np.round(mm, 6)))
    excl = sum(1 for r in rows if r['lo'] * r['hi'] > 0)
    out[tag] = dict(rows=rows, mean_min=min(mm), mean_max=max(mm),
                    spread=max(mm) - min(mm), same_sign=len(signs) == 1,
                    excludes_zero=excl, n_offsets=len(rows))
    print('   -> range %+.2f .. %+.2f (spread %.2f), same sign %s, excludes zero %d/%d'
          % (min(mm), max(mm), max(mm) - min(mm), len(signs) == 1, excl, len(rows)), flush=True)

json.dump(out, open('model_calc/grid_offsets.json', 'w'), indent=1)
print('\nwrote model_calc/grid_offsets.json')
