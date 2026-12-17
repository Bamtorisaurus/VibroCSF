"""C3: how much of section 6 survives if the cosine projection of 3.1 is wrong.

The substitution v_eff = v|cos t| is measured by Kelly (1982) at one point in
(rho, v, t) and applied over a surface. No ground truth exists off that point,
so this does not compute an error. It computes what the output would be under
alternative projection laws that bracket the plausible departures, including
the partial-protection law that Moseley and Griffin's data imply (5.3).

    python model_calc/projection_robustness.py
"""
import sys, os, json
import numpy as np
from PIL import Image
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiment_program'))
os.chdir(ROOT)  # image paths below are relative to the project root
from core.vibrocsf import (luminance, kelly_S, analysis_window, window_px,
                           RHO_CAP, EMPTY)

PPD, V, WIN, LO = 60.0, 5.0, 2.0, 1.0
sys.path.insert(0, os.path.join(ROOT, 'model_calc'))
from designs import DESIGNS as _D, mask_grid
DESIGNS = [(t, p) for t, _, _, p in _D]

LAWS = [
    ('cosine (baseline)',      lambda c: c),
    ('|cos t|^0.5',            lambda c: c ** 0.5),
    ('|cos t|^2',              lambda c: c ** 2),
    ('pedestal 0.1',           lambda c: np.maximum(c, 0.1)),
    ('pedestal 0.2',           lambda c: np.maximum(c, 0.2)),
    ('pedestal 0.3',           lambda c: np.maximum(c, 0.3)),
]


def grids(N, ppd, v, axis, law):
    f = np.fft.fftfreq(N, d=1.0) * ppd
    fy, fx = np.meshgrid(f, f, indexing='ij')
    rho = np.hypot(fx, fy)
    rho[0, 0] = 1e-9
    cos_t = (np.abs(fx) if axis == 'h' else np.abs(fy)) / rho
    return rho, 1.0 / kelly_S(rho, v * law(cos_t))


def dir_map(L, law, tag):
    N = window_px(WIN, PPD)
    st = max(1, N // 2)
    H, W = L.shape
    w, wbar = analysis_window(N)
    out = {}
    for axis in ('h', 'v'):
        rho, thr = grids(N, PPD, V, axis, law)
        sel = (rho >= LO) & (rho < RHO_CAP)   # same band edges as core.analyse_patch
        sel[0, 0] = False
        g = np.full(((H - N) // st + 1, (W - N) // st + 1), np.nan)
        for j in range(g.shape[0]):
            for i in range(g.shape[1]):
                pch = L[j * st:j * st + N, i * st:i * st + N]
                m = max(float(pch.mean()), 1e-6)
                F = np.fft.fft2((pch - m) * w)
                mag = np.abs(F)
                Vv = (2.0 * mag / (N * N * m * wbar) / thr)[sel]
                E = (mag * mag)[sel]
                if E.sum() > EMPTY * (N * N * m) ** 2:   # core.EMPTY
                    g[j, i] = E[Vv >= 1].sum() / E.sum()
        out[axis] = mask_grid(g, tag, N, st)
    return (out['h'] - out['v']) * 100.0, out['v'] * 100.0


if __name__ == '__main__':
    res = {}
    for tag, path in DESIGNS:
        L = luminance(np.asarray(Image.open(path).convert('RGB')))
        base = None
        rows = []
        for name, law in LAWS:
            d, sv = dir_map(L, law, tag)
            fin = np.isfinite(d)
            v = d[fin]
            if base is None:
                base = v
                rho_s = 1.0
            else:
                rho_s = stats.spearmanr(base, v).statistic
            rows.append(dict(law=name, mean=float(v.mean()),
                             gt10=float(100 * (np.abs(v) > 10).mean()),
                             surv=float(np.nanmean(sv)), spearman=float(rho_s)))
            print('%s  %-18s mean %+6.1f  >10pp %5.1f%%  surviving %5.1f%%  '
                  'rank r vs baseline %.3f'
                  % (tag, name, rows[-1]['mean'], rows[-1]['gt10'],
                     rows[-1]['surv'], rho_s), flush=True)
        res[tag] = rows
        print()
    json.dump(res, open('model_calc/projection_robustness.json', 'w'), indent=1)
    print('wrote model_calc/projection_robustness.json')
