"""Compare screen-level direction scores under Kelly and stelaCSF.
Kelly (1979) and stelaCSF (Mantiuk, Ashraf and Chapiro, 2022).

stelaCSF is a port of the official MATLAB class (github.com/gfxdisp/stelaCSF,
CSF_stelaCSF.m + CSF_base.get_lum_dep, default parameters of the run
stela-csf_all_2022-04-16_16-48), achromatic, foveal. It differs from Kelly in
three ways that matter here:

  - it is a free-viewing CSF, so "at rest" is t_frequency = 0 and no drift
    floor is applied (the floor of 3.2 is a correction to a stabilised CSF);
  - it takes temporal frequency, so motion enters as f_t = v |f_par| (3.1);
  - it takes the adapting luminance and the stimulus area. Luminance is the
    patch mean times a display peak (L_PEAK, cd/m^2); area is a fixed AREA
    deg^2 for the 2 deg tapered aperture. Both are choices and are varied.

    python model_calc/stela_robustness.py
"""
import sys, os, json
import numpy as np
from PIL import Image
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiment_program'))
os.chdir(ROOT)
from core.vibrocsf import (luminance, kelly_S, analysis_window, window_px,
                           RHO_CAP, EMPTY)

sys.path.insert(0, os.path.join(ROOT, 'model_calc'))
from designs import DESIGNS as _D, mask_grid
DESIGNS = [(t, p) for t, _, _, p in _D]

V, WIN, LO = 5.0, 2.0, 1.0

# ---------------------------------------------------------------- stelaCSF
SUST = dict(S_max=[68.9501, 59.5023, 0.164274, 7.54866e-07, 7.77268e+09],
            f_max=[1.62144, 36.6565, 0.255823], bw=0.000219263, a=0.103686)
TRANS = dict(S_max=[0.500846, 57.3469], f_max=[0.0267489], bw=1.75147,
             a=0.000273289)
SIGMA_SUST, SIGMA_TRANS = 5.79336, 0.12314


def _lum_dep(p, L):
    if len(p) == 1:
        return p[0] * np.ones_like(L)
    if len(p) == 2:
        return p[1] * L ** p[0]
    if len(p) == 3:
        return p[0] * (1 + p[1] / L) ** (-p[2])
    return p[0] * (1 + p[1] / L) ** (-p[2]) * (1 - (1 + p[3] / L) ** (-p[4]))


def _achrom(rho, area, L, par):
    S_max = _lum_dep(par['S_max'], L)
    f_max = _lum_dep(par['f_max'], L)
    S_LP = 10.0 ** (-(np.log10(rho) - np.log10(f_max)) ** 2 / (2.0 ** par['bw']))
    ss = (rho < f_max) & (S_LP < 1 - par['a'])
    S_LP = np.where(ss, 1 - par['a'], S_LP)
    Ac = 270.0 / (1 + (rho / 0.65) ** 2)
    return S_max * S_LP * np.sqrt(Ac / (1 + Ac / area)) * rho


def stela_S(rho, ft, L, area):
    ft = np.abs(ft)
    R_s = np.exp(-ft ** 1.3314 / SIGMA_SUST)
    R_t = np.exp(-np.abs(ft ** 0.1898 - 5.0 ** 0.1898) ** 2 / SIGMA_TRANS)
    return R_s * _achrom(rho, area, L, SUST) + R_t * _achrom(rho, area, L, TRANS)


# ---------------------------------------------------------------- per patch
_g = {}


def freq_grid(N, ppd):
    if N not in _g:
        f = np.fft.fftfreq(N, d=1.0) * ppd
        fy, fx = np.meshgrid(f, f, indexing='ij')
        rho = np.hypot(fx, fy)
        rho[0, 0] = 1e-9
        sel = (rho >= LO) & (rho < RHO_CAP)   # same band edges as core.analyse_patch
        sel[0, 0] = False
        _g[N] = (rho, np.abs(fx), np.abs(fy), sel)
    return _g[N]


def patch_surv(pch, ppd, model, l_peak, area):
    """Surviving fraction (%) at rest, under vertical and horizontal motion."""
    N = pch.shape[0]
    rho, fx, fy, sel = freq_grid(N, ppd)
    w, wbar = analysis_window(N)
    m = max(float(pch.mean()), 1e-6)
    mag = np.abs(np.fft.fft2((pch - m) * w))
    C = (2.0 * mag / (N * N * m * wbar))[sel]
    E = (mag * mag)[sel]
    if E.sum() <= EMPTY * (N * N * m) ** 2:              # core.EMPTY
        return None
    r, ax, ay = rho[sel], fx[sel], fy[sel]
    out = []
    for par in (None, ay, ax):                    # rest, vertical, horizontal
        if model == 'kelly':
            S = kelly_S(r, 0.0 if par is None else V * par / r)
        else:
            ft = 0.0 if par is None else V * par
            S = stela_S(r, ft, max(m * l_peak, 1e-3), area)
        out.append(100.0 * E[C * S >= 1].sum() / E.sum())
    return out


def screen_maps(L, tag, ppd, model, l_peak, area):
    N = window_px(WIN, ppd)
    st = N // 2
    H, W = L.shape
    sh = ((H - N) // st + 1, (W - N) // st + 1)
    g = [np.full(sh, np.nan) for _ in range(3)]
    for j in range(sh[0]):
        for i in range(sh[1]):
            s = patch_surv(L[j * st:j * st + N, i * st:i * st + N], ppd, model,
                           l_peak, area)
            if s is not None:
                for k in range(3):
                    g[k][j, i] = s[k]
    return [mask_grid(x, tag, N, st) for x in g]


CONDS = [('stela L=200 A=1', 200.0, 1.0),
         ('stela L=50 A=1', 50.0, 1.0),
         ('stela L=500 A=1', 500.0, 1.0),
         ('stela L=200 A=0.4', 200.0, 0.4),
         ('stela L=200 A=4', 200.0, 4.0)]


def section6():
    res = {}
    for tag, path in DESIGNS:
        L = luminance(np.asarray(Image.open(path).convert('RGB')))
        r0, v0, h0 = screen_maps(L, tag, 60.0, 'kelly', 0, 0)
        fin = np.isfinite(v0)
        d0, lv0 = (h0 - v0)[fin], (r0 - v0)[fin]
        rows = [dict(model='kelly', mean=float(d0.mean()),
                     gt10=float(100 * (np.abs(d0) > 10).mean()),
                     surv=float(v0[fin].mean()), r_dir=1.0, r_lossv=1.0)]
        for name, lp, ar in CONDS:
            r, v, h = screen_maps(L, tag, 60.0, 'stela', lp, ar)
            d, lv = (h - v)[fin], (r - v)[fin]
            rows.append(dict(model=name, mean=float(d.mean()),
                             gt10=float(100 * (np.abs(d) > 10).mean()),
                             surv=float(v[fin].mean()),
                             r_dir=float(stats.spearmanr(d0, d).statistic),
                             r_lossv=float(stats.spearmanr(lv0, lv).statistic)))
        for x in rows:
            print('%s  %-18s dir mean %+6.1f  >10pp %5.1f%%  surv(V) %5.1f%%  '
                  'rank r dir %.3f  loss_v %.3f' % (tag, x['model'], x['mean'],
                  x['gt10'], x['surv'], x['r_dir'], x['r_lossv']), flush=True)
        print()
        res[tag] = rows
    return res



if __name__=='__main__':
    json.dump(section6(),open('model_calc/stela_screens.json','w'),indent=1)

