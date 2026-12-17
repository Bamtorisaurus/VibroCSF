"""Figures 3-6 and the tables of sections 4.2-4.4, 5.1 and 7.2 (Table 6).

None of these use the design images; all follow from Kelly's function
(core.vibrocsf.kelly_S) and, for Fig. 5 and 4.3, from synthetic images built
here with a fixed seed.

    python model_calc/figs_model.py          # writes figures/fig2..fig4, model_calc/figs_model.json
"""
import sys, os, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiment_program'))
os.chdir(ROOT)
from core.vibrocsf import kelly_S, analysis_window, V_DRIFT, RHO_CAP

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype']=42
import matplotlib.pyplot as plt

OUT = {}
VELS = (0.5, 1, 2, 5, 10, 20)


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

def thr(rho, v):
    return 1.0 / kelly_S(rho, v)


# ------------------------------------------------------------------ Fig. 3
def fig3():
    rho = np.logspace(-1, 1.5, 400)
    fig, ax = plt.subplots(figsize=(6.3, 4.7))
    for v, ls in [(0.15, '-'), (1, '-'), (2, '-'), (5, '-'), (10, '--'), (20, '--')]:
        lab = 'v = %g' % v + ('  (free-viewing reference)' if v == 0.15 else '')
        ax.loglog(rho, kelly_S(rho, v), ls, lw=2, label=lab)
    ax.axvline(RHO_CAP, color='k', ls=':', lw=1)
    ax.text(10.3, 2.5, 'Kelly calibration\nlimit, 10 c/deg', fontsize=8)
    ax.set_ylim(0.5, 600)
    ax.set_xlabel('spatial frequency  rho  (c/deg)')
    ax.set_ylabel('contrast sensitivity  S(rho, v)')
    ax.set_title('Spatio-velocity contrast sensitivity, by retinal velocity (deg/s)',
                 fontsize=10)

    ax.legend(fontsize=9, loc='lower center')
    from matplotlib.ticker import FuncFormatter
    def log_number(v,pos):
        return ('%gM'%(v/1000000)) if v>=1000000 else (('%g'%v) if v<10000 else ('%gk'%(v/1000)))
    for pane in fig.axes:
        for axis in [pane.xaxis,pane.yaxis]:
            if axis.get_scale()=='log' and 'Log' in type(axis.get_major_formatter()).__name__:
                axis.set_major_formatter(FuncFormatter(log_number))
    fig.tight_layout()
    # no longer a paper figure; kept for reference
    pass
    # 2.2 peak migration
    peaks = {}
    for v in (0.15, 1, 5, 20):
        r = np.logspace(-2, 1.5, 20000)
        S = kelly_S(r, v)
        peaks[str(v)] = dict(rho_peak=float(r[S.argmax()]),
                             formula=7.31 / (max(v, V_DRIFT) + 2),
                             S_peak=float(S.max()))
    OUT['peaks'] = peaks


# ------------------------------------------------------------------ Fig. 4
def crossover(v):
    r = np.logspace(-1.5, 1.2, 200000)
    d = thr(r, v) - thr(r, V_DRIFT)
    i = np.where(np.diff(np.sign(d)) != 0)[0]
    return float(r[i[0]])


def fig4():
    rho = np.logspace(-1, 1.5, 400)
    x5 = crossover(5)
    fig, ax = plt.subplots(figsize=(6.3, 4.7))
    ax.axvspan(0.1, x5, color='#2a9d73', alpha=.12)
    ax.loglog(rho, thr(rho, V_DRIFT), 'k', lw=2.4, label='Static (0.15 deg/s)')
    for v, c in [(1, '#2a9d73'), (5, '#e05a2b'), (20, '#8e44ad')]:
        ax.loglog(rho, thr(rho, v), color=c, ls={1:'--',5:'-.',20:':'}[v], lw=2, label='moving,  v = %g' % v)
    ax.axvline(x5, color='#2a9d73', ls='--')
    ax.axvline(RHO_CAP, color='k', ls=':', lw=1)
    ax.text(RHO_CAP * 0.93, 1.1, 'calibration\nlimit, 10 c/deg', fontsize=9, color='.3',
            ha='right', bbox=dict(fc='w', ec='none', pad=1))
    ax.text(0.18, 0.45, 'motion LOWERS threshold\nbelow %.2f c/deg  (v = 5)' % x5,
            color='#1d6b4f', fontsize=9)
    ax.set_ylim(1e-3, 2)
    ax.set_xlabel('spatial frequency  rho  (c/deg)')
    ax.set_ylabel('Threshold contrast (1/S)')
    ax.set_title('Threshold at low spatial frequency, static against moving',
                 fontsize=10)

    ax.legend(fontsize=9, loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,frameon=False)
    from matplotlib.ticker import FuncFormatter
    def log_number(v,pos):
        return ('%gM'%(v/1000000)) if v>=1000000 else (('%g'%v) if v<10000 else ('%gk'%(v/1000)))
    for pane in fig.axes:
        for axis in [pane.xaxis,pane.yaxis]:
            if axis.get_scale()=='log' and 'Log' in type(axis.get_major_formatter()).__name__:
                axis.set_major_formatter(FuncFormatter(log_number))
    fig.tight_layout()
    save_print_figure(fig,'figures/Figure_3.pdf')
    OUT['crossover'] = {str(v): crossover(v) for v in (1, 5, 20)}
    OUT['table_4_4'] = {str(r): [float(thr(r, V_DRIFT)), float(thr(r, 5)),
                                 float(thr(r, 20))] for r in (0.25, 0.5, 1.0, 4.0)}


# ------------------------------------------------------------------ 4.1-4.3
PPD, NIMG = 60.0, 256


def _grid(N):
    f = np.fft.fftfreq(N, 1.0) * PPD
    fy, fx = np.meshgrid(f, f, indexing='ij')
    rho = np.hypot(fx, fy)
    rho[0, 0] = 1e-9
    sel = (rho >= 1.0) & (rho < RHO_CAP)
    return rho, np.abs(fy), sel


def scores(img, v):
    """Surviving energy (%) of a whole image (one Hann window) under vertical
    motion, by the three formulations of 4.1: radial ratio, radial threshold,
    2-D threshold."""
    N = img.shape[0]
    rho, fy, sel = _grid(N)
    w, wbar = analysis_window(N)
    m = img.mean()
    mag = np.abs(np.fft.fft2((img - m) * w))
    C = (2 * mag / (N * N * m * wbar))[sel]
    E = (mag * mag)[sel]
    r, ay = rho[sel], fy[sel]
    R = np.minimum(kelly_S(r, v) / kelly_S(r, V_DRIFT), 1.0)   # attenuation ratio
    ratio = 100 * (E * R).sum() / E.sum()
    rad = 100 * E[C * kelly_S(r, v) >= 1].sum() / E.sum()
    twod = 100 * E[C * kelly_S(r, v * ay / r) >= 1].sum() / E.sum()
    return ratio, rad, twod


def radial_spectrum(img):
    N = img.shape[0]
    rho, _, _ = _grid(N)
    w, _ = analysis_window(N)
    E = np.abs(np.fft.fft2((img - img.mean()) * w)) ** 2
    edges = np.arange(0.5, PPD / 2, 60.0 / N * 1.0)
    k = np.digitize(rho.ravel(), edges)
    return edges, np.bincount(k, E.ravel(), len(edges) + 1)[1:len(edges)]


def anisotropic(seed=1):
    """1/f noise with energy concentrated along f_x (vertical stripes),
    mean 0.5, r.m.s. contrast 0.3."""
    rng = np.random.default_rng(seed)
    N = NIMG
    f = np.fft.fftfreq(N)
    fy, fx = np.meshgrid(f, f, indexing='ij')
    rho = np.hypot(fx, fy)
    rho[0, 0] = 1
    amp = (1 / rho) * np.exp(-(fy / (rho * 0.35)) ** 2)   # angular concentration
    amp[0, 0] = 0
    ph = np.fft.fft2(rng.standard_normal((N, N)))
    img = np.real(np.fft.ifft2(amp * ph / np.abs(ph)))
    img = img / img.std() * 0.3 * 0.5
    return img + 0.5


def fig5():
    A = anisotropic()
    B = np.rot90(A).copy()
    eA, sA = radial_spectrum(A)
    _, sB = radial_spectrum(B)
    mism = 100 * np.abs(sA - sB).sum() / sA.sum()
    rows = {str(v): [scores(A, v), scores(B, v)] for v in VELS}
    OUT['fig5'] = dict(mismatch_pct=float(mism), rows=rows)
    fig = plt.figure(figsize=(6.35, 5.9))
    g = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    for k, (im, t) in enumerate([(A, '(a)  image A\nVertical stripes'),
                                 (B, '(b)  Rotated 90°\nHorizontal stripes')]):
        a = fig.add_subplot(g[0, k])
        a.imshow(im, cmap='gray', vmin=0, vmax=1)
        a.set_title(t, fontsize=10)
        a.set_xticks([]); a.set_yticks([])
    a = fig.add_subplot(g[0, 2])
    a.loglog(eA[:-1], sA, lw=3, color='#2a9d73', label='A')
    a.loglog(eA[:-1], sB, '--', color='#e05a2b', label='B')
    a.set_title('(c)  Radial spectra\n%.4f%% mismatch' % mism,
                fontsize=10)
    a.set_xlabel('Frequency (c/deg)')
    a.set_ylabel('radial power')
    a.legend(frameon=False)

    a = fig.add_subplot(g[1, :])
    v = np.array(VELS, float)
    ta = np.array([rows[str(x)][0][2] for x in VELS])
    tb = np.array([rows[str(x)][1][2] for x in VELS])
    rr = np.array([rows[str(x)][0][1] for x in VELS])
    a.semilogx(v, ta, 'o-', color='#2a9d73', lw=2.5, ms=8,
               label='2-D, A')
    a.semilogx(v, tb, 's-', color='#e05a2b', lw=2.5, ms=8,
               label='2-D, B')
    a.semilogx(v, rr, '^:', color='#555', lw=2, ms=8,
               label='Radial, A and B')
    a.fill_between(v, ta, tb, color='#f4b860', alpha=.3)
    for x, p, q in zip(v, ta, tb):
        if abs(p-q)<13:continue
        a.text(x, (p + q) / 2, '%.0f pp' % (p - q), ha='center', fontsize=9,
               color='#7a4a00')
    a.set_xticks(v)
    a.set_xticklabels(['%g' % x for x in v])
    a.set_xlabel('retinal slip velocity  v  [deg/s]  —  vertical motion')
    a.set_ylabel('surviving energy  [%]')
    a.set_title('(d)  Survival under vertical motion',
                fontsize=10, loc='left')

    a.legend(fontsize=9, loc='upper center',bbox_to_anchor=(.5,-.32),ncol=3,frameon=False)
    from matplotlib.ticker import FuncFormatter
    def log_number(v,pos):
        return ('%gM'%(v/1000000)) if v>=1000000 else (('%g'%v) if v<10000 else ('%gk'%(v/1000)))
    for pane in fig.axes:
        for axis in [pane.xaxis,pane.yaxis]:
            if axis.get_scale()=='log' and 'Log' in type(axis.get_major_formatter()).__name__:
                axis.set_major_formatter(FuncFormatter(log_number))
    fig.tight_layout()
    save_print_figure(fig,'figures/Figure_2.pdf')


def rank_reversal():
    """4.3: single-frequency grating with its frequency vector along the motion
    (bars perpendicular to it) against isotropic 1/f noise, both 0.3 r.m.s."""
    N = NIMG
    y = np.arange(N)[:, None] * np.ones((1, N))
    rho0 = 3.0
    P = 0.5 * (1 + 0.3 * np.sqrt(2) * np.sin(2 * np.pi * rho0 * y / PPD))
    rng = np.random.default_rng(2)
    f = np.fft.fftfreq(N)
    fy, fx = np.meshgrid(f, f, indexing='ij')
    r = np.hypot(fx, fy); r[0, 0] = 1
    amp = 1 / r; amp[0, 0] = 0
    ph = np.fft.fft2(rng.standard_normal((N, N)))
    Q = np.real(np.fft.ifft2(amp * ph / np.abs(ph)))
    Q = Q / Q.std() * 0.15 + 0.5
    Prot = P.T                      # bars along the motion: same radial spectrum
    # [0] radial ratio, [1] radial threshold, [2] 2-D threshold. 4.1(a) quotes the
    # 2-D row for Prot and the direction-blind rows for it, to show that the shared
    # score a scale-only account returns can also be the wrong one.
    OUT['rank_reversal'] = dict(
        rho_P=rho0,
        rows={str(v): [scores(P, v)[2], scores(Q, v)[2], scores(Prot, v)[2]] for v in VELS},
        blind={str(v): [scores(P, v)[1], scores(Q, v)[1], scores(Prot, v)[1],
                        scores(P, v)[0], scores(Q, v)[0]] for v in VELS})


# ------------------------------------------------------------------ Fig. 6
def fig6():
    f_hz, a_rms, dist = 4.0, 2.5, 1.0
    v_unc = np.degrees(a_rms / (2 * np.pi * f_hz) / dist)
    rho = np.logspace(np.log10(0.5), np.log10(20), 400)
    sf = np.array([7.5, 10.0, 12.5])
    # Which cause can produce an elevation that GROWS with fineness, for the
    # vertical gratings the kinematics say motion cannot touch.
    #   finite extent: the field is 60 mm high at 1 m, so energy spreads off the
    #     axis by about 1/H and the speed it supplies is v*(1/H)/rho, falling with rho
    #   impure head motion: the same off-axis speed at every rho
    H_deg = np.degrees(2 * np.arctan(0.060 / 2 / dist))
    spread = 1.0 / H_deg
    OUT['fig6'] = dict(v_uncompensated=float(v_unc),
                       thr_uncompensated=[float(x) for x in thr(sf, v_unc)],
                       elevation_v1=[float(x) for x in thr(sf, 1.0) / thr(sf, V_DRIFT)],
                       field_height_deg=float(H_deg),
                       extent_spread_cpd=float(spread),
                       extent_v_eff_uncompensated=[float(v_unc * spread / r) for r in sf],
                       extent_v_eff_v1=[float(1.0 * spread / r) for r in sf],
                       impure_elevation_v05=[float(x) for x in
                                             thr(sf, 0.5) / thr(sf, V_DRIFT)])
    fig, ax = plt.subplots(2, 1, figsize=(6.35, 7.1))
    a = ax[0]
    a.axhspan(1, 1e5, color='#ddd', alpha=.5)
    a.loglog(rho, thr(rho, V_DRIFT), color='#2a9d73', lw=2.2, label='static (eye drift 0.15°/s)')
    a.loglog(rho, thr(rho, 1.0), color='#8b3a1a', ls='-.', lw=2, label='model, v = 1°/s (illustration)')
    a.loglog(rho, thr(rho, v_unc), '--', color='#a33', lw=2.2,
             label='model, v = %.2f°/s, no compensation' % v_unc)
    for s in sf:
        a.axvline(s, color='grey', ls=':', lw=.8)
    a.text(2.5, 3e3, 'contrast > 1,\nnot measurable', fontsize=9, color='#555')
    a.set_ylim(3e-3, 1e5)
    a.set_xlim(0.5, 20)
    a.set_xticks([1, 2, 5, 7.5, 10, 12.5, 20])
    a.set_xticklabels(['1', '2', '5', '7.5', '10', '12.5', '20'])
    a.set_xlabel('Frequency (c/deg)')
    a.set_ylabel('threshold contrast')
    a.set_title('(a)  Moseley & Griffin (1987) Exp. 1 conditions\n'
                '4 Hz, 2.5 m/s² RMS, 1 m viewing distance', loc='left', fontsize=10)
    a.legend(fontsize=9, loc='center left')

    b = ax[1]
    el = thr(sf, 1.0) / thr(sf, V_DRIFT)
    b.semilogy(range(3), el, 'D', color='#8b3a1a', ms=11,
               label='horizontal grating (⊥ axis), v = 1°/s')
    for i, e in enumerate(el):
        b.text(i, e * 1.25, '%.1f×' % e, ha='center', color='#8b3a1a')
    b.axhline(1.0, color='#2a9d73', lw=2.2,
              label='vertical grating (∥ axis), model predicts 1.0× at any v')
    b.text(1.9, 1.18, 'M&G observed a\nsignificant elevation\nhere',
           fontsize=9, color='#a33')
    b.set_xticks(range(3))
    b.set_xticklabels(['%.1f c/deg' % s for s in sf])
    b.set_xlim(-0.6, 2.9)
    b.set_ylim(0.8, 100)
    b.set_ylabel('predicted threshold elevation  (× static)')
    b.set_title('(b)  predicted elevation at v = 1°/s',
                loc='left', fontsize=10)
    b.legend(fontsize=9, loc='upper left')

    from matplotlib.ticker import FuncFormatter
    def log_number(v,pos):
        return ('%gM'%(v/1000000)) if v>=1000000 else (('%g'%v) if v<10000 else ('%gk'%(v/1000)))
    for pane in fig.axes:
        for axis in [pane.xaxis,pane.yaxis]:
            if axis.get_scale()=='log' and 'Log' in type(axis.get_major_formatter()).__name__:
                axis.set_major_formatter(FuncFormatter(log_number))
    fig.tight_layout()
    save_print_figure(fig,'figures/Figure_4.pdf')


# ------------------------------------------------------------------ Table 6
def table6():
    rows = {}
    for r in (0.2, 0.25, 0.3, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0):
        ts, tm = thr(r, V_DRIFT), thr(r, 5.0)
        C = np.sqrt(ts * tm)
        rows[str(r)] = dict(static=float(ts), moving=float(tm), C=float(C),
                            x_static=float(C / ts), x_moving=float(C / tm))
    OUT['table6'] = rows


if __name__ == '__main__':
    fig3(); fig4(); fig5(); rank_reversal(); fig6(); table6()
    json.dump(OUT, open('model_calc/figs_model.json', 'w'), indent=1)
    print(json.dumps(OUT, indent=1))
