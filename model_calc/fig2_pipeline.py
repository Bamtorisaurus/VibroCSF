"""Fig. 1: the procedure of section 3 applied to two 2 deg patches of the
section 4.3 screens (PPD 60, v = 5 deg/s, vertical motion, band 1.0-10 c/deg).

Patches are chosen by rule, not by hand, from content-bearing patches of all
nine screens (in-band energy above the median of all patches, RMS contrast
>= 0.15 and structure in >= 45 % of 0.25 deg blocks, as for the Block A
candidates):
  A (coarse) = lowest energy-weighted mean frequency
  B (fine)   = lowest surviving fraction

    python model_calc/fig2_pipeline.py
"""
import sys, os, json
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiment_program'))
sys.path.insert(0, os.path.join(ROOT, 'model_calc'))
os.chdir(ROOT)
from core.vibrocsf import (luminance, analyse_patch, window_grid, analysis_window,
                           window_px, RHO_CAP)
from designs import DESIGNS

PPD, V, LO = 60.0, 5.0, 1.0
TITLE_V = 'Log visibility\n%.1f%%, Vrep = %.3g'
TITLE_VEFF = 'Projected speed (deg/s)'
N = window_px(2.0, PPD)
ST = N // 2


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

def candidates():
    rows = []
    for tag, _, screen, path in DESIGNS:
        L = luminance(np.asarray(Image.open(path).convert('RGB')))
        H, W = L.shape
        for oy in range(0, H - N + 1, ST):
            for ox in range(0, W - N + 1, ST):
                r = analyse_patch(L, oy, ox, N, PPD, V, 'v', LO, RHO_CAP)
                if r:
                    p = L[oy:oy + N, ox:ox + N]
                    rms = float(p.std() / max(p.mean(), 1e-6))
                    b = 15                                   # 0.25 deg blocks
                    blk = p[:N // b * b, :N // b * b].reshape(N // b, b, N // b, b)
                    cover = float((blk.std(axis=(1, 3)) > 0.03).mean())
                    rows.append(dict(tag=tag, screen=screen, path=path, oy=oy,
                                     ox=ox, rms=rms, cover=cover, **r))
    e_med = np.median([r['energy'] for r in rows])
    # same "real detail" criteria as the Block A candidates (section 7.1)
    pool = [r for r in rows if r['energy'] > e_med and r['rms'] >= 0.15
            and r['cover'] >= 0.45]
    a = min(pool, key=lambda r: r['mean_rho'])
    b = min(pool, key=lambda r: r['survival'])
    return a, b, len(pool)


def spectra(rec):
    L = luminance(np.asarray(Image.open(rec['path']).convert('RGB')))
    pch = L[rec['oy']:rec['oy'] + N, rec['ox']:rec['ox'] + N]
    rho, thr = window_grid(N, PPD, V, 'v')
    w, wbar = analysis_window(N)
    m = max(float(pch.mean()), 1e-6)
    F = np.fft.fft2((pch - m) * w)
    mag = np.abs(F)
    Vv = (2.0 * mag / (N * N * m * wbar)) / thr
    rgb = np.asarray(Image.open(rec['path']).convert('RGB'))[
        rec['oy']:rec['oy'] + N, rec['ox']:rec['ox'] + N]
    tap = (pch - m) * w + m
    return rgb, tap, np.fft.fftshift(mag * mag), np.fft.fftshift(Vv)


def figure(a, b):
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['pdf.fonttype']=42
    import matplotlib.pyplot as plt
    f = np.fft.fftshift(np.fft.fftfreq(N, 1.0) * PPD)
    fy, fx = np.meshgrid(f, f, indexing='ij')
    rho = np.hypot(fx, fy)
    rho[rho == 0] = 1e-9
    veff = V * np.abs(fy) / rho
    thr = np.fft.fftshift(window_grid(N, PPD, V, 'v')[1])
    ext = (f[0], f[-1], f[0], f[-1])
    lim = RHO_CAP * 1.6
    fig, ax = plt.subplots(4, 3, figsize=(6.35, 7.55))
    for col, rec in enumerate([a, b]):
        rgb, tap, E, Vv = spectra(rec)
        ax[0, col].imshow(rgb)
        ax[0, col].set_title('Input (%d px)' % N, fontsize=8.6)
        ax[1, col].imshow(tap, cmap='gray')
        ax[1, col].set_title('Tapered luminance', fontsize=8.6)
        ax[2, col].imshow(np.log10(E + 1e-9), cmap='magma', extent=ext,
                          origin='lower')
        ax[2, col].set_title('Log power', fontsize=8.6)
        im = ax[3, col].imshow(np.log10(np.maximum(Vv, 1e-4)), cmap='viridis',
                               vmin=-4, vmax=4, extent=ext, origin='lower')
        ax[3, col].contour(fx, fy, Vv, levels=[1.0], colors='k', linewidths=1)
        ax[3, col].set_title(TITLE_V % (100 * rec['survival'], rec['V_rep']),
                             fontsize=8.6)
        fig.colorbar(im, ax=ax[3, col], shrink=.8,ticks=[-4,0,4])
        for r in (0, 1):
            ax[r, col].set_xticks([]); ax[r, col].set_yticks([])
        for r in (2, 3):
            ax[r, col].set_xlim(-lim, lim)
            ax[r, col].set_ylim(-lim, lim)
            ax[r, col].set_xlabel('Horizontal (c/deg)')
            ax[r, col].set_ylabel('f_y (c/deg)')
    im = ax[1, 2].imshow(veff, cmap='viridis', extent=ext, origin='lower')
    ax[1, 2].set_title(TITLE_VEFF, fontsize=8.6)
    fig.colorbar(im, ax=ax[1, 2], shrink=.8,ticks=[0,2,4])
    im = ax[2, 2].imshow(np.log10(thr), cmap='cividis', vmin=-3, vmax=3,
                         extent=ext, origin='lower')
    ax[2, 2].set_title('Log threshold', fontsize=8.6)
    fig.colorbar(im, ax=ax[2, 2], shrink=.8,ticks=[-3,0,3])
    for r in (1, 2):
        ax[r, 2].set_xlim(-lim, lim)
        ax[r, 2].set_ylim(-lim, lim)
        ax[r, 2].set_xlabel('Horizontal (c/deg)')
        ax[r, 2].set_ylabel('f_y (c/deg)')
    ax[0, 2].axis('off')
    ax[3, 2].axis('off')
    for a0 in fig.axes:
        a0.tick_params(labelsize=8.6,length=2,pad=1)
        for lab in [a0.xaxis.label,a0.yaxis.label]:lab.set_fontsize(8.6)
    for a0 in ax.flat:
        if a0.get_xlabel():
            a0.set_xticks([-10,0,10]);a0.set_yticks([-10,0,10])
            a0.set_xlabel('Horizontal (c/deg)',labelpad=1)
            a0.set_ylabel('Vertical (c/deg)',labelpad=1)
    fig.subplots_adjust(left=.085,right=.965,top=.914,bottom=.067,hspace=.79,wspace=.55)
    for j,h in enumerate(['(a) C1, coarse','(b) S1, fine','(c) Shared model']):
        box=ax[0,j].get_position()
        fig.text((box.x0+box.x1)/2,.97,h,ha='center',fontsize=9.5)
    save_print_figure(fig,'figures/Figure_1.pdf')


if __name__ == '__main__':
    a, b, n = candidates()
    for k, r in (('A', a), ('B', b)):
        print('%s  %s %-16s (%4d,%4d)  mean rho %.2f  surviving %.1f %%  V_rep %.3g'
              % (k, r['tag'], r['screen'], r['ox'], r['oy'], r['mean_rho'],
                 100 * r['survival'], r['V_rep']))
    print('pool %d patches' % n)
    figure(a, b)
    json.dump(dict(A=a, B=b), open('model_calc/fig2.json', 'w'), indent=1)
    print('wrote figures/Figure_1.pdf, model_calc/fig2.json')

