"""The method run on two published vibration stimulus sets, 4.2.

Andersson and von Hofsten (1999) aircraft index symbols, and Lin et al. (2008)
vibrating numeric displays. Both reported a direction effect; this script asks
what the method predicts for their stimuli.

    python model_calc/published_sets.py     # writes model_calc/published_sets.json
"""
import sys, os, json, math
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiment_program'))
os.chdir(ROOT)
from core.vibrocsf import analyse_patch, analysis_window, RHO_CAP

OUT = {}
ARC = 1.0 / 60.0

# ===================================================== Andersson & von Hofsten
# Stated sizes: head 7 mm = 17.2', index line 5 mm = 12.3', line pitch
# 1.7 mm = 4.2', vector 15 mm = 36.9'. The four agree on 2.46 arcmin/mm.
A_ARCMIN_PER_MM = 4.2 / 1.7
A_PPD = 1.0 / (0.35 * A_ARCMIN_PER_MM / 60.0)
A_WHITE, A_BLACK = 1.0, 1.0 - 0.941          # luminance contrast 0.941
A_SS = 4                                      # supersample for the oblique cases


def a_line(img, cy, cx, length_px, width_px, angle_deg):
    H, W = img.shape
    t = math.radians(angle_deg)
    ct, st = math.cos(t), math.sin(t)
    y, x = np.mgrid[0:H, 0:W]
    dy, dx = y - cy, x - cx
    along = dx * ct + dy * st
    across = -dx * st + dy * ct
    img[(np.abs(along) <= length_px / 2) & (np.abs(across) <= width_px / 2)] = A_BLACK


def a_index(n_lines, orient_deg, win_deg=2.0, scale=1.0, ss=A_SS):
    """n_lines parallel index lines, each running at orient_deg, stacked
    perpendicular to themselves at the 4.2 arcmin pitch."""
    N = int(round(win_deg * A_PPD * ss))
    img = np.full((N, N), A_WHITE, float)
    c = (N - 1) / 2.0
    length = 12.3 * ARC * scale * A_PPD * ss
    width = 0.35 * A_ARCMIN_PER_MM * ARC * scale * A_PPD * ss
    pitch = 4.2 * ARC * scale * A_PPD * ss
    t = math.radians(orient_deg)
    sy, sx = math.cos(t), -math.sin(t)
    for o in (np.arange(n_lines) - (n_lines - 1) / 2.0) * pitch:
        a_line(img, c + o * sy, c + o * sx, length, width, orient_deg)
    n = N // ss * ss
    return img[:n, :n].reshape(n // ss, ss, n // ss, ss).mean(axis=(1, 3))


def orientation_energy(img, ppd, lo, hi):
    """Energy-weighted mean |cos| for vertical motion, and mean rho."""
    N = img.shape[0]
    w, _ = analysis_window(N)
    E = np.abs(np.fft.fft2((img - img.mean()) * w)) ** 2
    f = np.fft.fftfreq(N, d=1.0) * ppd
    fy, fx = np.meshgrid(f, f, indexing='ij')
    rho = np.hypot(fx, fy)
    rho[0, 0] = 1e-9
    sel = (rho >= lo) & (rho < hi)
    sel[0, 0] = False
    Es = E[sel]
    return (float((Es * (np.abs(fy) / rho)[sel]).sum() / Es.sum()),
            float((Es * rho[sel]).sum() / Es.sum()))


def andersson():
    res = {'ppd': A_PPD,
           'implied_distance_mm': 1.0 / math.tan(A_ARCMIN_PER_MM / 60 * math.pi / 180),
           'stated_optical_path_mm': 1490.0,
           'index_pitch_arcmin': {'exp12': 4.2, 'exp3': 4.2 * 0.67},
           'index_cpd': {'exp12': 60.0 / 4.2, 'exp3': 60.0 / (4.2 * 0.67)},
           'band_ceiling_cpd': RHO_CAP}
    orients = [('horizontal', 0.0), ('oblique_up', 45.0),
               ('oblique_down', -45.0), ('vertical', 90.0)]
    for band, (lo, hi) in [('1_10', (1.0, 10.0)), ('1_30', (1.0, 30.0))]:
        res['orientation_' + band] = {}
        for lbl, ang in orients:
            cosv, mrho = orientation_energy(a_index(4, ang), A_PPD, lo, hi)
            res['orientation_' + band][lbl] = {'mean_abs_cos': cosv, 'mean_rho': mrho}
    # survival across the reported frequencies, 40 arcmin read as peak and as p-p
    res['survival'] = {}
    for amp_lbl, A in [('peak', 40 * ARC), ('peak_to_peak', 20 * ARC)]:
        res['survival'][amp_lbl] = {}
        for hz in (3, 4, 5, 6, 7):
            v = 4 * A * hz                      # mean |speed| of a sinusoid
            row = {}
            for lbl, ang in orients:
                img = a_index(4, ang)
                r = analyse_patch(img, 0, 0, img.shape[0], A_PPD, v, 'v', 1.0, RHO_CAP)
                row[lbl] = None if r is None else r['survival']
            res['survival'][amp_lbl][str(hz)] = {'v_deg_s': v, **row}
    return res


# ====================================================================== Lin
L_PPD = 1.0 / (math.atan(0.337 / 600.0) * 180 / math.pi)
L_BG, L_FG = 0.50, 0.05
L_FONT = os.environ.get('ARIAL_PATH','C:/Windows/Fonts/arial.ttf')
L_ADVANCE_EM = 0.556                            # Arial digit advance
STRINGS = {1: ['3', '5', '8', '2', '7', '4'],
           2: ['38', '57', '82', '26', '71', '49'],
           4: ['3852', '5716', '8249', '2673', '7138', '4905']}


def l_render(digits, pt, win_deg=2.0, ss=3):
    from PIL import Image, ImageDraw, ImageFont
    N = int(round(win_deg * L_PPD))
    Ns, px = N * ss, int(round(pt * 96 / 72)) * ss
    img = Image.new('L', (Ns, Ns), 255)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(L_FONT, px)
    bb = d.textbbox((0, 0), digits, font=f)
    d.text(((Ns - (bb[2] - bb[0])) / 2 - bb[0], (Ns - (bb[3] - bb[1])) / 2 - bb[1]),
           digits, font=f, fill=0)
    a = np.asarray(img, float).reshape(N, ss, N, ss).mean(axis=(1, 3)) / 255.0
    return L_FG + (L_BG - L_FG) * a


def l_mean_survival(n_digits, pt, v, axis):
    vals = []
    for s in STRINGS[n_digits]:
        img = l_render(s, pt)
        r = analyse_patch(img, 0, 0, img.shape[0], L_PPD, v, axis, 1.0, RHO_CAP)
        if r is not None:
            vals.append(r['survival'])
    return float(np.mean(vals))


def l_row_share(n_digits, pt):
    """Share of in-band energy sitting at the inter-character pitch."""
    shares, orients = [], []
    rf = L_PPD / (pt * 96 / 72 * L_ADVANCE_EM)
    for s in STRINGS[n_digits]:
        img = l_render(s, pt)
        N = img.shape[0]
        w, _ = analysis_window(N)
        E = np.abs(np.fft.fft2((img - img.mean()) * w)) ** 2
        f = np.fft.fftfreq(N, d=1.0) * L_PPD
        fy, fx = np.meshgrid(f, f, indexing='ij')
        rho = np.hypot(fx, fy)
        rho[0, 0] = 1e-9
        sel = (rho >= 1.0) & (rho < RHO_CAP)
        sel[0, 0] = False
        near = (np.abs(rho - rf) < 0.4) & (np.abs(fy) < 0.6) & sel
        shares.append(E[near].sum() / E[sel].sum())
        orients.append((E[sel] * (np.abs(fx) / rho)[sel]).sum() / E[sel].sum())
    return float(np.mean(shares)), float(np.mean(orients)), float(rf)


def lin():
    FREQ, AMP, FONT, DIG = [2.5, 5, 10, 20, 40], [2, 4, 6, 8], [6, 9, 12], [1, 2, 4]
    res = {'ppd': L_PPD, 'font': 'Arial', 'advance_em': L_ADVANCE_EM,
           'pt_px_at_96dpi': {str(p): p * 96 / 72 for p in FONT},
           'deg_per_font': {str(p): p * 96 / 72 / L_PPD for p in FONT},
           'row_fundamental_cpd': {}, 'row_energy_share': {}, 'orientation': {}}
    for pt in FONT:
        for nd in DIG:
            sh, orv, rf = l_row_share(nd, pt)
            res['row_fundamental_cpd'][str(pt)] = rf
            res['row_energy_share']['%d_%d' % (pt, nd)] = sh
            res['orientation']['%d_%d' % (pt, nd)] = orv
    res['design'] = {}
    for div, lbl in [(1, 'peak'), (2, 'peak_to_peak')]:
        rows = []
        for hz in FREQ:
            for a in AMP:
                A = a * 96 / 72 / L_PPD / div
                v = 4 * A * hz
                for pt in FONT:
                    for nd in DIG:
                        rows.append({'hz': hz, 'amp_pt': a, 'pt': pt, 'digits': nd,
                                     'v_deg_s': v,
                                     'h': l_mean_survival(nd, pt, v, 'h'),
                                     'v': l_mean_survival(nd, pt, v, 'v')})
        H = np.array([r['h'] for r in rows]); V = np.array([r['v'] for r in rows])
        d = {'n_cells': len(rows), 'grand_h': float(H.mean()), 'grand_v': float(V.mean()),
             'grand_v_minus_h': float(V.mean() - H.mean()),
             'cells_horizontal_worse': int((V > H).sum()),
             'by_digits': {}, 'by_font': {}}
        for nd in DIG:
            s = [r for r in rows if r['digits'] == nd]
            h = np.array([r['h'] for r in s]); v = np.array([r['v'] for r in s])
            d['by_digits'][str(nd)] = {'h': float(h.mean()), 'v': float(v.mean()),
                                       'v_minus_h': float(v.mean() - h.mean()),
                                       'horizontal_worse': int((v > h).sum()), 'n': len(s)}
        for pt in FONT:
            s = [r for r in rows if r['pt'] == pt]
            h = np.array([r['h'] for r in s]); v = np.array([r['v'] for r in s])
            d['by_font'][str(pt)] = {'h': float(h.mean()), 'v': float(v.mean()),
                                     'v_minus_h': float(v.mean() - h.mean()),
                                     'horizontal_worse': int((v > h).sum()), 'n': len(s)}
        res['design'][lbl] = d
    return res


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    OUT['andersson'] = andersson()
    OUT['lin'] = lin()
    json.dump(OUT, open('model_calc/published_sets.json', 'w'), indent=1)
    a, l = OUT['andersson'], OUT['lin']
    print('ANDERSSON  ppd %.2f  index %.2f c/deg (Exp1-2), %.2f (Exp3)  ceiling %.0f'
          % (a['ppd'], a['index_cpd']['exp12'], a['index_cpd']['exp3'], a['band_ceiling_cpd']))
    print('  mean |cos| in 1-10 : ' + '  '.join(
        '%s %.3f' % (k, v['mean_abs_cos']) for k, v in a['orientation_1_10'].items()))
    print('  mean |cos| in 1-30 : ' + '  '.join(
        '%s %.3f' % (k, v['mean_abs_cos']) for k, v in a['orientation_1_30'].items()))
    print('LIN  ppd %.2f' % l['ppd'])
    print('  row fundamental  : ' + '  '.join(
        '%s pt %.2f c/deg' % (k, v) for k, v in l['row_fundamental_cpd'].items()))
    print('  row energy share : ' + '  '.join(
        '%s %.3f%%' % (k, 100 * v) for k, v in l['row_energy_share'].items()))
    for lbl in ('peak', 'peak_to_peak'):
        d = l['design'][lbl]
        print('  %s: grand V-H %+.4f  horizontal-worse %d/%d  | by digits ' % (
            lbl, d['grand_v_minus_h'], d['cells_horizontal_worse'], d['n_cells'])
            + '  '.join('%s:%+.4f' % (k, v['v_minus_h']) for k, v in d['by_digits'].items()))
