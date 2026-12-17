"""Sensitivity analyses added in response to review: drift-floor dependence,
phase-scramble control, and uncertainty on the section 6.3 means.
Designs and exclusions: model_calc/designs.py."""
import sys, os, json
import numpy as np
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiment_program'))
sys.path.insert(0, os.path.join(ROOT, 'model_calc'))
os.chdir(ROOT)  # image paths below are relative to the project root
import core.vibrocsf as vc
from core.vibrocsf import luminance, survival_map, analyse_patch, window_px, RHO_CAP
from designs import DESIGNS as _D, REFERENCE, path_of, mask_grid

PPD, V = 60.0, 5.0
DESIGNS = [(t, p) for t, _, _, p in _D]
FLOORS = [0.05, 0.10, 0.15, 0.20, 0.30]
out = {}

def L_of(p): return luminance(np.asarray(Image.open(p).convert('RGB')))

def set_floor(f):
    vc.V_DRIFT = f
    vc._grid_cache.clear()

def dmap(L, tag, stride=None):
    mv = survival_map(L, PPD, V, 'v', 2.0, 1.0, RHO_CAP, stride=stride)
    mh = survival_map(L, PPD, V, 'h', 2.0, 1.0, RHO_CAP, stride=stride)
    sv = mask_grid(mv['surv'], tag, mv['N'], mv['stride'])
    sh = mask_grid(mh['surv'], tag, mv['N'], mv['stride'])
    d = (sh - sv) * 100.0
    return d[np.isfinite(d)], sv[np.isfinite(sv)] * 100

# ---- 1. crossover frequency: moving threshold = static (floor) threshold ----
def crossover(v, floor):
    rho = np.linspace(0.05, 12.0, 200000)
    d = vc.kelly_S(rho, np.full_like(rho, v)) - vc.kelly_S(rho, np.full_like(rho, floor))
    s = np.sign(d)
    idx = np.where(np.diff(s) != 0)[0]
    return [float(rho[i]) for i in idx]

cross = {}
for f in FLOORS:
    set_floor(f)
    cross[f] = {v: crossover(v, f) for v in (1, 5, 20)}
    print('floor %.2f  crossovers %s' % (f, cross[f]), flush=True)
out['crossover'] = {str(k): {str(a): b for a, b in v.items()} for k, v in cross.items()}

# ---- 2. surviving fraction of the reference design vs drift floor ----
LA = L_of(path_of(REFERENCE))
surv_by_floor = {}
for f in FLOORS:
    set_floor(f)
    fin, sv = dmap(LA, REFERENCE)
    surv_by_floor[f] = dict(surv_v=float(sv.mean()), dmean=float(fin.mean()),
                            gt10=float(100*(np.abs(fin) > 10).mean()))
    print('floor %.2f  %s: surviving(vert) %.1f%%  dir mean %+.1f  >10pp %.1f%%'
          % (f, REFERENCE, sv.mean(), fin.mean(), surv_by_floor[f]['gt10']), flush=True)
out['reference'] = REFERENCE
out['floor_ref'] = {str(k): v for k, v in surv_by_floor.items()}
set_floor(0.15)

# ---- 3. phase scramble control ----
def phase_scramble(L, seed=0):
    rng = np.random.default_rng(seed)
    F = np.fft.fft2(L)
    ph = rng.uniform(-np.pi, np.pi, F.shape)
    # the conjugate partner of index k is -k mod N, i.e. the flip rolled by one;
    # a bare [::-1, ::-1] pairs k with N-1-k, leaves the output complex and
    # randomises the DC phase, so the mean luminance drifts (and can go < 0)
    ph_neg = np.roll(ph[::-1, ::-1], 1, axis=(0, 1))
    ph = (ph - ph_neg) / 2.0                  # odd-symmetric -> real output
    ph[0, 0] = 0.0                            # keep the mean luminance
    G = np.abs(F) * np.exp(1j * ph)
    g = np.real(np.fft.ifft2(G))
    return np.clip(g, 1e-6, None)

ps = {}
for k, (tag, path) in enumerate(DESIGNS):
    L = L_of(path)
    Ls = phase_scramble(L, seed=k)
    row = {}
    for nm, X in (('orig', L), ('scram', Ls)):
        fin, sv = dmap(X, tag)
        row[nm] = dict(surv=float(sv.mean()), dmean=float(fin.mean()),
                       gt10=float(100*(np.abs(fin) > 10).mean()))
    ps[tag] = row
    print('%s  surviving  orig %.1f  scram %.1f   dir mean  orig %+.1f  scram %+.1f'
          '   >10pp orig %.1f  scram %.1f'
          % (tag, row['orig']['surv'], row['scram']['surv'],
             row['orig']['dmean'], row['scram']['dmean'],
             row['orig']['gt10'], row['scram']['gt10']), flush=True)
out['scramble'] = ps

# ---- 4. uncertainty on the 6.3 means, independent (non-overlapping) patches ----
unc = {}
for tag, path in DESIGNS:
    L = L_of(path)
    N = window_px(2.0, PPD)
    fin, _ = dmap(L, tag, stride=N)
    n = fin.size
    se = fin.std(ddof=1) / np.sqrt(n)
    unc[tag] = dict(n=int(n), mean=float(fin.mean()), sd=float(fin.std(ddof=1)),
                    se=float(se), lo=float(fin.mean()-1.96*se), hi=float(fin.mean()+1.96*se))
    print('%s  independent patches n=%d  mean %+.1f  95%% CI %+.1f .. %+.1f'
          % (tag, n, fin.mean(), unc[tag]['lo'], unc[tag]['hi']), flush=True)
out['uncertainty'] = unc

json.dump(out, open('model_calc/sens.json', 'w'), indent=1)
print('\nwrote model_calc/sens.json')
