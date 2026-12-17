"""The vibroCSF pipeline in Python — draft_paper1.md section 3.

Canonical implementation. simulator/js/analysis.js is the same computation in
JavaScript and the two are cross-checked by tools/crosscheck_js.py.

Conventions are those stated in 3.4:
  - F is the unnormalised DFT of (L - Lbar) * W, Lbar the patch mean
  - C = 2|F| / (N^2 * Lbar * wbar)          wbar = coherent gain G of 3.1 (0.553)
  - E = |F|^2, DC excluded, no zero padding, full N x N plane
  - windows are laid on a half-window grid (see survival_map)
"""

import numpy as np

V_DRIFT = 0.15
RHO_CAP = 10.0

# A patch of uniform luminance leaves rounding noise rather than exactly zero
# in-band energy, and whether that noise lands on 0.0 depends on the FFT build.
# EMPTY is that test made reproducible: in-band energy below this fraction of
# (N^2 * Lbar)^2 is no content. Across the nine screens the empty patches reach
# 1.5e-33 at most and the smallest real one sits at 2.1e-09, so the cut is not
# a close call.
EMPTY = 1e-20

BANDS = [
    (2.67, 10.0, 0.75, "body text, line icons"),
    (1.33, 2.67, 1.50, "interface labels"),
    (0.67, 1.33, 3.00, "headings"),
    (0.33, 0.67, 6.00, "colour fields, background"),
]


# --------------------------------------------------------------------------
def kelly_S(rho, v):
    v = np.maximum(v, V_DRIFT)
    k = 6.1 + 7.3 * np.abs(np.log10(v / 3.0)) ** 3
    return k * v * (2 * np.pi * rho) ** 2 * np.exp(
        -4 * np.pi * rho * (v + 2) / 45.9)


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def luminance(img_rgb):
    """sRGB uint8 HxWx3 -> linear relative luminance."""
    lin = srgb_to_linear(img_rgb)
    return (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2])


def pow2_near(n):
    p = 1
    while p * 2 <= n:
        p *= 2
    return p if (n - p) < (p * 2 - n) else p * 2


_win_cache = {}

# Rim of the analysis window, as a fraction of the half-width: flat in the
# middle, raised cosine over the outer WINDOW_RIM. This is a Tukey window.
#
# It replaced a Hann on 2026-11-12. A window is here to stop the FFT reading
# the patch edge as a real discontinuity, and any taper does that; what makes
# this one different is that the SAME window is also the aperture the observer
# looks through, so its shape is a stimulus and not only an estimator. Under a
# Hann only the exact centre is at full contrast, so the coherent-gain
# correction below has to multiply every amplitude by 4.07 to recover "the
# amplitude if the component filled the window" - and the observer never sees
# that amplitude anywhere but one point. Across the patch pool that one factor
# moved surviving energy by 19 pp on average and 86 pp at worst. A flat middle
# cuts the correction to 1.81x and the gap to 7 pp, and it leaks LESS, not
# more (worst case 5.5 % against 8.8 %), because a Hann tapers so hard that it
# narrows the usable window. It is also closer to how foveal sensitivity
# actually falls off, which a Hann is not - though that is a side benefit, not
# the reason.
WINDOW_RIM = 0.5


def analysis_window(N, rim=None):
    """The 2-D analysis window and its mean. Flat centre, cosine rim.

    Returns (w, wbar). wbar is the coherent gain used in 3.4; dividing by it
    recovers the amplitude a component would have if it filled the window.
    """
    rim = WINDOW_RIM if rim is None else rim
    key = (N, round(float(rim), 6))
    if key not in _win_cache:
        x = np.abs(np.linspace(-1.0, 1.0, N))
        w1 = np.ones(N)
        m = x > 1.0 - rim
        w1[m] = 0.5 * (1 + np.cos(np.pi * (x[m] - (1.0 - rim)) / rim))
        w = np.outer(w1, w1)
        _win_cache[key] = (w, float(w.mean()))
    return _win_cache[key]


_grid_cache = {}


def window_grid(N, ppd, v, axis):
    """Fixed per-window grids: rho and the threshold contrast at each bin."""
    key = (N, round(ppd, 6), round(v, 6), axis)
    if key not in _grid_cache:
        f = np.fft.fftfreq(N, d=1.0) * ppd            # cycles/deg
        fy, fx = np.meshgrid(f, f, indexing="ij")
        rho = np.hypot(fx, fy)
        rho[0, 0] = 1e-9
        par = np.abs(fx) if axis == "h" else np.abs(fy)
        v_eff = v * par / rho                          # 3.2  v_eff = v|cos t|
        thr = 1.0 / kelly_S(rho, v_eff)                # 3.3 clamp inside kelly_S
        _grid_cache[key] = (rho, thr)
    return _grid_cache[key]


def window_px(win_deg, ppd, snap=False):
    """Analysis window in pixels.

    numpy's FFT takes any length, so the exact window round(W * ppd) is used
    here. simulator/js/analysis.js snaps to a power of two because its FFT is
    radix-2; the two agree exactly whenever the exact window already is one.
    """
    N = int(round(win_deg * ppd))
    if snap:
        N = pow2_near(N)
    return max(8, N)


def analyse_patch(L, oy, ox, N, ppd, v, axis, lo, hi, cap=RHO_CAP):
    """One N x N patch. Returns None when it carries no in-band content."""
    rho, thr = window_grid(N, ppd, v, axis)
    w, wbar = analysis_window(N)
    patch = L[oy:oy + N, ox:ox + N]
    mean = float(patch.mean())
    if mean < 1e-6:
        mean = 1e-6
    F = np.fft.fft2((patch - mean) * w)
    mag = np.abs(F)
    C = 2.0 * mag / (N * N * mean * wbar)              # 3.4 with coherent gain
    V = C / thr
    sel = (rho >= lo) & (rho < hi) & (rho <= cap)
    sel[0, 0] = False                                  # DC excluded
    E = (mag * mag)[sel]
    if E.size == 0 or E.sum() <= EMPTY * (N * N * mean) ** 2:
        return None
    Vs = V[sel]
    den = E.sum()
    return {
        "survival": float(E[Vs >= 1].sum() / den),
        "V_rep": float(np.exp((E * np.log(np.maximum(Vs, 1e-300))).sum() / den)),
        "mean_rho": float((E * rho[sel]).sum() / den),
        "energy": float(den),
    }


# --------------------------------------------------------------------------
def survival_map(L, ppd, v, axis, win_deg=2.0, lo=1.0, hi=RHO_CAP, stride=None,
                 snap=False):
    """Patch grid of surviving fraction. Returns (grid dict, N, stride)."""
    H, W = L.shape
    N = window_px(win_deg, ppd, snap)
    stride = stride or max(1, N // 2)
    rows = (H - N) // stride + 1
    cols = (W - N) // stride + 1
    surv = np.full((rows, cols), np.nan)
    vrep = np.full((rows, cols), np.nan)
    mrho = np.full((rows, cols), np.nan)
    ener = np.zeros((rows, cols))
    for j in range(rows):
        for i in range(cols):
            r = analyse_patch(L, j * stride, i * stride, N, ppd, v, axis, lo, hi)
            if r:
                surv[j, i] = r["survival"]
                vrep[j, i] = r["V_rep"]
                mrho[j, i] = r["mean_rho"]
                ener[j, i] = r["energy"]
    return {"surv": surv, "V_rep": vrep, "mean_rho": mrho, "energy": ener,
            "N": N, "stride": stride, "rows": rows, "cols": cols}


def direction_map(L, ppd, v=5.0, win_deg=2.0, lo=1.0, hi=RHO_CAP, stride=None,
                  snap=False):
    """4.3 direction sensitivity.

    score = surviving energy under HORIZONTAL motion
          - surviving energy under VERTICAL motion,   in percentage points.

    Positive: the patch survives horizontal motion better, and is therefore
    the more vulnerable to VERTICAL motion. This is the sign convention of
    Table 5 and of the Block A manifest.
    """
    mh = survival_map(L, ppd, v, "h", win_deg, lo, hi, stride, snap)
    mv = survival_map(L, ppd, v, "v", win_deg, lo, hi, stride, snap)
    score = (mh["surv"] - mv["surv"]) * 100.0
    return {"score": score, "h": mh, "v": mv,
            "N": mh["N"], "stride": mh["stride"],
            "rows": mh["rows"], "cols": mh["cols"]}


def band_profile(L, ppd, v, axis):
    """3.5 band profile: each band at the smallest window that resolves it."""
    H, W = L.shape
    out = []
    for lo, hi, win, label in BANDS:
        N = window_px(win, ppd)
        if N > H or N > W:
            out.append({"lo": lo, "hi": hi, "label": label, "N": N, "ok": False})
            continue
        stride = max(1, N // 2)
        num = den = 0.0
        n = 0
        for oy in range(0, H - N + 1, stride):
            for ox in range(0, W - N + 1, stride):
                r = analyse_patch(L, oy, ox, N, ppd, v, axis, lo, hi)
                if not r:
                    continue
                num += r["survival"] * r["energy"]
                den += r["energy"]
                n += 1
        out.append({"lo": lo, "hi": hi, "label": label, "N": N, "ok": den > 0,
                    "win_deg": N / ppd, "patches": n,
                    "survival": (num / den) if den else 0.0})
    return out


# --------------------------------------------------------------------------
def patch_covariates(L, oy, ox, N, ppd):
    """7.1 content covariates for one patch."""
    p = L[oy:oy + N, ox:ox + N]
    mean = float(p.mean())
    return {
        "mean_luminance": mean,
        "rms_contrast": float(p.std() / mean) if mean > 0 else 0.0,
        "subtense_deg": N / ppd,
    }
