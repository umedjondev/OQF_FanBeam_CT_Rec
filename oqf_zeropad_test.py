"""
oqf_zeropad_test.py
===================
Technical test (not for the paper): effect of zero-padding of the projections
(Kak & Slaney, Sec. 3.3, eq. (68)) on the conventional FBP and on the OQF-based FBP,
for the real HTC 2022 data.

Experiments
  E1  full (untruncated) data:
        RL-circ      Ram-Lak via FFT, circular convolution, NO padding  (interperiod interference)
        RL-pad       Ram-Lak via FFT, projections zero-padded to 2^k >= 2K-1 (Kak & Slaney (68))
        OQF          OQF filtration, no padding
        OQF-pad      OQF filtration, PAD zeros on both sides of each projection
  E2  frequency step tau = 1/(NU_OVERSAMPLE * L) of the inverse transform (OQF):
        in the OQF model this plays the role of the zero-padding (period 1/tau of the
        inverse transform); NU_OVERSAMPLE = 2, 4, 8, 16, 32
  E3  truncated data (object wider than the fan): central TRUNC_KEEP channels kept
        OQF / RL with zero-padding  vs  OQF / RL with smooth (cosine) extrapolation

Requires oqf_htc2022_multi.py in the same folder (functions are imported from it).
"""

import time
import numpy as np
from scipy.signal import fftconvolve

import oqf_htc2022_multi as M

OBJECTS = ['solid_disc', 'tc']   # any of 'solid_disc', 'ta', 'tb', 'tc', 'td'
PAD = 280                        # zeros on each side for OQF-pad (K = 560 -> 1120 channels)
NU_SWEEP = [2, 4, 8, 16, 32]
TRUNC_KEEP = 440                 # E3: channels kept (object needs about 475)
TAPER = 280                      # E3: number of channels added on each side


# ------------------------------------------------------------------
# filtration variants; input: weighted, pre-processed sinogram ws (J+1, K+1)
# ------------------------------------------------------------------
def ramlak_samples(n, d):
    h = np.zeros(n.size)
    h[n == 0] = 1.0 / (4.0 * d * d)
    odd = n % 2 != 0
    h[odd] = -1.0 / (np.pi ** 2 * (n[odd] * d) ** 2)
    return h


def filt_ramlak_fft(ws, d, n_fft):
    """Kak & Slaney (68): Q = d * IFFT{FFT(P with ZP) * FFT(h with ZP)}; circular of length n_fft."""
    K1 = ws.shape[1]
    n = np.arange(n_fft)
    n = np.where(n < n_fft // 2, n, n - n_fft)          # circular index of h
    h = ramlak_samples(n, d)
    P = np.fft.fft(ws, n=n_fft, axis=1)                 # n_fft > K1 means zero-padding
    q = np.real(np.fft.ifft(P * np.fft.fft(h)[None, :], axis=1)) * d
    return q[:, :K1]


def filt_oqf(ws, s, d, nu_oversample, rule=M.get_optimal_coefficients, L_ref=None):
    """OQF filtration (eqs. (15)-(17) of the paper). L_ref fixes tau independently of padding."""
    A = 1.0 / (2.0 * d)
    L = (s[-1] - s[0]) if L_ref is None else L_ref
    Mn = 2 * int(np.ceil(nu_oversample * L * A))
    nu = np.linspace(-A, A, Mn + 1)
    C_s = rule(s[0], s[-1], s.size - 1, -nu)
    C_nu = rule(-A, A, Mn, s)
    return np.real(((ws @ C_s.T) * np.abs(nu)[None, :]) @ C_nu.T)


def pad_rows(ws, P, mode='zero'):
    """Extend each projection by P channels on both sides.
    'zero'   : zeros (Kak & Slaney);
    'linear' : continue each edge with its local slope (from the last 10 channels) down to zero,
               then zeros -- a simple extrapolation for truncated projections."""
    if mode == 'zero':
        return np.pad(ws, ((0, 0), (P, P)))
    k = np.arange(1, P + 1)[None, :]
    def ext(edge, inner):                       # edge value and value 10 channels inside
        slope = np.maximum((inner - edge) / 10.0, 1e-12)      # decrease per channel towards the outside
        return np.clip(edge - slope * k, 0.0, None)
    right = ext(ws[:, -1:], ws[:, -11:-10])
    left = ext(ws[:, :1], ws[:, 10:11])[:, ::-1]
    return np.hstack([left, ws, right])


# ------------------------------------------------------------------
def prepare(obj, flip=True):
    sino = obj['sino'][:, ::-1] if flip else obj['sino']
    K1 = sino.shape[1]
    d, D = obj['eff'], obj['D']
    s = (np.arange(K1) - (K1 - 1) / 2.0) * d
    air = 0.5 * (sino[:, :M.AIR_CHANNELS].mean() + sino[:, -M.AIR_CHANNELS:].mean())
    clean = np.clip(sino - air, 0.0, None)
    ws = clean * (D / np.sqrt(D ** 2 + s ** 2))[None, :]
    return ws, s, clean


def run_object(name):
    obj = M.load_object(name)
    n_ang, K1 = obj['sino'].shape
    d, D, betas = obj['eff'], obj['D'], obj['betas']
    grid = (np.arange(M.IMG_SIZE) - (M.IMG_SIZE - 1) / 2.0) * d
    X, Y = np.meshgrid(grid, grid)
    ws, s, clean = prepare(obj, flip=False)
    mu_0 = np.mean(clean.sum(axis=1) * d) / (obj['seg'].sum() * d * d)
    ref = obj['seg'] * mu_0
    # detector sign convention, chosen as in oqf_htc2022_multi.py (True for all HTC 2022 phantoms)
    corr = {}
    for fl in (False, True):
        wsf, sf, _ = prepare(obj, flip=fl)
        r = M.backproject(fftconvolve(wsf * d, ramlak_samples(np.arange(-K1, K1 + 1), d)[None, :], mode='same', axes=1),
                          betas, np.full(n_ang, 2 * np.pi / (n_ang - 1)), sf, D, X, Y)
        k, sc = M.best_orientation(r, ref)
        corr[fl] = sc[k]
    ws, s, clean = prepare(obj, flip=corr[True] > corr[False])
    print(f'   detector flip: {corr[True] > corr[False]}')
    w_beta = M.get_optimal_coefficients(0.0, 2 * np.pi, n_ang - 1)
    w_unif = np.full(n_ang, 2 * np.pi / (n_ang - 1))
    key = None
    R = np.hypot(X, Y)
    s_max = (K1 - 1) / 2.0 * d
    in_fov = R <= s_max * D / np.hypot(D, s_max)       # circle seen by all views

    def finish(label, q, s_grid, wb, t_filt):
        nonlocal key
        t0 = time.perf_counter()
        rec = M.backproject(q, betas, wb, s_grid, D, X, Y)
        t_bp = time.perf_counter() - t0
        if key is None:
            key, _ = M.best_orientation(rec, ref)
        rec = M.TRANSFORMS[key](rec)
        mt = M.evaluate(rec, ref, obj['seg'], mu_0)
        e2 = (rec - ref) ** 2
        print(f'   {label:36s} MSE = {mt["MSE"]:.4e} = {e2[in_fov].sum() / e2.size:.3e} (inside FOV) '
              f'+ {e2[~in_fov].sum() / e2.size:.3e} (outside)  PSNR = {mt["PSNR"]:6.2f}  Dice = {mt["Dice"]:6.3f}  '
              f'mean(r<20) = {rec[R < 20].mean():.5f}  filtration = {t_filt:5.2f} s')
        return rec

    print(f'\n=== {name} ===   (K+1 = {K1}, orientation chosen on the first reconstruction)')
    print(' E1: full data')
    n_lin = 2 * K1 - 1
    n_pow2 = 1 << int(np.ceil(np.log2(n_lin)))
    t0 = time.perf_counter(); q = filt_ramlak_fft(ws, d, n_pow2); t = time.perf_counter() - t0
    rec_rl = finish(f'RL-pad (FFT, {n_pow2} pts)', q, s, w_unif, t)
    t0 = time.perf_counter(); q = filt_ramlak_fft(ws, d, K1); t = time.perf_counter() - t0
    finish(f'RL-circ (FFT, {K1} pts, no padding)', q, s, w_unif, t)
    q_ref = fftconvolve(ws * d, ramlak_samples(np.arange(-K1, K1 + 1), d)[None, :], mode='same', axes=1)
    print(f'   (check: RL-pad equals the linear convolution, max |dq| / max |q| = '
          f'{np.abs(filt_ramlak_fft(ws, d, n_pow2) - q_ref).max() / np.abs(q_ref).max():.1e})')
    s_pad = (np.arange(K1 + 2 * PAD) - (K1 + 2 * PAD - 1) / 2.0) * d
    wpad = pad_rows(ws, PAD)
    t0 = time.perf_counter()
    q = fftconvolve(wpad * d, ramlak_samples(np.arange(-wpad.shape[1], wpad.shape[1] + 1), d)[None, :],
                    mode='same', axes=1)
    t = time.perf_counter() - t0
    finish(f'RL, Q on extended detector (+{PAD})', q, s_pad, w_unif, t)

    L0 = s[-1] - s[0]
    t0 = time.perf_counter(); q = filt_oqf(ws, s, d, 16); t = time.perf_counter() - t0
    rec_oqf = finish('OQF (no padding)', q, s, w_beta, t)
    t0 = time.perf_counter(); q = filt_oqf(wpad, s_pad, d, 16, L_ref=L0); t = time.perf_counter() - t0
    rec_oqf_pad = finish(f'OQF, Q on extended detector (+{PAD})', q, s_pad, w_beta, t)
    print(f'   inside FOV: max |OQF-pad - OQF| / mu_0 = {np.abs(rec_oqf_pad - rec_oqf)[in_fov].max() / mu_0:.1e}, '
          f'edge values p(s_0), p(s_K): {ws[:, 0].mean():.1e}, {ws[:, -1].mean():.1e}')

    print(' E2: frequency step of the inverse transform, tau = 1/(n L)')
    for ov in NU_SWEEP:
        t0 = time.perf_counter(); q = filt_oqf(ws, s, d, ov); t = time.perf_counter() - t0
        finish(f'OQF, n = {ov:2d}', q, s, w_beta, t)

    print(f' E3: truncated data ({TRUNC_KEEP} of {K1} channels kept)')
    c0 = (K1 - TRUNC_KEEP) // 2
    wt, st = ws[:, c0:c0 + TRUNC_KEEP], s[c0:c0 + TRUNC_KEEP]
    fov = (st[-1] * D / np.sqrt(D ** 2 + st[-1] ** 2))      # radius of the circle seen by all views
    inside = X ** 2 + Y ** 2 <= (0.95 * fov) ** 2
    for mode in ['zero', 'linear']:
        wp = pad_rows(wt, TAPER, mode)
        sp = (np.arange(wp.shape[1]) - (wp.shape[1] - 1) / 2.0) * d
        for label, q in [('RL', fftconvolve(wp * d, ramlak_samples(np.arange(-wp.shape[1], wp.shape[1] + 1), d)[None, :],
                                            mode='same', axes=1)),
                         ('OQF', filt_oqf(wp, sp, d, 16, L_ref=L0))]:
            wb = w_unif if label == 'RL' else w_beta
            rec = M.TRANSFORMS[key](M.backproject(q, betas, wb, sp, D, X, Y))
            mse_in = np.mean((rec - ref)[inside] ** 2)
            print(f'   {label:4s} {mode:6s} padding: MSE inside FOV (r < {0.95 * fov:.1f} mm) = {mse_in:.4e}, '
                  f'mean value inside = {rec[inside & (obj["seg"] > 0)].mean():.4f} (full data: '
                  f'{(rec_rl if label == "RL" else rec_oqf)[inside & (obj["seg"] > 0)].mean():.4f})')


if __name__ == '__main__':
    for name in OBJECTS:
        run_object(name)
