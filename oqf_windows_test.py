"""
oqf_windows_test.py
===================
Comparison of the OQF-based fan-beam FBP with the conventional FBP using standard
low-pass windows (Ram-Lak, Shepp-Logan, cosine, Hamming, Hann) on the HTC 2022 data.

The only output is a table (printed, and saved as CSV and LaTeX in results_htc2022/).

Requires oqf_htc2022_multi.py in the same folder. Pre-processing, zero-padding (280 channels),
back-projection, orientation and error measures are exactly those of oqf_htc2022_multi.py.

Windowed filters: frequency response of the discrete Ram-Lak kernel multiplied by W(nu),
|nu| <= A = 1/(2d):
    Ram-Lak      W = 1
    Shepp-Logan  W = sinc(nu d)                 (0.637 at Nyquist)
    cosine       W = cos(pi nu d)               (0     at Nyquist)
    Hamming      W = 0.54 + 0.46 cos(2 pi nu d) (0.08  at Nyquist)
    Hann         W = 0.5  + 0.5  cos(2 pi nu d) (0     at Nyquist)
    sinc^2       W = sinc^2(nu d)               (0.405 at Nyquist)  -- check: must be close to OQF
"""

import os
import csv
import numpy as np

import oqf_htc2022_multi as M

M.DETECTOR_PAD = 280          # as in the manuscript
M.INCLUDE_TRAPZ_CONTROL = False

WINDOWS = [
    ('Ram-Lak',            lambda x: np.ones_like(x)),
    ('Shepp-Logan',        lambda x: np.sinc(x)),
    ('cosine',             lambda x: np.cos(np.pi * x)),
    ('Hamming',            lambda x: 0.54 + 0.46 * np.cos(2 * np.pi * x)),
    ('Hann',               lambda x: 0.5 + 0.5 * np.cos(2 * np.pi * x)),
    ('sinc^2 (check)',     lambda x: np.sinc(x) ** 2),
]   # x = nu * d, |x| <= 1/2


def windowed_fbp(obj, flip):
    """Conventional FBP with windows; same pre-processing and padding as M.reconstruct_all."""
    sino = obj['sino'][:, ::-1] if flip else obj['sino']
    betas, D, d = obj['betas'], obj['D'], obj['eff']
    n_ang, n_det = sino.shape
    s = (np.arange(n_det) - (n_det - 1) / 2.0) * d
    grid = (np.arange(M.IMG_SIZE) - (M.IMG_SIZE - 1) / 2.0) * d
    X, Y = np.meshgrid(grid, grid)
    air = 0.5 * (sino[:, :M.AIR_CHANNELS].mean() + sino[:, -M.AIR_CHANNELS:].mean())
    ws = np.clip(sino - air, 0.0, None) * (D / np.sqrt(D ** 2 + s ** 2))[None, :]
    ws = np.pad(ws, ((0, 0), (M.DETECTOR_PAD, M.DETECTOR_PAD)))
    n_det = ws.shape[1]
    s = (np.arange(n_det) - (n_det - 1) / 2.0) * d
    w_beta = np.full(n_ang, 2 * np.pi / (n_ang - 1))

    n_fft = 1 << int(np.ceil(np.log2(2 * n_det)))        # no interperiod interference
    n = np.arange(n_fft)
    n = np.where(n < n_fft // 2, n, n - n_fft)
    h = np.zeros(n_fft)
    h[n == 0] = 1.0 / (4.0 * d * d)
    odd = n % 2 != 0
    h[odd] = -1.0 / (np.pi ** 2 * (n[odd] * d) ** 2)
    H = np.real(np.fft.fft(h))                            # response of the Ram-Lak kernel
    x = np.fft.fftfreq(n_fft)                             # nu * d
    P = np.fft.fft(ws, n=n_fft, axis=1)
    recs = {}
    for label, win in WINDOWS:
        q = np.real(np.fft.ifft(P * (H * win(x))[None, :], axis=1))[:, :n_det] * d
        recs[label] = M.backproject(q, betas, w_beta, s, D, X, Y)
    return recs


def main():
    rows = []
    for name in M.OBJECTS:
        try:
            obj = M.load_object(name)
        except FileNotFoundError as e:
            print(f'{name}: skipped ({e})')
            continue
        air = 0.5 * (obj['sino'][:, :M.AIR_CHANNELS].mean() + obj['sino'][:, -M.AIR_CHANNELS:].mean())
        clean = np.clip(obj['sino'] - air, 0.0, None)
        mu_0 = np.mean(clean.sum(axis=1) * obj['eff']) / (obj['seg'].sum() * obj['eff'] ** 2)
        ref = obj['seg'] * mu_0

        corr = {}
        for fl in (False, True):
            r, _, _ = M.reconstruct_all(obj, flip=fl, only_fbp=True)
            k, sc = M.best_orientation(r['FBP (Ram-Lak)'], ref)
            corr[fl] = sc[k]
        flip = corr[True] > corr[False]

        base, _, _ = M.reconstruct_all(obj, flip=flip)            # Ram-Lak (reference code) and OQF
        key, _ = M.best_orientation(base['FBP (Ram-Lak)'], ref)
        recs = windowed_fbp(obj, flip)
        dev = np.abs(recs['Ram-Lak'] - base['FBP (Ram-Lak)']).max() / mu_0
        recs['OQF (proposed)'] = base['OQF-FBP (proposed)']
        mse_rl = None
        for label in ['Ram-Lak', 'Shepp-Logan', 'OQF (proposed)', 'sinc^2 (check)', 'cosine', 'Hamming', 'Hann']:
            mt = M.evaluate(M.TRANSFORMS[key](recs[label]), ref, obj['seg'], mu_0)
            if label == 'Ram-Lak':
                mse_rl = mt['MSE']
            rows.append(dict(object=name, method=label, MSE=mt['MSE'], dMSE=100 * (mt['MSE'] / mse_rl - 1),
                             MSE_edge=mt['MSE_edge'], MSE_rest=mt['MSE_rest'], noise=mt['noise_std'],
                             Dice=mt['Dice'], misclassified=mt['misclassified']))
        print(f'{name}: done (check: windowed Ram-Lak vs reference code, max difference = {dev:.1e} mu_0)')

    # ---------------- table ----------------
    print('\n' + '=' * 104)
    print(f'{"phantom":11s} {"filter":16s} {"MSE e-5":>8s} {"dMSE %":>8s} {"edge e-5":>9s} {"rest e-5":>9s} '
          f'{"noise e-3":>10s} {"Dice %":>8s} {"miscl.":>7s}')
    print('-' * 104)
    last = None
    for r in rows:
        if last is not None and r['object'] != last:
            print('-' * 104)
        last = r['object']
        print(f'{r["object"]:11s} {r["method"]:16s} {r["MSE"] * 1e5:8.3f} {r["dMSE"]:+8.2f} {r["MSE_edge"] * 1e5:9.3f} '
              f'{r["MSE_rest"] * 1e5:9.3f} {r["noise"] * 1e3:10.2f} {r["Dice"]:8.3f} {r["misclassified"]:7d}')
    print('=' * 104)

    os.makedirs(M.OUT_DIR, exist_ok=True)
    with open(os.path.join(M.OUT_DIR, 'windows_htc2022.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(M.OUT_DIR, 'table_windows_htc2022.tex'), 'w') as f:
        f.write('\\begin{tabular}{llccccc}\n\\toprule\n'
                'Phantom & Filter & MSE ($10^{-5}$) & $\\Delta$MSE (\\%) & $\\mathrm{MSE}_{\\mathrm{edge}}$ & '
                '$\\mathrm{MSE}_{\\mathrm{rest}}$ & Noise std ($10^{-3}$) \\\\\n\\midrule\n')
        last = None
        for r in rows:
            if r['method'].endswith('(check)'):
                continue
            if last is not None and r['object'] != last:
                f.write('\\midrule\n')
            first = r['object'].replace('_', ' ') if r['object'] != last else ''
            last = r['object']
            f.write(f'{first} & {r["method"]} & {r["MSE"] * 1e5:.3f} & ${r["dMSE"]:+.2f}$ & {r["MSE_edge"] * 1e5:.3f} & '
                    f'{r["MSE_rest"] * 1e5:.3f} & {r["noise"] * 1e3:.2f} \\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')
    print(f'Saved: {M.OUT_DIR}/windows_htc2022.csv, {M.OUT_DIR}/table_windows_htc2022.tex')


if __name__ == '__main__':
    main()
