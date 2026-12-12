"""
oqf_htc2022_multi.py
====================
Fan-beam CT reconstruction of several real objects of the Helsinki Tomography
Challenge 2022 (HTC2022) dataset:
    (1) conventional FBP with the Ram-Lak kernel,
    (2) the proposed FBP with the optimal quadrature formula of
        Hayotov, Jeon, Lee, JCAM 372 (2020) 112713, Theorem 4 (OQF),
    (3) control: the same Fourier-domain FBP with trapezoidal weights
        (isolates the effect of the optimal coefficients).
The reconstructions are compared with the segmented FBP reference by
MSE, PSNR and Dice. Results: CSV table, LaTeX table and one figure per object.

Files expected in DATA_DIR for each object <name>:
    htc2022_<name>_full.npz   (keys: sinogram, angles_deg, source_origin_mm,
                               source_detector_mm, detector_pitch_mm)
 or htc2022_<name>_full.mat   (original HTC2022 file, struct CtDataFull)
and htc2022_<name>_full_recon_fbp_seg.mat   (segmentation, 512 x 512)
"""

import os
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.io import loadmat
from scipy.signal import fftconvolve
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter

# ==========================================
# 0. SETTINGS
# ==========================================
DATA_DIR = '.'
OBJECTS = ['solid_disc', 'ta', 'tb', 'tc', 'td']   # HTC2022 teaching phantoms
IMG_SIZE = 512
AIR_CHANNELS = 20            # boundary detector channels used for the air offset
NU_OVERSAMPLE = 16           # frequency step tau = 1 / (NU_OVERSAMPLE * L); 4 is too coarse
                             # (about 2% global loss of the Fourier-domain variants)
DETECTOR_PAD = 280             # zero channels added on each side; Q is computed on the extended
                             # detector so that image corners outside the FOV are back-projected
                             # completely (0 = as in the current manuscript; 280 = recommended)
EDGE_BAND_PX = 2             # half-width of the boundary band for the MSE decomposition
INCLUDE_TRAPZ_CONTROL = True # method (3): Fourier-domain FBP with trapezoidal weights
CHECK_ORIENTATION = True     # match image orientation to the reference (8 flips/rotations)
DETECTOR_FLIP = 'auto'       # 'auto' | True | False: reverse the detector axis s -> -s
                             # (sign convention of the data; a wrong sign gives doubled holes)
PROFILE_Y_MM = {}            # profile line per object, e.g. {'ta': 8.0}; default y = 0
OUT_DIR = 'results_htc2022'
os.makedirs(OUT_DIR, exist_ok=True)


# ==========================================
# 1. OPTIMAL QUADRATURE COEFFICIENTS (Theorem 4, L2^(1)[a,b])
#    int_a^b exp(2 pi i omega x) phi(x) dx ~= sum_beta C_beta phi(a + h beta)
# ==========================================
def get_optimal_coefficients(a, b, N, omega=0.0):
    h = (b - a) / N
    om = np.atleast_1d(np.asarray(omega, dtype=np.float64))
    z = 2.0 * np.pi * om * h
    small = np.abs(z) < 1e-3
    zs = np.where(small, 1.0, z)
    end0 = (1.0 + 1j * zs - np.exp(1j * zs)) / zs ** 2
    endN = (1.0 - 1j * zs - np.exp(-1j * zs)) / zs ** 2
    mid = 2.0 * (1.0 - np.cos(zs)) / zs ** 2
    zt = z[small]
    end0[small] = 0.5 + 1j * zt / 6.0 - zt ** 2 / 24.0
    endN[small] = 0.5 - 1j * zt / 6.0 - zt ** 2 / 24.0
    mid[small] = 1.0 - zt ** 2 / 12.0
    nodes = a + h * np.arange(N + 1)
    phase = np.exp(2j * np.pi * om[:, None] * nodes[None, :])
    C = h * phase * mid[:, None]
    C[:, 0] = h * end0 * phase[:, 0]
    C[:, -1] = h * endN * phase[:, -1]
    if np.ndim(omega) == 0:
        C = C[0]
        if omega == 0:
            C = C.real
    return C


def get_trapezoidal_coefficients(a, b, N, omega):
    """Same interface; plain trapezoidal rule for the integrand exp(2 pi i omega x) phi(x)."""
    h = (b - a) / N
    om = np.atleast_1d(np.asarray(omega, dtype=np.float64))
    nodes = a + h * np.arange(N + 1)
    w = np.full(N + 1, h)
    w[0] = w[-1] = h / 2
    return w[None, :] * np.exp(2j * np.pi * om[:, None] * nodes[None, :])


# ==========================================
# 2. DATA LOADING (.npz or original HTC2022 .mat)
# ==========================================
def _flatten_mat(obj, prefix=''):
    """Flatten a (possibly nested) MATLAB struct into {'a.b.c': value}."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.startswith('__'):
                continue
            out.update(_flatten_mat(v, f'{prefix}{k}.'))
    elif isinstance(obj, np.ndarray) and obj.dtype.names:            # scipy struct
        for k in obj.dtype.names:
            out.update(_flatten_mat(obj[k].squeeze()[()] if obj[k].size == 1 else obj[k], f'{prefix}{k}.'))
    elif isinstance(obj, np.ndarray) and obj.dtype == object and obj.size == 1:
        out.update(_flatten_mat(obj.item(), prefix))
    else:
        out[prefix[:-1]] = obj
    return out


def _read_mat(path):
    """MATLAB v5 via scipy, v7.3 (HDF5) via h5py. Returns a flat dict."""
    try:
        return _flatten_mat(loadmat(path, squeeze_me=True, struct_as_record=True))
    except NotImplementedError:                                       # v7.3 file
        import h5py
        flat = {}
        with h5py.File(path, 'r') as f:
            def visit(name, node):
                if isinstance(node, h5py.Dataset):
                    flat[name.replace('/', '.')] = np.array(node).T   # MATLAB is column-major
            f.visititems(visit)
        return flat


def _find(flat, *patterns, exclude=()):
    """First value whose lowercase key (last part) matches one of the patterns, in order."""
    keys = {k: k.split('.')[-1].lower() for k in flat}
    for p in patterns:
        for k, last in keys.items():
            if last == p and not any(e in last for e in exclude):
                return k, flat[k]
    for p in patterns:
        for k, last in keys.items():
            if p in last and not any(e in last for e in exclude):
                return k, flat[k]
    return None, None


def load_object(name):
    base = os.path.join(DATA_DIR, f'htc2022_{name}_full')
    if os.path.exists(base + '.npz'):
        z = np.load(base + '.npz')
        sino = z['sinogram'].astype(np.float64)
        angles = np.deg2rad(z['angles_deg'].astype(np.float64))
        D_so = float(z['source_origin_mm'])
        D_sd = float(z['source_detector_mm'])
        eff = float(z['detector_pitch_mm']) / (D_sd / D_so)
        src = base + '.npz'
    elif os.path.exists(base + '.mat'):
        flat = _read_mat(base + '.mat')
        ks, sino = _find(flat, 'sinogram')
        ka, angles_deg = _find(flat, 'angles', 'angle')
        kso, D_so = _find(flat, 'distancesourceorigin', 'sourceorigin')
        ksd, D_sd = _find(flat, 'distancesourcedetector', 'sourcedetector')
        kpe, eff = _find(flat, 'effectivepixelsizepost', 'effectivepixelsize')
        kpp, pitch = _find(flat, 'pixelsizepost', 'pixelsize', exclude=('effective',))
        if sino is None or angles_deg is None or D_so is None or D_sd is None or (eff is None and pitch is None):
            print('Keys found in', base + '.mat:')
            for k, v in flat.items():
                print(f'   {k}: {np.shape(v)}')
            raise KeyError('Geometry fields not recognised; send this key list to adapt the loader.')
        angles_deg = np.asarray(angles_deg, dtype=np.float64).ravel()
        angles = np.deg2rad(angles_deg)
        D_so, D_sd = float(np.squeeze(D_so)), float(np.squeeze(D_sd))
        eff = float(np.squeeze(eff)) if eff is not None else float(np.squeeze(pitch)) / (D_sd / D_so)
        sino = np.asarray(sino, dtype=np.float64)
        if sino.shape[0] != angles.size and sino.shape[1] == angles.size:
            sino = sino.T
        src = base + '.mat'
        print(f'   keys used: {ks}, {ka}, {kso}, {ksd}, {kpe or kpp}')
    else:
        raise FileNotFoundError(base + '.npz / .mat')

    seg_flat = _read_mat(os.path.join(DATA_DIR, f'htc2022_{name}_full_recon_fbp_seg.mat'))
    seg = next(np.asarray(v, dtype=np.float64) for v in seg_flat.values()
               if np.ndim(v) == 2 and min(np.shape(v)) > 1)
    if seg.max() > 1.0:
        seg /= seg.max()

    if abs((angles[-1] - angles[0]) - 2 * np.pi) > np.deg2rad(1.0):
        print(f'   WARNING: angular range {np.rad2deg(angles[-1] - angles[0]):.1f} deg is not a full circle.')
    if not (50.0 < eff * sino.shape[1] < 150.0):
        print(f'   WARNING: detector length {eff * sino.shape[1]:.1f} mm looks implausible; check pixel size.')
    return dict(name=name, src=src, sino=sino, betas=angles, D=D_so, eff=eff, seg=seg)


# ==========================================
# 3. RECONSTRUCTION
# ==========================================
def backproject(q, betas, w_beta, s_iso, D, X, Y):
    rec = np.zeros_like(X)
    for j, beta in enumerate(betas):
        U = D + X * np.sin(beta) + Y * np.cos(beta)
        sp = D * (X * np.cos(beta) - Y * np.sin(beta)) / U
        val = np.interp(sp.ravel(), s_iso, q[j], left=0.0, right=0.0)
        rec += w_beta[j] * 0.5 * (D / U) ** 2 * val.reshape(X.shape)
    return np.clip(rec, 0.0, None)


_G_CACHE = {}


def reconstruct_all(obj, flip=False, only_fbp=False):
    sino_raw, betas, D, d = obj['sino'], obj['betas'], obj['D'], obj['eff']
    if flip:
        sino_raw = sino_raw[:, ::-1]
    n_ang, n_det = sino_raw.shape
    s_iso = (np.arange(n_det) - (n_det - 1) / 2.0) * d
    grid = (np.arange(IMG_SIZE) - (IMG_SIZE - 1) / 2.0) * d
    X, Y = np.meshgrid(grid, grid)

    # identical pre-processing for all methods
    air = 0.5 * (sino_raw[:, :AIR_CHANNELS].mean() + sino_raw[:, -AIR_CHANNELS:].mean())
    sino = np.clip(sino_raw - air, 0.0, None)
    ws = sino * (D / np.sqrt(D ** 2 + s_iso ** 2))[None, :]
    w_beta = get_optimal_coefficients(0.0, 2.0 * np.pi, n_ang - 1)    # omega = 0: trapezoidal
    L = s_iso[-1] - s_iso[0]                  # detector length: fixes tau independently of the padding
    if DETECTOR_PAD > 0:                      # zero-padding of the projections (identical for all methods)
        ws = np.pad(ws, ((0, 0), (DETECTOR_PAD, DETECTOR_PAD)))
        n_det = ws.shape[1]
        s_iso = (np.arange(n_det) - (n_det - 1) / 2.0) * d

    recs, times = {}, {}

    # (1) conventional FBP, symmetric Ram-Lak kernel n = -N..N
    t0 = time.perf_counter()
    n = np.arange(-n_det, n_det + 1)
    h = np.zeros(n.size)
    h[n == 0] = 1.0 / (4.0 * d * d)
    odd = n % 2 != 0
    h[odd] = -1.0 / (np.pi ** 2 * (n[odd] * d) ** 2)
    q = fftconvolve(ws * d, h[None, :], mode='same', axes=1)
    recs['FBP (Ram-Lak)'] = backproject(q, betas, np.full(n_ang, 2 * np.pi / (n_ang - 1)), s_iso, D, X, Y)
    times['FBP (Ram-Lak)'] = time.perf_counter() - t0
    if only_fbp:
        return recs, times, grid

    # Fourier-domain filtration: S(beta, nu) and Q(beta, s) by quadrature
    A = 1.0 / (2.0 * d)
    M = 2 * int(np.ceil(NU_OVERSAMPLE * L * A))
    nu = np.linspace(-A, A, M + 1)
    H = np.abs(nu)
    rules = [('OQF-FBP (proposed)', get_optimal_coefficients)]
    if INCLUDE_TRAPZ_CONTROL:
        rules.append(('Fourier FBP (trapezoidal)', get_trapezoidal_coefficients))
    for label, rule in rules:
        # Filtration matrix G = Re((C_s)^T H (C_nu)^T): real (N_det x N_det), depends only on the
        # geometry and on the grids. It is computed once and reused for all objects (cache).
        # Since ws and H are real, Q = ws @ G is identical to Re(((ws @ C_s^T) * H) @ C_nu^T).
        key = (label, n_det, round(float(d), 12), M, flip)
        if key not in _G_CACHE:
            tg = time.perf_counter()
            C_s = rule(s_iso[0], s_iso[-1], n_det - 1, -nu)      # (M+1, N_det)
            C_nu = rule(-A, A, M, s_iso)                         # (N_det, M+1)
            _G_CACHE[key] = np.real((C_s.T * H[None, :]) @ C_nu.T)
            print(f'   [{label}] filtration matrix G {_G_CACHE[key].shape} computed once: '
                  f'{time.perf_counter() - tg:.2f} s')
        G = _G_CACHE[key]
        t0 = time.perf_counter()
        q = ws @ G
        recs[label] = backproject(q, betas, w_beta, s_iso, D, X, Y)
        times[label] = time.perf_counter() - t0
    return recs, times, grid


# ==========================================
# 4. ORIENTATION AND METRICS
# ==========================================
TRANSFORMS = {
    'identity': lambda a: a, 'rot90': lambda a: np.rot90(a, 1), 'rot180': lambda a: np.rot90(a, 2),
    'rot270': lambda a: np.rot90(a, 3), 'flipud': np.flipud, 'fliplr': np.fliplr,
    'transpose': lambda a: a.T, 'antitranspose': lambda a: np.rot90(a, 2).T,
}


def best_orientation(rec, ref):
    """One transform chosen on the conventional FBP and then applied to all methods."""
    scores = {k: np.corrcoef(f(rec).ravel(), ref.ravel())[0, 1] for k, f in TRANSFORMS.items()}
    best = max(scores, key=scores.get)
    if scores[best] - scores['identity'] < 1e-3:      # symmetric object: keep the image as is
        best = 'identity'
    return best, scores


def evaluate(rec, ref_mu, ref_seg, mu_0):
    n_pix = rec.size
    err2 = (rec - ref_mu) ** 2
    mse = err2.mean()
    psnr = 10.0 * np.log10(mu_0 ** 2 / mse)
    seg = (rec >= 0.5 * mu_0) & (rec <= 1.5 * mu_0)
    ref = ref_seg > 0.5
    dice = 200.0 * np.sum(ref & seg) / (np.sum(ref) + np.sum(seg) + 1e-12)
    # boundary band of the reference: pixels within EDGE_BAND_PX of an edge
    band = binary_dilation(ref, iterations=EDGE_BAND_PX) & ~binary_erosion(ref, iterations=EDGE_BAND_PX)
    interior = ref & ~band
    # noise level: high-pass residual inside the object, away from edges
    noise = np.std((rec - gaussian_filter(rec, 3.0))[interior])
    return dict(MSE=mse, PSNR=psnr, Dice=dice,
                MSE_edge=err2[band].sum() / n_pix,          # contribution of the boundary band
                MSE_rest=err2[~band].sum() / n_pix,         # contribution of all other pixels
                noise_std=noise,
                misclassified=int(np.sum(ref ^ seg)),       # pixels that change the Dice
                edge_pixels=int(band.sum()))


# ==========================================
# 5. FIGURE PER OBJECT (English labels)
# ==========================================
def plot_object(name, ref_mu, recs, metrics, grid, mu_0):
    fov = grid[-1]
    ext = [-fov, fov, -fov, fov]
    methods = list(recs)
    ncol = len(methods) + 1
    fig = plt.figure(figsize=(5.2 * ncol, 9.5))
    gs = gridspec.GridSpec(2, ncol, height_ratios=[1.1, 0.9])
    panels = [('Original image (HTC 2022 reference)\n$\\mu_0$ = %.4f mm$^{-1}$' % mu_0, ref_mu)]
    panels += [(f"{m}\nMSE = {metrics[m]['MSE']:.3e}, PSNR = {metrics[m]['PSNR']:.2f} dB", recs[m])
               for m in methods]
    for i, (title, img) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(img, cmap='gray', extent=ext, vmin=0, vmax=1.2 * mu_0)
        ax.set_title(f'({chr(97 + i)}) {title}', fontsize=10)
        ax.set_xlabel('$x$ (mm)'); ax.set_ylabel('$y$ (mm)')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='$\\mu$ (mm$^{-1}$)')
    ax = fig.add_subplot(gs[1, :])
    y0 = PROFILE_Y_MM.get(name, 0.0)
    mid = int(np.argmin(np.abs(grid - y0)))
    ax.plot(grid, ref_mu[mid], 'k-', lw=2.2, label='Original image')
    for m, st in zip(methods, ['g-.', 'r--', 'b:']):
        ax.plot(grid, recs[m][mid], st, lw=1.3, label=m)
    ax.set_title(f'({chr(97 + ncol)}) Profile at $y = {grid[mid]:.1f}$ mm')
    ax.set_xlabel('$x$ (mm)'); ax.set_ylabel('$\\mu$ (mm$^{-1}$)')
    ax.set_xlim([-fov, fov]); ax.set_ylim([-0.002, 1.38 * mu_0])
    ax.grid(True, linestyle=':', alpha=0.7); ax.legend(fontsize=9, loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f'fig_htc2022_{name}.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT_DIR, f'fig_htc2022_{name}.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)


# ==========================================
# 6. MAIN LOOP
# ==========================================
def main():
    rows = []
    for name in OBJECTS:
        print(f'\n=== {name} ===')
        try:
            obj = load_object(name)
        except FileNotFoundError as e:
            print(f'   skipped (file not found: {e})')
            continue
        n_ang, n_det = obj['sino'].shape
        print(f'   {obj["src"]}: {n_ang} views x {n_det} channels, d = {obj["eff"]:.5f} mm, D = {obj["D"]:.2f} mm')

        # attenuation level of the object: mean projection integral / area of the segmented object
        air = 0.5 * (obj['sino'][:, :AIR_CHANNELS].mean() + obj['sino'][:, -AIR_CHANNELS:].mean())
        clean = np.clip(obj['sino'] - air, 0.0, None)
        area = obj['seg'].sum() * obj['eff'] ** 2
        mu_0 = np.mean(clean.sum(axis=1) * obj['eff']) / area
        ref_mu = obj['seg'] * mu_0

        # detector sign convention: chosen once on the conventional FBP, used for all methods
        if DETECTOR_FLIP == 'auto':
            corr = {}
            for fl in (False, True):
                r, _, _ = reconstruct_all(obj, flip=fl, only_fbp=True)
                key_fl, sc = best_orientation(r['FBP (Ram-Lak)'], ref_mu)
                corr[fl] = sc[key_fl]
            flip = corr[True] > corr[False]
            print(f'   detector flip: {flip} (corr {corr[False]:.4f} -> {corr[True]:.4f})')
        else:
            flip = bool(DETECTOR_FLIP)
        recs, times, grid = reconstruct_all(obj, flip=flip)
        if CHECK_ORIENTATION:
            key, scores = best_orientation(recs['FBP (Ram-Lak)'], ref_mu)
            print(f'   orientation: {key} (corr {scores[key]:.4f}; identity {scores["identity"]:.4f})')
            recs = {m: TRANSFORMS[key](r) for m, r in recs.items()}
        metrics = {m: evaluate(r, ref_mu, obj['seg'], mu_0) for m, r in recs.items()}
        for m in recs:
            mt = metrics[m]
            print(f'   {m:28s} MSE = {mt["MSE"]:.4e}  PSNR = {mt["PSNR"]:6.2f} dB  Dice = {mt["Dice"]:6.3f} %  '
                  f'time = {times[m]:5.1f} s')
            print(f'   {"":28s} MSE_edge = {mt["MSE_edge"]:.3e}  MSE_rest = {mt["MSE_rest"]:.3e}  '
                  f'noise = {mt["noise_std"]:.2e}  misclassified = {mt["misclassified"]} / edge px {mt["edge_pixels"]}')
            rows.append(dict(object=name, method=m, mu0=mu_0, **metrics[m], time_s=times[m]))
        plot_object(name, ref_mu, recs, metrics, grid, mu_0)

    # ==========================================
    # 7. TABLES (CSV + LaTeX)
    # ==========================================
    if rows:
        with open(os.path.join(OUT_DIR, 'results_htc2022.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        with open(os.path.join(OUT_DIR, 'table_htc2022.tex'), 'w') as f:
            f.write('\\begin{tabular}{llccc}\n\\toprule\n'
                    'Object & Method & MSE ($10^{-5}$ mm$^{-2}$) & PSNR (dB) & Dice (\\%) \\\\\n\\midrule\n')
            prev = None
            for r in rows:
                obj_cell = r['object'].replace('_', ' ') if r['object'] != prev else ''
                if prev is not None and r['object'] != prev:
                    f.write('\\midrule\n')
                f.write(f"{obj_cell} & {r['method']} & {r['MSE'] * 1e5:.3f} & {r['PSNR']:.2f} & {r['Dice']:.2f} \\\\\n")
                prev = r['object']
            f.write('\\bottomrule\n\\end{tabular}\n')
        with open(os.path.join(OUT_DIR, 'table_htc2022_decomposition.tex'), 'w') as f:
            f.write('\\begin{tabular}{llcccc}\n\\toprule\n'
                    'Object & Method & MSE$_{\\mathrm{edge}}$ & MSE$_{\\mathrm{rest}}$ & Noise std & Misclassified \\\\\n'
                    ' & & ($10^{-5}$ mm$^{-2}$) & ($10^{-5}$ mm$^{-2}$) & ($10^{-3}$ mm$^{-1}$) & pixels \\\\\n\\midrule\n')
            prev = None
            for r in rows:
                obj_cell = r['object'].replace('_', ' ') if r['object'] != prev else ''
                if prev is not None and r['object'] != prev:
                    f.write('\\midrule\n')
                f.write(f"{obj_cell} & {r['method']} & {r['MSE_edge'] * 1e5:.3f} & {r['MSE_rest'] * 1e5:.3f} & "
                        f"{r['noise_std'] * 1e3:.3f} & {r['misclassified']} \\\\\n")
                prev = r['object']
            f.write('\\bottomrule\n\\end{tabular}\n')
        print(f'\nSaved: {OUT_DIR}/results_htc2022.csv, {OUT_DIR}/table_htc2022.tex, fig_htc2022_<object>.pdf/png')


if __name__ == '__main__':
    main()