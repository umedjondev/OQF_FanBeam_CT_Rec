# OQF_FanBeam_CT_Rec

Fan-beam CT reconstruction with an **optimal quadrature formula (OQF)** for Fourier integrals, tested on real data from the **Helsinki Tomography Challenge 2022 (HTC2022)**.

The filtration step of filtered back-projection (FBP) is computed with the optimal quadrature formula of
Hayotov, Jeon, Lee, *J. Comput. Appl. Math.* **372** (2020) 112713, Theorem 4 (space $L_2^{(1)}[a,b]$).
Three methods are compared:

1. **FBP (Ram-Lak)** – conventional FBP with the Ram-Lak kernel;
2. **OQF-FBP (proposed)** – FBP whose filtration uses the optimal quadrature coefficients;
3. **Fourier FBP (trapezoidal)** – control: the same Fourier-domain FBP with trapezoidal weights, which isolates the effect of the optimal coefficients.

Reconstructions are compared with the segmented FBP reference of HTC2022 by MSE, PSNR and the Dice coefficient.

## Repository contents

| File | Purpose |
|---|---|
| `oqf_htc2022_multi.py` | Main script: reconstructs all objects with the three methods, writes the CSV/LaTeX tables and one figure per object |
| `oqf_windows_test.py` | Compares OQF-FBP with conventional FBP using standard windows (Ram-Lak, Shepp-Logan, cosine, Hamming, Hann, sinc²) |
| `oqf_zeropad_test.py` | Technical test: effect of zero-padding, frequency step and truncated data |
| `htc2022_<name>_full.npz` / `.mat` | Full-angle sinograms and geometry for the objects `solid_disc`, `ta`, `tb`, `tc`, `td` |
| `htc2022_<name>_full_recon_fbp_seg.mat` | Segmented reference reconstructions (512 × 512) |
| `htc2022_<name>_full_recon_fbp.mat` | Reference FBP reconstructions (`solid_disc`, `ta`) |
| `htc2022_<name>_full_sinogram.csv` | Sinograms exported as CSV (`solid_disc`, `ta`) |
| `results_htc2022/` | Output: figures (PNG, PDF), `results_htc2022.csv`, LaTeX tables |

## Requirements

Python 3 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

`h5py` is only needed if a `.mat` file is in MATLAB v7.3 (HDF5) format.

## Usage

Run the scripts from this folder (the data files are expected in the same directory, `DATA_DIR = '.'`):

```bash
python oqf_htc2022_multi.py     # main experiment -> results_htc2022/
python oqf_windows_test.py      # window comparison table
python oqf_zeropad_test.py      # zero-padding test
```

Settings (objects, image size, detector padding, frequency oversampling, etc.) are at the top of `oqf_htc2022_multi.py`.

## Results

Output of `oqf_htc2022_multi.py` (`results_htc2022/table_htc2022.tex`):

| Object | Method | MSE (10⁻⁵ mm⁻²) | PSNR (dB) | Dice (%) |
|---|---|---:|---:|---:|
| solid disc | FBP (Ram-Lak) | 1.083 | 20.03 | 99.98 |
|  | OQF-FBP (proposed) | 0.991 | 20.42 | 99.97 |
|  | Fourier FBP (trapezoidal) | 1.080 | 20.04 | 99.98 |
| ta | FBP (Ram-Lak) | 1.653 | 18.57 | 99.94 |
|  | OQF-FBP (proposed) | 1.626 | 18.64 | 99.93 |
|  | Fourier FBP (trapezoidal) | 1.658 | 18.55 | 99.94 |
| tb | FBP (Ram-Lak) | 1.524 | 19.56 | 99.94 |
|  | OQF-FBP (proposed) | 1.562 | 19.46 | 99.92 |
|  | Fourier FBP (trapezoidal) | 1.531 | 19.55 | 99.94 |
| tc | FBP (Ram-Lak) | 1.586 | 19.08 | 99.92 |
|  | OQF-FBP (proposed) | 1.546 | 19.19 | 99.91 |
|  | Fourier FBP (trapezoidal) | 1.585 | 19.08 | 99.93 |
| td | FBP (Ram-Lak) | 1.373 | 19.55 | 99.95 |
|  | OQF-FBP (proposed) | 1.311 | 19.75 | 99.94 |
|  | Fourier FBP (trapezoidal) | 1.377 | 19.54 | 99.96 |

![Reconstruction of the solid disc](results_htc2022/fig_htc2022_solid_disc.png)

## Data

The CT data are the training (teaching) phantoms of the Helsinki Tomography Challenge 2022, published on Zenodo under the
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) licence:

> A. Meaney, F. Silva de Moura, S. Siltanen, *Helsinki Tomography Challenge 2022 open tomographic dataset (HTC 2022)*, version 1.0.0, Zenodo, 29 July 2022. https://doi.org/10.5281/zenodo.6937616

The original files are `htc2022_<name>_full.mat`; the `.npz` files contain the same sinograms and geometry in NumPy format. Please cite the dataset if you use these files.

## Reference

A. R. Hayotov, S. Jeon, C.-O. Lee, On an optimal quadrature formula for approximation of Fourier integrals in the space $L_2^{(1)}$, *J. Comput. Appl. Math.* 372 (2020) 112713. https://doi.org/10.1016/j.cam.2020.112713
