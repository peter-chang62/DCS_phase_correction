# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Dual-comb interferogram (IGM) phase correction, implementing the Hébert/Deschênes self-correction algorithm. The code estimates and removes two noise sources from raw IGM pulse trains:

1. **Carrier phase noise (φ_c)** — corrected by multiplying `exp(-j·φ_c(t))`
2. **Repetition-rate-difference noise (δΔf_r)** — corrected by resampling onto a uniform mode-number grid

Based on:
- Hébert 2017, "Self-corrected chip-based dual-comb spectrometer," *Optics Express* 25(7)
- Hébert 2019, "Self-Correction Limits in Dual-Comb Interferometry," *IEEE JQE* 55(4)

## Code Structure

- **`pc_module.py`** — reusable library with three pipeline stages:
  - `reshape_data(data, ppifg)` — aligns raw data to IGM boundaries and reshapes into (N_igms, ppifg)
  - `remove_carrier(data, window_centerburst, polyfit=None)` — estimates carrier frequency via autocorrelation of the first IGM, then downconverts all IGMs to baseband. Returns complex baseband data + polyfit coefficients for reuse across files
  - `phase_correct(data_dc, ppifg_output, ref=None, ax=None)` — cross-correlation-based estimation of per-IGM timing shifts and carrier phases, applies carrier phase correction via spline interpolation, then resamples onto uniform mode-number grid. Returns running-average IGM

- **`pc_06162026.py`** — top-level processing script. Processes multiple `.npy` data files in chunks (`step = 25 * ppifg`), maintaining running averages across chunks and files. Produces a final averaged IGM and its spectrum.

- **`reference.m`** — original MATLAB implementation by Hébert. Includes both `estimatePhase` and `estimateFrequency` methods. The Python code currently implements the `estimatePhase` approach (cross-correlation only).

- **`algorithm.md`** — detailed algorithm documentation with side-by-side MATLAB/Python translations, variable tables, and the `estimateFrequency` (2D ambiguity function) method not yet in the Python module.

- **`scratch/`** — earlier iterations (pc.py → pc_v4.py) showing algorithm evolution. Not imported anywhere.

## Running

Python scripts use `# %%` cell markers for interactive execution (VS Code / Jupyter). The processing script (`pc_06162026.py`) expects `.npy` files on an external drive and plots results interactively with matplotlib.

## Environment

Python virtualenv at `./env` (configured in `pyrightconfig.json`). Key dependencies: numpy, scipy, matplotlib, tqdm, clipboard, ipdb.

## Key Domain Concepts

- **ppifg** — points per interferogram (samples per IGM period, ~5.8M samples)
- **centerburst / ZPD** — the peak of each interferogram; all alignment is relative to these
- Carrier removal uses autocorrelation to cancel dispersion, isolating the linear carrier phase slope
- Phase correction uses FFT-based sub-sample shifting: `shift_fft(x, d)` applies `exp(-j·2π·d·f)` in the frequency domain
- The running average `igm_avg = (igm_avg * n + igm) / (n + 1)` accumulates coherently because phase correction makes IGMs phase-aligned
- `polyfit` coefficients from the first chunk's carrier removal are reused for subsequent chunks/files to maintain consistency
