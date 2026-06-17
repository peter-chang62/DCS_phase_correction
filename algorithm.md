# Dual-Comb Self-Correction Algorithm (Hébert / Deschênes)

Python translation of `reference.m`, following:
- **Hébert 2017** — "Self-corrected chip-based dual-comb spectrometer," *Optics Express* 25(7), 8168
- **Hébert 2019** — "Self-Correction Limits in Dual-Comb Interferometry," *IEEE JQE* 55(4)

---

## Signal Model

A dual-comb spectrometer produces an interferogram (IGM) train — a quasi-periodic sequence of
pulse-like bursts, one per round-trip time difference 1/Δfr. In the RF domain, this is a comb of
lines at frequencies n·Δfr + fc. Two independent laser noise sources corrupt the train:

- **δf_c(t)** — carrier frequency offset fluctuations: shifts the entire RF comb up/down in frequency.
  Accumulated into a phase signal: φ_c(t) = 2π ∫ δf_c dt
- **δΔf_r(t)** — repetition-rate-difference fluctuations: stretch/compress the RF comb spacing.
  Accumulated into: φ_dfr(t), which causes non-uniform ZPD spacing

The algorithm estimates both from the raw IGM stream and removes them:
1. **Carrier correction**: multiply by `exp(-j·φ_c(t))` — phase rotation
2. **Spacing correction**: resample onto a uniform mode-number grid — time warp

---

## Key Variables

Variables that appear throughout multiple sections:

| Variable | Shape | Units | Description |
|---|---|---|---|
| `fs` | scalar | Sa/s | ADC sampling frequency |
| `dfr` | scalar | Hz | Nominal repetition-rate difference between the two combs (= IGM repetition rate) |
| `N` | scalar | samples | Total length of the IGM sequence |
| `K` | scalar | — | Number of IGMs detected |
| `pts_per_igm` | scalar | samples | Samples per IGM period (≈ fs / dfr, forced even) |
| `fwhm` | scalar | samples | Full-width at half-maximum of the IGM envelope, measured from the first peak |
| `win_hw` | scalar | samples | Half-width of the observation window centered on each ZPD; set to min(3·fwhm, pts_per_igm/2) |
| `n` | scalar | samples | Full window length = 2·win_hw + 1 |
| `pattern` | (n,) complex | — | Reference IGM window (first IGM); all cross-correlations are computed against this |
| `f_n` | (n,) float | normalized | DC-centered frequency axis in units of cycles/sample: `[0, 1/n, ..., 0.5, -0.5, ..., -1/n]` |
| `t_n` | (n,) float | normalized | Time axis within one window, normalized to [0, 1): `[0, 1/n, 2/n, ..., (n-1)/n]` |
| `locs` | (K,) int | samples | Integer sample index of each IGM center (from matched filter + peak detection) |
| `locs_offset` | (K,) float | samples | Sub-sample correction: `true_locs = locs - locs_offset` |
| `true_locs` | (K,) float | samples | Refined ZPD positions (fractional samples) |
| `phi` | (K,) float | rad | Per-IGM carrier phase estimate φ̂_k (wrapped, before `unwrap`) |
| `phi_uw` | (K,) float | rad | Unwrapped version of `phi`; splined to produce `phi_f0` |
| `phi_f0` | (N,) float | rad | Continuous carrier correction signal; applied as `igms *= exp(-j·phi_f0)` |
| `phi_dfr` | (N,) float | rad | Cumulative ZPD phase (0, 2π, 4π, … at each `true_locs`); used as the resampling axis |
| `f0` | (K,) float | Hz | Per-IGM frequency offset (`estimateFrequency` only) |

---

## 0. Imports

```python
import numpy as np
from numpy.fft import fft, ifft
from scipy.signal import hilbert, fftconvolve, find_peaks, detrend
from scipy.optimize import minimize, minimize_scalar
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import InterpolatedUnivariateSpline
```

---

## 1. Preprocessing

The function expects a **bandpass-filtered** real IGM sequence containing a **single RF comb alias**
falling to zero at DC and fs/2.

```matlab
% MATLAB
IGMs = IGMs - mean(IGMs);
IGMs = hilbert(IGMs);        % → analytic signal
IGMs = IGMs / max(IGMs);
N = numel(IGMs);
```

```python
igms = igms - igms.mean()
igms = hilbert(igms)          # complex analytic signal: no negative frequencies
igms /= np.abs(igms).max()
N = igms.size
```

`scipy.signal.hilbert` returns the **analytic signal** `x(t) + j·H{x(t)}`, which has no negative-frequency
content. All subsequent operations treat `igms` as a complex baseband signal.

---

## 2. IGM Location

### 2a. Rough center of first IGM

```matlab
ptsPerIGM = round(fs/dfr/2)*2;   % even number
[~,idxmid] = max(abs(IGMs(round(ptsPerIGM/2):round(3*ptsPerIGM))));
idxmid = idxmid + (round(ptsPerIGM/2) - 1);
```

```python
pts_per_igm = round(fs / dfr / 2) * 2           # forced even
search = np.abs(igms[round(pts_per_igm//2) : round(3*pts_per_igm)])
idxmid = int(search.argmax()) + round(pts_per_igm // 2)
```

### 2b. FWHM → observation window half-width

The window must be wide enough to contain one complete IGM peak (envelope falls to zero at edges),
but no wider than half the IGM period so adjacent bursts don't bleed in.

```matlab
window_env = abs(IGMs(idxmid-ptsPerIGM/2 : idxmid+ptsPerIGM/2));
idx1 = find(window_env > 0.5, 1, 'first');
idx2 = find(window_env > 0.5, 1, 'last');
FWHM = idx2 - idx1;
winHW = min(3*FWHM, ptsPerIGM/2);
n = 2*winHW + 1;
```

```python
half = pts_per_igm // 2
window_env = np.abs(igms[idxmid - half : idxmid + half])
above = np.where(window_env > 0.5)[0]
fwhm = int(above[-1] - above[0])
win_hw = min(3 * fwhm, half)
n = 2 * win_hw + 1
```

### 2c. Matched filter → all peak locations

Sections 2a and 2b located only the first IGM. Here we find all K IGM positions across the full
dataset, because the estimation loop in §4 needs a windowed excerpt centered on each ZPD.
Correlating the first IGM (the template) against the full signal produces a sharp peak wherever
an IGM occurs, which is more reliable than simple amplitude thresholding when IGMs vary in
amplitude or sit on a noisy baseline.

```matlab
MF = conj(fliplr(IGMs(idxmid-winHW : idxmid+winHW)));
IGMs_MF = abs(fftfilt(MF, IGMs));
IGMs_MF = IGMs_MF / max(IGMs_MF);
[~, locs] = findpeaks(IGMs_MF, 'MinPeakDistance', 0.75*ptsPerIGM, 'MinPeakHeight', threshold);
locs = locs - winHW;    % shift back: fftfilt output is delayed by winHW
```

```python
template = igms[idxmid - win_hw : idxmid + win_hw + 1]
mf = np.conj(template[::-1])                     # time-reverse + conjugate
igms_mf = np.abs(fftconvolve(igms, mf, mode='full'))[:N]
igms_mf /= igms_mf.max()

threshold = 0.5   # user-chosen; plot igms_mf[:5*pts_per_igm] to confirm
locs, _ = find_peaks(igms_mf, distance=int(0.75 * pts_per_igm), height=threshold)
locs = locs - win_hw
```

`fftconvolve` in `'full'` mode produces `N + n - 1` samples; truncating to `[:N]` matches MATLAB's
`fftfilt` causal output. The `- win_hw` correction accounts for the matched filter's group delay.

---

## 3. Carrier Removal

Estimate the carrier frequency f_c using the **autocorrelation of the first IGM**. The autocorrelation
cancels dispersion (the symmetric part of the IGM phase), leaving only the linear carrier phase slope.

```matlab
IGM1 = IGMs(locs(1)-winHW : locs(1)+winHW);
IGM1_xc = xcorr(IGM1, 'coeff');          % normalized autocorrelation, length 2n-1
IGM1_xc = IGM1_xc(n-3*FWHM : n+3*FWHM); % extract central lobe (lag ≈ 0)

idxList = find(abs(IGM1_xc) > threshold_xc);
slope = polyfit(idxList, unwrap(angle(IGM1_xc(idxList))), 1);
slope = slope(1);  % rad/sample

% Round to nearest integer multiple of dfr (rad/sample)
dfr_phase = 2*pi / mean(diff(locs));
slope = round(slope / dfr_phase) * dfr_phase;

IGMs = IGMs .* exp(-1j * slope * (0:N-1));
```

```python
igm1 = igms[locs[0] - win_hw : locs[0] + win_hw + 1]
xc = np.correlate(igm1, igm1, mode='full')   # length 2n-1
xc /= np.abs(xc).max()
xc = xc[n - 3*fwhm : n + 3*fwhm + 1]        # central lobe; index n-1 is lag=0 in np.correlate

threshold_xc = 0.1   # user-chosen; plot abs(xc) to confirm
above = np.where(np.abs(xc) > threshold_xc)[0]
slope = np.polyfit(above, np.unwrap(np.angle(xc[above])), 1)[0]   # rad/sample

dfr_phase = 2 * np.pi / np.mean(np.diff(locs))   # rad/sample per IGM period
slope = round(slope / dfr_phase) * dfr_phase      # snap to nearest comb mode

igms = igms * np.exp(-1j * slope * np.arange(N))
```

**Why round to a multiple of dfr?**  
The autocorrelation phase is 2π-periodic with ambiguity ±dfr/2. Rounding snaps the carrier to the
nearest comb mode, ensuring the residual (left for the estimator) is the true noise and not a
wrapping artifact.

> **Note on indexing**: MATLAB's `xcorr` returns a length-`2n-1` vector with zero-lag at index `n`
> (1-indexed). NumPy's `np.correlate(..., 'full')` also returns length `2n-1` with zero-lag at
> index `n-1` (0-indexed). The MATLAB slice `IGM1_xc(n-3*FWHM:n+3*FWHM)` translates to
> `xc[n-1-3*fwhm : n-1+3*fwhm+1]` in Python, but since `above` is just used as an x-axis for
> polyfit, the absolute index offset cancels out. The code above is equivalent.

---

## 4. Estimation Methods

After carrier removal, the algorithm estimates two quantities for each IGM k:
- **φ_k** (`phi[k]`) — the carrier phase noise at the k-th ZPD
- **τ_k** (`true_locs[k]`) — the refined (sub-sample) ZPD position

Both methods use the same pattern (first IGM window) and loop over k = 1, 2, ..., K-1.

```python
K = len(locs)
locs_offset = np.zeros(K)
phi = np.zeros(K)
prev_delta = 0.0   # warm-start for optimizer

pattern = igms[locs[0] - win_hw : locs[0] + win_hw + 1]

# DC-centered normalized frequency axis (same for both methods)
f_n = np.concatenate([np.arange(n//2 + 1), np.arange(-(n//2), 0)]).astype(float) / n
```

### 4a. `estimatePhase` — cross-correlation method (Hébert 2017 §II.A)

Find the fractional shift δ that maximizes `|Σ pattern · conj(IGM_shifted_by_δ)|`. Shifting by δ
samples in the time domain is equivalent to multiplying by `exp(-j·2π·δ·f_n)` in the frequency
domain — this gives exact sub-sample interpolation without resampling the signal.

```matlab
% MATLAB core loop
f_n = [(0:(n-1)/2)/n  (-(n-1)/2:-1)/n];
ambiguityF = @(delta) sum(pattern .* conj(ifft(fft(IGM) .* exp(-1j*2*pi*delta*f_n))));
optim_delta = fminsearch(@(delta) -abs(ambiguityF(delta)), optim_delta);
locs_offset(k) = optim_delta;
phi(k) = angle(ambiguityF(optim_delta));
```

```python
for k in range(1, K):
    igm = igms[locs[k] - win_hw : locs[k] + win_hw + 1]
    igm_fft = fft(igm)

    def cross_corr(delta):
        shifted = ifft(igm_fft * np.exp(-1j * 2 * np.pi * delta * f_n))
        return np.sum(pattern * np.conj(shifted))

    result = minimize_scalar(lambda d: -abs(cross_corr(d)),
                             bounds=(prev_delta - 2, prev_delta + 2),
                             method='bounded')
    delta_opt = result.x
    locs_offset[k] = delta_opt
    phi[k] = np.angle(cross_corr(delta_opt))
    prev_delta = delta_opt

true_locs = locs.astype(float) - locs_offset
```

**Use when**: frequency noise is broadband or white. Fails if noise is concentrated below Δfr/2.

---

### 4b. `estimateFrequency` — ambiguity function method (Hébert 2017 §II.B)

Jointly optimizes over **frequency offset** δ_freq and **time offset** δ_time. This handles the
case where slow carrier drift couples frequency and timing.

The 2D ambiguity function is:
```
A(δ_freq, δ_time) = Σ pattern · conj( IFFT[ FFT(IGM · e^{-j2π·δ_freq·t_n}) · e^{-j2π·δ_time·f_n} ] )
```

- `δ_freq`: multiplies IGM by a linear phase ramp in time → frequency shift of `δ_freq · fs / n` Hz
- `δ_time`: frequency-domain phase ramp → fractional time shift of `δ_time` samples

```matlab
% MATLAB core loop
t_n = (0:n-1)/n;
ambiguityF = @(delta) sum(pattern .* conj( ...
    ifft(fft(IGM .* exp(-1j*2*pi*delta(1)*t_n)) .* exp(-1j*2*pi*delta(2)*f_n))));
optim_delta = fminsearch(@(delta) -abs(ambiguityF(delta)), optim_delta);
f0(k)         = optim_delta(1) * fs / n;
locs_offset(k) = optim_delta(2);
phi(k)        = angle(ambiguityF(optim_delta));
```

```python
t_n = np.arange(n) / n
f0 = np.zeros(K)
prev_delta2 = np.array([0.0, 0.0])

for k in range(1, K):
    igm = igms[locs[k] - win_hw : locs[k] + win_hw + 1]

    def ambiguity(delta):
        freq_shifted = igm * np.exp(-1j * 2 * np.pi * delta[0] * t_n)
        time_shifted = ifft(fft(freq_shifted) * np.exp(-1j * 2 * np.pi * delta[1] * f_n))
        return np.sum(pattern * np.conj(time_shifted))

    result = minimize(lambda d: -abs(ambiguity(d)), x0=prev_delta2, method='Nelder-Mead')
    delta_opt = result.x
    f0[k]          = delta_opt[0] * fs / n   # Hz
    locs_offset[k] = delta_opt[1]            # samples
    phi[k]         = np.angle(ambiguity(delta_opt))
    prev_delta2    = delta_opt

true_locs = locs.astype(float) - locs_offset
```

**Additional phase corrections needed for `estimateFrequency`** before unwrapping (see §6 below):
```python
from scipy.integrate import cumulative_trapezoid

# Integrate f0 [Hz] over time [s] → accumulated carrier phase at each ZPD
phi_f0_zpds = 2 * np.pi * cumulative_trapezoid(f0, true_locs / fs, initial=0)

# The frequency shift exp(-j·2π·f0·t_n) starts accumulating from the window edge
# (t_n = 0), but the ZPD is (win_hw - locs_offset) samples into the window.
# By the time the shift reaches the ZPD it has already accumulated this much phase,
# which ends up in phi[k] even though it is not carrier noise — subtract it out.
phi_calc_ambg = 2 * np.pi * f0 / fs * (win_hw - locs_offset)

phi_to_unwrap = phi + phi_f0_zpds - phi_calc_ambg
```

After unwrapping, remove `phi_f0_zpds` again before building the spline.

**Use when**: noise PSD is concentrated below Δfr/2. More robust to slow drift but more expensive.

---

## 5. Build Correction Signals

### 5a. phi_dfr — tracks accumulated IGM phase

Assigns phase values `0, 2π, 4π, ...` at the true ZPD positions and interpolates to all N samples.
If Δfr is perfectly constant, this is just a linear ramp. Deviations from linearity encode the
spacing noise.

```matlab
phi_dfr = interp1(true_locs, (0:K-1)*2*pi, 1:N, 'spline');
```

```python
spl_dfr = InterpolatedUnivariateSpline(true_locs, 2 * np.pi * np.arange(K))
phi_dfr = spl_dfr(np.arange(N))
```

### 5b. phi_uw — unwrapped carrier phase

```python
phi_uw = np.unwrap(phi)   # for estimatePhase
# for estimateFrequency: phi_uw = np.unwrap(phi_to_unwrap) - phi_f0_zpds
```

### 5c. phi_f0 — continuous carrier correction signal

Spline through `(true_locs, phi_uw)`, evaluated at all N samples. Negated so it is applied as
`igms *= exp(-j·phi_f0)`.

```matlab
phi_f0 = -interp1(true_locs, phi_uw, 1:N, 'spline');
```

```python
spl_f0 = InterpolatedUnivariateSpline(true_locs, phi_uw)
phi_f0 = -spl_f0(np.arange(N))
```

---

## 6. Phase Unwrapping

`np.unwrap` assumes jumps between consecutive samples are < π. When noise is large enough that
consecutive φ_k values differ by more than π, unwrapping fails silently.

**Detection**: after unwrapping, check for residual jumps:
```python
if np.max(np.abs(np.diff(detrend(phi_uw)))) > 3 * np.pi / 4:
    # unwrap error detected — try recovery
```

**Recovery — fractional dfr slope sweep**:

The carrier mode may not be exactly at DC after the initial carrier removal (residual ≤ ±dfr/2).
Subtracting a slope equal to some fraction of the dfr linear ramp shifts the effective mode toward
DC, reducing phase jumps. Sweep fractions 1–99% and pick the one that minimizes `std(diff(detrend(phi_uw)))`.

```matlab
pp = polyfit(1:K, phi_dfr, 1);
for k = 1:99
    p = [pp(1)*k/100  0];
    phi_uw_k = unwrap(phi - polyval(p,true_locs)) + polyval(p,true_locs);
    stdPhasediff(k) = std(diff(detrend(phi_uw_k)));
end
[~,k_best] = min(stdPhasediff);
p_best = [pp(1)*k_best/100  0];
phi_uw = unwrap(phi - polyval(p_best,true_locs)) + polyval(p_best,true_locs);
```

```python
pp = np.polyfit(np.arange(len(phi_dfr)), phi_dfr, 1)
std_pd = np.zeros(99)
for k in range(1, 100):
    p_k = np.polyval([pp[0] * k / 100, 0], true_locs)
    phi_uw_k = np.unwrap(phi - p_k) + p_k
    std_pd[k-1] = np.std(np.diff(detrend(phi_uw_k)))
k_best = int(np.argmin(std_pd))
p_best = np.polyval([pp[0] * (k_best + 1) / 100, 0], true_locs)
phi_uw = np.unwrap(phi - p_best) + p_best
```

**Robust unwrap fallback** (last resort — assumes smooth instantaneous frequency):

Forces each consecutive phase difference to stay within π of its local `q`-sample moving average:

```python
q = 5   # smoothing window; user-chosen
dphi = np.diff(phi_uw)
for k in range(1, len(dphi)):
    ref = dphi[max(0, k - q) : k].mean()
    dphi[k] += round((ref - dphi[k]) / (2 * np.pi)) * 2 * np.pi
phi_uw = np.concatenate([[phi_uw[0]], phi_uw[0] + np.cumsum(dphi)])
```

---

## 7. Apply Corrections

### 7a. Carrier correction

```matlab
IGMs = IGMs .* exp(-1j * phi_f0);
```

```python
igms = igms * np.exp(-1j * phi_f0)
```

### 7b. Spacing correction — resample onto uniform mode-number grid

`phi_dfr / 2π` is the **running mode number**: it increments by ~1 at each IGM but not exactly
if Δfr fluctuates. Interpolating onto a uniform mode-number grid (`new_grid`) warps the time axis
so that the ZPD spacing becomes exactly constant — equivalent to correcting δΔf_r.

```matlab
Nigms = numel(locs);
ptsPerIGM = round(N / Nigms);
new_grid = linspace(floor(phi_dfr(1)/2/pi) + 0.5, ...
                    ceil(phi_dfr(end)/2/pi) - 0.5 - 1/ptsPerIGM, ...
                    ptsPerIGM * Nigms);
IGMs = interp1(phi_dfr/2/pi, IGMs, new_grid, 'spline', 0);
N_new = numel(IGMs);
fs_new = fs * N_new / N;
```

```python
n_igms = len(locs)
pts_per_igm_avg = round(N / n_igms)

mode_nums = phi_dfr / (2 * np.pi)
new_grid = np.linspace(
    np.floor(mode_nums[0])  + 0.5,
    np.ceil(mode_nums[-1]) - 0.5 - 1 / pts_per_igm_avg,
    pts_per_igm_avg * n_igms
)

# Interpolate real and imaginary parts separately (splines require real inputs)
spl_r = InterpolatedUnivariateSpline(mode_nums, igms.real)
spl_i = InterpolatedUnivariateSpline(mode_nums, igms.imag)
igms_corr = spl_r(new_grid) + 1j * spl_i(new_grid)

fs_new = fs * len(igms_corr) / N
```

The `new_grid` endpoints are chosen to keep the output within the range of the input
(`floor(...)+0.5` and `ceil(...)-0.5`) so spline extrapolation is never triggered.

---

## Summary: Correction Signal Outputs

| Variable | Units | Physical meaning |
|---|---|---|
| `phi_f0` | rad, length N | Carrier phase correction: `igms *= exp(-j·phi_f0)` |
| `phi_dfr` | rad, length N | Running ZPD phase; used for resampling axis |
| `true_locs` | samples (float) | Refined sub-sample ZPD positions |
| `f0` | Hz, length K | Per-IGM frequency offset (`estimateFrequency` only) |
| `fs_new` | Sa/s | New effective sample rate after resampling |

After both corrections, `igms_corr` is still complex (analytic). To obtain a real spectrum:
average many corrected IGMs (coherent averaging is now valid) and take `rfft`.
