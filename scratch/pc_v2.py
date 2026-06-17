# %% -----
import numpy as np
import matplotlib.pyplot as plt
import clipboard
from numpy.fft import rfft, irfft, fftshift, ifftshift, rfftfreq, fft, ifft, fftfreq
from scipy.signal import hilbert
from scipy.constants import c
from tqdm import tqdm
from scipy.optimize import minimize, Bounds
from scipy.interpolate import InterpolatedUnivariateSpline, interp1d


def shift_fft(x, d):
    """
    shift an array x by sample size d
    """
    ft = fft(ifftshift(x))
    ft *= np.exp(-1j * 2 * np.pi * fftfreq(x.size) * d)
    return fftshift(ifft(ft))


# %% --------------------------------------------------------------------------
files = [
    "batch_2/2026-06-16T12-12-40_ch1.npy",
    "batch_2/2026-06-16T12-17-02_ch1.npy",
    "batch_2/2026-06-16T12-17-45_ch1.npy",
]

data = np.load(files[1])

(ppifg,) = (data > 1000).nonzero()
ppifg = np.diff(ppifg)
ppifg = ppifg[ppifg > 1e6]
ppifg = int(np.round(ppifg.mean()))
ppifg = ppifg if ppifg % 2 == 0 else ppifg + 1
center = ppifg // 2

start = data[:ppifg].argmax()
start = start - center if start > center else start + center
data = data[start:]
data = data[: (data.size // ppifg) * ppifg]
data.resize((data.size // ppifg, ppifg))
data = data[:50]
N = data.shape[0]

# %% ----- remove the carrier -------------------------------------------------
ref = data[0]
idx_c = ref.argmax()
ref = ref[idx_c - 1000 : idx_c + 1000]
ref = ref - ref.mean()
ref /= ref.max()

# take the autocorrelation to symmetrize the igm
ref = hilbert(ref)
corr = np.correlate(ref, ref, mode="same")

amp = abs(corr)
amp -= amp.min()
amp /= amp.max()
(idx,) = np.where(amp > np.exp(-1))
idx = np.arange(idx[0], idx[-1])

phi = np.unwrap(np.angle(corr[idx]))

t_full = np.arange(ppifg)
t_a = t_full[idx_c - 1000 : idx_c + 1000][idx]
polyfit = np.polyfit(t_a, phi, deg=1)
p = np.poly1d(polyfit)(t_full)

data_corr = data.astype(complex)
for n, igm in enumerate(tqdm(data)):
    igm = igm - igm.mean()
    igm /= igm.max()
    data_corr[n] = igm * np.exp(-1j * p)

# %% ----- calculate cross-corelations ----------------------------------------
ref = data_corr[0]
amp = abs(ref)
amp -= amp.min()
amp /= amp.max()
(idx,) = np.where(amp > np.exp(-1))
idx = np.arange(idx[0], idx[-1])
window = (idx[-1] - idx[0]) * 5
ref = ref[abs(ref).argmax() - window : abs(ref).argmax() + window]

shift_grid = np.linspace(-50, 50, 512)
shift_grid -= abs(shift_grid).min()  # include 0

corr = np.zeros_like(shift_grid, dtype=complex)
shift_c_k = np.zeros(N)
phi_k = np.zeros(N)
for n, igm in enumerate(tqdm(data_corr)):
    shift_coarse = center - abs(igm).argmax()

    igm = igm[abs(igm).argmax() - window : abs(igm).argmax() + window]

    corr[:] = 0
    for m, s in enumerate(shift_grid):
        igm_shift = shift_fft(igm, s)
        corr[m] = np.sum(ref * igm_shift.conj())

    shift_fine = shift_grid[abs(corr).argmax()]
    assert shift_fine > shift_grid[0]
    assert shift_fine < shift_grid[-1]
    shift_c_k[n] = shift_coarse + shift_fine

    phi_k[n] = np.angle(corr[abs(corr).argmax()])

# %% ----- apply carrier phase correction -------------------------------------
tau_k = np.arange(N) * ppifg + center - shift_c_k
spl_phi_c = InterpolatedUnivariateSpline(tau_k, np.unwrap(phi_k))
start = 0
for n, igm in enumerate(tqdm(data_corr)):
    p = spl_phi_c(np.arange(start, start + ppifg))
    data_corr[n] = igm * np.exp(1j * p)  # p is the correction phase

    start += ppifg

# %% ----- correct centerburst timing -----------------------------------------
spl_mode_num = InterpolatedUnivariateSpline(tau_k, np.arange(N))
spl_tau_k = InterpolatedUnivariateSpline(np.arange(N), tau_k)

fig, ax = plt.subplots(1, 1)
for n, igm in enumerate(tqdm(data_corr)):
    if n == 0:
        start = 0
    else:
        start = int(spl_tau_k(n - 0.6))

    if n == N - 1:
        end = data.size
    else:
        end = int(spl_tau_k(n + 0.6))

    mode_number = spl_mode_num(np.arange(start, end))
    spl_r = interp1d(
        mode_number,
        data_corr.flat[start:end].real,
        bounds_error=False,
        fill_value=0,
        kind="linear",
    )
    spl_i = interp1d(
        mode_number,
        data_corr.flat[start:end].imag,
        bounds_error=False,
        fill_value=0,
        kind="linear",
    )

    real = spl_r(np.linspace(n - 0.5, n + 0.5, ppifg))
    imag = spl_i(np.linspace(n - 0.5, n + 0.5, ppifg))
    igm_final = real + 1j * imag

    data_corr[n] = igm_final

    ax.plot(igm_final[center - 500 : center + 500].real)
    plt.pause(0.001)
