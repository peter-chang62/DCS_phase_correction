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
import ipdb


def shift_fft(x, d):
    """
    shift an array x by sample size d
    """
    ft = fft(ifftshift(x))
    ft *= np.exp(-1j * 2 * np.pi * fftfreq(x.size) * d)
    return fftshift(ifft(ft))


def reshape_data(data, ppifg):
    center = ppifg // 2
    start = data[:ppifg].argmax()
    start = start - center if start > center else start + center
    data = data[start:]
    data = data[: (data.size // ppifg) * ppifg]
    data.resize((data.size // ppifg, ppifg))
    return data


def remove_carrier(data, window_guess, polyfit=None):
    ppifg = data.shape[1]

    # %% ----- remove the carrier ---------------------------------------------
    if polyfit is None:
        ref = data[0]
        idx_c = ref.argmax()
        ref = ref[idx_c - window_guess : idx_c + window_guess]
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
        t_a = t_full[idx_c - window_guess : idx_c + window_guess][idx]
        polyfit = np.polyfit(t_a, phi, deg=1)

    else:
        assert polyfit.size == 2

    t_full = np.arange(ppifg)
    p = np.poly1d(polyfit)(t_full)

    data_dc = data.astype(complex)
    for n, igm in enumerate(tqdm(data)):
        igm = igm - igm.mean()
        igm /= igm.max()
        data_dc[n] = igm * np.exp(-1j * p)
    return data_dc, polyfit


def phase_correct(data_dc, ppifg_output, ref=None, ax=None):
    # %% ----- calculate cross-corelations ------------------------------------
    ppifg = data_dc.shape[1]
    center = ppifg // 2
    N = data_dc.shape[0]

    if ref is None:
        ref = data_dc[0]
    else:
        assert ref.size == data_dc.shape[1]

    amp = abs(ref)
    amp -= amp.min()
    amp /= amp.max()
    (idx,) = np.where(amp > np.exp(-1))
    idx = np.arange(idx[0], idx[-1])
    window = (idx[-1] - idx[0]) * 10
    ref = ref[abs(ref).argmax() - window : abs(ref).argmax() + window]

    shift_grid = np.linspace(-50, 50, 512)
    shift_grid -= abs(shift_grid).min()  # include 0

    corr = np.zeros_like(shift_grid, dtype=complex)
    shift_c_k = np.zeros(N)
    phi_k = np.zeros(N)
    for n, igm in enumerate(tqdm(data_dc)):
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

    # %% ----- apply carrier phase correction ---------------------------------
    tau_k = np.arange(N) * ppifg + center - shift_c_k
    spl_phi_c = InterpolatedUnivariateSpline(tau_k, np.unwrap(phi_k))
    start = 0
    for n, igm in enumerate(tqdm(data_dc)):
        p = spl_phi_c(np.arange(start, start + ppifg))
        data_dc[n] = igm * np.exp(1j * p)  # p is the correction phase

        start += ppifg

    # %% ----- correct centerburst timing -------------------------------------
    spl_mode_num = InterpolatedUnivariateSpline(tau_k, np.arange(N))
    spl_tau_k = InterpolatedUnivariateSpline(np.arange(N), tau_k)

    if ax is None:
        fig, ax = plt.subplots(1, 1)
    igm_avg = np.zeros(ppifg_output, dtype=complex)
    for n, igm in enumerate(tqdm(data_dc)):
        if n == 0:
            start = 0
        else:
            start = int(spl_tau_k(n - 0.6))

        if n == N - 1:
            end = data_dc.size
        else:
            end = int(spl_tau_k(n + 0.6))

        mode_number = spl_mode_num(np.arange(start, end))
        spl_r = interp1d(
            mode_number,
            data_dc.flat[start:end].real,
            bounds_error=False,
            fill_value=0.0,
            kind="linear",
        )
        spl_i = interp1d(
            mode_number,
            data_dc.flat[start:end].imag,
            bounds_error=False,
            fill_value=0.0,
            kind="linear",
        )

        real = spl_r(np.linspace(n - 0.5, n + 0.5, ppifg_output))
        imag = spl_i(np.linspace(n - 0.5, n + 0.5, ppifg_output))
        igm_final = real + 1j * imag

        igm_avg = (igm_avg * n + igm_final) / (n + 1)

        ax.plot(igm_final[center - 500 : center + 500].real)
        plt.pause(0.001)

    return igm_avg, shift_c_k, phi_k


# %% --------------------------------------------------------------------------
files = [
    "batch_2/2026-06-16T12-12-40_ch1.npy",
    "batch_2/2026-06-16T12-17-02_ch1.npy",
    "batch_2/2026-06-16T12-17-45_ch1.npy",
]

# %% --------------------------------------------------------------------------
# data = np.load(files[0], "r")
# (ppifg,) = (data > 1000).nonzero()
# ppifg = np.diff(ppifg)
# ppifg = ppifg[ppifg > 1e6]
# ppifg = int(np.round(ppifg.mean()))
# ppifg = ppifg if ppifg % 2 == 0 else ppifg + 1
# center = ppifg // 2

ppifg = 5861652

# %% --------------------------------------------------------------------------
data_1 = np.load(files[0], "r")
data_2 = np.load(files[1], "r")
data_3 = np.load(files[2], "r")

step = 25 * ppifg
igm_avg = np.zeros(ppifg, dtype=complex)

h = 0
iteration = 0
done = False
fig, ax = plt.subplots(1, 3, figsize=np.array([13.01, 4.8]))
ax_ = ax[2].twinx()

initialized = False
while not done:
    chunk = data_1[h : h + step]
    chunk = reshape_data(chunk, ppifg)

    chunk, p0 = remove_carrier(
        data=chunk,
        window_guess=1000,
        polyfit=None if not initialized else p0_ref,
    )
    if not initialized:
        p0_ref = p0
        # found this is better than making ref the running average
        ref = chunk[0]

    ax[0].clear()
    igm, shift, phi = phase_correct(
        data_dc=chunk,
        ppifg_output=ppifg,
        ref=None if not initialized else ref,
        ax=ax[0],
    )
    igm_avg = (igm_avg * iteration + igm) / (iteration + 1)

    ax[1].clear()
    ax[2].clear()
    ax_.clear()
    ax[1].plot(igm_avg.real[ppifg // 2 - 500 : ppifg // 2 + 500], "k")
    ax[2].plot(shift)
    ax_.plot(np.unwrap(phi), "C1")
    plt.pause(0.001)

    iteration += 1
    h += step
    if h > data_1.size:
        done = True

    initialized = True

    print(h / data_1.size)

# %% --------------------------------------------------------------------------
p = np.poly1d(p0_ref)(np.arange(ppifg))
y = igm_avg * np.exp(1j * p)
y = y.real

resolution = 0.05 * c * 100
factor = resolution / 100e6
center = ppifg // 2
window = int(ppifg // factor)
y_a = y[center - window // 2 : center + window // 2]
ft = rfft(ifftshift(y))
ft_a = rfft(ifftshift(y_a))

nu_rf = rfftfreq(ppifg, 1 / 100e6)
nu_opt = nu_rf * ppifg

nu_rf_a = rfftfreq(window, 1 / 100e6)
nu_opt_a = nu_rf_a * ppifg

fig, ax = plt.subplots(1, 1)
# plt.plot(nu_opt / c / 100, abs(ft))
ax.plot(nu_opt_a / c / 100, abs(ft_a))
ax.set_xlabel("wavenumber ($cm^{-1}$)")
fig.tight_layout()
