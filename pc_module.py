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


def remove_carrier(data, window_centerburst, polyfit=None):
    ppifg = data.shape[1]

    # %% ----- remove the carrier ---------------------------------------------
    if polyfit is None:
        ref = data[0]
        idx_c = ref.argmax()
        ref = ref[idx_c - window_centerburst : idx_c + window_centerburst]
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
        t_a = t_full[idx_c - window_centerburst : idx_c + window_centerburst][idx]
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

        window_plot = (idx[-1] - idx[0]) * 10
        ax.plot(igm_final[center - window_plot : center + window_plot].real)
        plt.pause(0.001)

    return igm_avg, shift_c_k, phi_k
