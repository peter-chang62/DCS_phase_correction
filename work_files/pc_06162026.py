# %% -----
import sys

sys.path.append("../")
import numpy as np
import matplotlib.pyplot as plt
import clipboard
from numpy.fft import rfft, irfft, fftshift, ifftshift, rfftfreq, fft, ifft, fftfreq
from scipy.constants import c
from tqdm import tqdm
import ipdb
from pc_module import reshape_data, remove_carrier, phase_correct


# %% --------------------------------------------------------------------------
path = r"/Volumes/Peter SSD 2/Chi 3/06-16-2026/"
files = [
    path + "batch_2/2026-06-16T12-12-40_ch1.npy",
    path + "batch_2/2026-06-16T12-17-02_ch1.npy",
    path + "batch_2/2026-06-16T12-17-45_ch1.npy",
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
window_centerburst = 1000

# %% --------------------------------------------------------------------------
data_1 = np.load(files[0], "r")
data_2 = np.load(files[1], "r")
data_3 = np.load(files[2], "r")

step = 25 * ppifg
igm_avg = np.zeros(ppifg, dtype=complex)

iteration = 0
fig, ax = plt.subplots(1, 3, figsize=np.array([13.01, 4.8]))
ax_ = ax[2].twinx()

initialized = False
for data in [data_1, data_2, data_3]:
    h = 0
    done = False
    while not done:
        chunk = data[h : h + step]
        chunk = reshape_data(chunk, ppifg)

        chunk, p0 = remove_carrier(
            data=chunk,
            window_centerburst=window_centerburst,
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
        if h > data.size:
            done = True

        initialized = True

        print(h / data.size)

# %% --------------------------------------------------------------------------
p = np.poly1d(p0_ref)(np.arange(ppifg))
y = igm_avg * np.exp(1j * p)
y = y.real

# np.save("average_igm", y)

resolution = .05 * c * 100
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
plt.plot(nu_opt / c / 100, abs(ft), ".", markersize=.5, alpha=0.5)
ax.plot(nu_opt_a / c / 100, abs(ft_a))
ax.set_xlabel("wavenumber ($cm^{-1}$)")
fig.tight_layout()
