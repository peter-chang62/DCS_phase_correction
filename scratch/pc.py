import numpy as np
import matplotlib.pyplot as plt
import clipboard
from numpy.fft import rfft, irfft, fftshift, ifftshift, rfftfreq
from scipy.signal import hilbert
from scipy.constants import c
from tqdm import tqdm
from scipy.optimize import minimize, Bounds
from scipy.interpolate import InterpolatedUnivariateSpline

# %% --------------------------------------------------------------------------
files = [
    "batch_2/2026-06-16T12-12-40_ch1.npy",
    "batch_2/2026-06-16T12-17-02_ch1.npy",
    "batch_2/2026-06-16T12-17-45_ch1.npy",
]

data = np.load(files[0])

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
N = data.shape[0]

# %% --------------------------------------------------------------------------
# remove the linear phase to push everything to baseband
igm = data[0]
igm_a = igm[center - 50 : center + 50]
igm_analytic = hilbert(igm_a)
phase = np.unwrap(np.angle(igm_analytic))
# plt.plot(phase)  #  make sure to catch just the linear part
t = np.arange(-center, center)
polyfit = np.polyfit(t[center - 50 : center + 50], phase, deg=1)
p = np.poly1d(polyfit)(t)

data_corr = data.astype(complex)
for n, i in enumerate(tqdm(data)):
    data_corr[n] *= np.exp(-1j * p)

# %% --------------------------------------------------------------------------
# calculate the tau_k, phi_k from the cross-correlation
ref = data_corr[0]
ref = ref[ref.argmax() - 1000 : ref.argmax() + 1000]
ref = ref / ref.max()

phi_c = np.zeros(N)
shift_c = np.zeros(N)
for n, igm in enumerate(tqdm(data_corr)):
    shift = center - igm.argmax()

    igm = igm[igm.argmax() - 1000 : igm.argmax() + 1000]
    igm = igm / igm.max()

    corr = np.correlate(ref, igm, mode="same")
    idx = np.argmax(abs(corr))

    phi_c[n] = np.angle(corr[idx])  # record phase

    shift += idx - igm.size // 2  # record shift
    shift_c[n] = shift

tau_k = np.arange(N) * ppifg + center - shift_c
phi_zpd = 2 * np.pi * np.arange(N)

polyfit = np.polyfit(tau_k, phi_zpd, deg=1)
linear_phase = np.poly1d(polyfit)(tau_k)
dphi_r = phi_zpd - linear_phase

# %% --------------------------------------------------------------------------
# apply the correction for phi_k
spl_phi_c = InterpolatedUnivariateSpline(tau_k, np.unwrap(phi_c))
start = 0
for n, igm in enumerate(tqdm(data_corr)):
    data_corr[n] *= np.exp(1j * spl_phi_c(np.arange(start, start + ppifg)))
    start += ppifg
