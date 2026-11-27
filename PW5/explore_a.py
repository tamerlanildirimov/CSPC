import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, spectrogram

v_p = 6.2  # km/s
v_s = 3.6  # km/s

d = pd.read_csv("data/seismogram_A.csv")
t = d["time_s"].to_numpy()
Z = d["Z"].to_numpy()
N = d["N"].to_numpy()
E = d["E"].to_numpy()
fs = 1.0 / (t[1] - t[0])
n_samples = len(t)

print(f"=== Step 1: Record info ===")
print(f"Samples: {n_samples}, duration: {t[-1] - t[0]:.2f} s, fs: {fs:.2f} Hz")
print(f"Peak abs (mm/s): Z={np.max(np.abs(Z))*1e3:.4f}, N={np.max(np.abs(N))*1e3:.4f}, E={np.max(np.abs(E))*1e3:.4f}")

# Step 1 plots (in mm/s)
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 6.5))
for ax, ch, label in zip(axes, [Z, N, E], ["Z (mm/s)", "N (mm/s)", "E (mm/s)"]):
    ax.plot(t, ch * 1e3, lw=0.7)
    ax.set_ylabel(label)
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel("Time (s)")
axes[0].set_title("Seismogram A — Three Channels")
plt.tight_layout()
plt.savefig("step1_channels.png", dpi=150)
plt.close()

mask_60 = t <= 60.0
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 6.5))
for ax, ch, label in zip(axes, [Z, N, E], ["Z (mm/s)", "N (mm/s)", "E (mm/s)"]):
    ax.plot(t[mask_60], ch[mask_60] * 1e3, lw=0.8)
    ax.set_ylabel(label)
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel("Time (s)")
axes[0].set_title("Seismogram A — First 60 s (Quiet Window)")
plt.tight_layout()
plt.savefig("step1_first60s.png", dpi=150)
plt.close()

# Step 2: FFT & Spectrum
X_z = np.fft.fft(Z)
freqs = np.fft.fftfreq(n_samples, d=1.0 / fs)
amp_z = np.abs(X_z) / n_samples * 2.0

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(np.arange(n_samples), amp_z, lw=0.7)
axes[0].set_xlabel("FFT bin index")
axes[0].set_ylabel("Amplitude (m/s)")
axes[0].set_title("Z Spectrum vs Array Index")
axes[0].grid(True, alpha=0.3)

axes[1].plot(freqs, amp_z, lw=0.7)
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Amplitude (m/s)")
axes[1].set_title("Z Spectrum vs fftfreq")
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("step2a_fft_index_vs_freq.png", dpi=150)
plt.close()

pos = freqs > 0
X_q = np.fft.fft(Z[mask_60])
f_q = np.fft.fftfreq(np.sum(mask_60), d=1.0 / fs)
amp_q = np.abs(X_q) / np.sum(mask_60) * 2.0
pos_q = f_q > 0

fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.loglog(freqs[pos], amp_z[pos], label="Full record", alpha=0.85, lw=0.9)
ax.loglog(f_q[pos_q], amp_q[pos_q], label="Quiet first 60 s", alpha=0.85, lw=0.9)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Amplitude (m/s)")
ax.set_title("Z Amplitude Spectrum (Log-Log, Positive Frequencies)")
ax.legend()
ax.grid(True, which="both", alpha=0.25)
plt.tight_layout()
plt.savefig("step2b_spectrum_loglog.png", dpi=150)
plt.close()

# Step 3: Inverse FFT & Manual Band-pass filter
recon_ok = np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z)
print(f"\n=== Step 3: IFFT check & Bandpass ===")
print(f"np.allclose(ifft(fft(Z)).real, Z): {recon_ok}")

def bandpass(x, fs_val, a, b):
    spec = np.fft.fft(x)
    f_arr = np.fft.fftfreq(len(x), d=1.0 / fs_val)
    filtered_spec = spec.copy()
    filtered_spec[(np.abs(f_arr) < a) | (np.abs(f_arr) > b)] = 0.0
    return np.fft.ifft(filtered_spec).real

z_filt = bandpass(Z, fs, 0.5, 10.0)
n_filt = bandpass(N, fs, 0.5, 10.0)
e_filt = bandpass(E, fs, 0.5, 10.0)
z_removed = Z - z_filt

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(t, z_removed * 1e3, lw=0.7)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Removed Z (mm/s)")
ax.set_title("Removed Signal on Z (Outside 0.5–10 Hz)")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("step3c_removed_signal.png", dpi=150)
plt.close()

# Step 4: Envelopes
def envelope(x, win_s, fs_val):
    w = max(1, int(round(win_s * fs_val)))
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")

env_z_005 = envelope(z_filt, 0.05, fs)
env_z_05 = envelope(z_filt, 0.5, fs)
env_z_50 = envelope(z_filt, 5.0, fs)
h_filt = np.sqrt(n_filt**2 + e_filt**2)
env_h_05 = envelope(h_filt, 0.5, fs)

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(t, env_z_005 * 1e3, label="Z env (0.05 s)", alpha=0.65, lw=0.8)
ax.plot(t, env_z_05 * 1e3, label="Z env (0.5 s)", lw=1.2)
ax.plot(t, env_z_50 * 1e3, label="Z env (5.0 s)", lw=1.4)
ax.plot(t, env_h_05 * 1e3, label="Horiz env (0.5 s)", lw=1.1)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Envelope (mm/s)")
ax.set_title("Envelopes with Different Window Lengths")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("step4_envelopes.png", dpi=150)
plt.close()

# Step 5: Arrival times (t_P, t_S) & peak
idx_p = int(np.argmax(env_z_05 > 0.05 * np.max(env_z_05)))
t_p = float(t[idx_p])

after_s_mask = t >= (t_p + 2.0)
s_candidates = np.where(after_s_mask & (env_h_05 > 0.10 * np.max(env_h_05)))[0]
idx_s = int(s_candidates[0]) if len(s_candidates) > 0 else int(np.argmax(env_h_05))
t_s = float(t[idx_s])

peaks, _ = find_peaks(env_h_05)
idx_max_env = int(peaks[np.argmax(env_h_05[peaks])]) if len(peaks) > 0 else int(np.argmax(env_h_05))
t_max_env = float(t[idx_max_env])

print(f"\n=== Step 5: Arrivals ===")
print(f"t_P = {t_p:.2f} s, t_S = {t_s:.2f} s, (t_S - t_P) = {t_s - t_p:.2f} s")
print(f"Time of max horizontal envelope = {t_max_env:.2f} s")

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 6.5))
for ax, ch, label in zip(axes, [Z, N, E], ["Z (mm/s)", "N (mm/s)", "E (mm/s)"]):
    ax.plot(t, ch * 1e3, lw=0.7)
    ax.axvline(t_p, color="green", linestyle="--", label="t_P" if label.startswith("Z") else "")
    ax.axvline(t_s, color="red", linestyle="--", label="t_S" if label.startswith("Z") else "")
    ax.axvline(t_max_env, color="orange", linestyle=":", label="Max horiz env" if label.startswith("Z") else "")
    ax.set_ylabel(label)
    ax.grid(True, alpha=0.3)
axes[0].legend(loc="upper right")
axes[-1].set_xlabel("Time (s)")
axes[0].set_title("Arrivals on Seismogram A")
plt.tight_layout()
plt.savefig("step5_arrivals.png", dpi=150)
plt.close()

# Step 6: Distance R & origin time
factor = (1.0 / v_s) - (1.0 / v_p)
R_km = (t_s - t_p) / factor
dR_1s = 1.0 / factor
t_origin = t_p - (R_km / v_p)

print(f"\n=== Step 6: Distance & Origin Time ===")
print(f"R = {R_km:.2f} km, delta_R for 1s uncertainty in t_S = +/-{dR_1s:.2f} km")
print(f"Origin time (t_P - R/v_P) = {t_origin:.2f} s")

# Step 7: Spectrogram up to 10 Hz
f_sp, ts_sp, S_sp = spectrogram(Z, fs=fs, nperseg=256)
f_mask = f_sp <= 10.0

fig, ax = plt.subplots(figsize=(8.5, 4.5))
pcm = ax.pcolormesh(ts_sp, f_sp[f_mask], 10.0 * np.log10(S_sp[f_mask, :] + 1e-30), shading="auto")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Frequency (Hz)")
ax.set_title("Spectrogram of Raw Z (0–10 Hz)")
plt.colorbar(pcm, ax=ax, label="Power (dB)")
plt.tight_layout()
plt.savefig("step7_spectrogram.png", dpi=150)
plt.close()

# Step 8: PGV & Magnitude
pgv_cm_s = float(np.max(np.sqrt(N**2 + E**2)) * 100.0)  # m/s -> cm/s
M = (np.log10(pgv_cm_s) + np.log10(R_km) + 1.0) / 0.55

print(f"\n=== Step 8: PGV & Magnitude ===")
print(f"PGV = {pgv_cm_s:.6f} cm/s, Magnitude M = {M:.2f}")
