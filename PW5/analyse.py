import os
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

V_P = 6.2  # km/s
V_S = 3.6  # km/s


def bandpass(x, fs_val, a=0.5, b=10.0):
    spec = np.fft.fft(x)
    freqs = np.fft.fftfreq(len(x), d=1.0 / fs_val)
    filtered = spec.copy()
    filtered[(np.abs(freqs) < a) | (np.abs(freqs) > b)] = 0.0
    return np.fft.ifft(filtered).real


def envelope(x, win_s, fs_val):
    w = max(1, int(round(win_s * fs_val)))
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


def analyse(csv_file):
    d = pd.read_csv(csv_file)
    t = d["time_s"].to_numpy()
    Z = d["Z"].to_numpy()
    N = d["N"].to_numpy()
    E = d["E"].to_numpy()
    fs = 1.0 / (t[1] - t[0])

    # Step 3: Band-pass filter (0.5 - 10 Hz)
    z_filt = bandpass(Z, fs, a=0.5, b=10.0)
    n_filt = bandpass(N, fs, a=0.5, b=10.0)
    e_filt = bandpass(E, fs, a=0.5, b=10.0)

    # Step 4: Envelopes (0.5 s window)
    env_z = envelope(z_filt, 0.5, fs)
    h_filt = np.sqrt(n_filt**2 + e_filt**2)
    env_h = envelope(h_filt, 0.5, fs)

    # Step 5: P and S arrivals + peak time of horizontal envelope
    idx_p = int(np.argmax(env_z > 0.05 * np.max(env_z)))
    t_p = float(t[idx_p])

    after_s = t >= (t_p + 2.0)
    s_indices = np.where(after_s & (env_h > 0.10 * np.max(env_h)))[0]
    idx_s = int(s_indices[0]) if len(s_indices) > 0 else int(np.argmax(env_h))
    t_s = float(t[idx_s])

    peaks, _ = find_peaks(env_h)
    idx_peak = int(peaks[np.argmax(env_h[peaks])]) if len(peaks) > 0 else int(np.argmax(env_h))
    t_peak_h = float(t[idx_peak])

    # Step 6: Distance R (km) and origin time (s)
    r_km = float((t_s - t_p) / ((1.0 / V_S) - (1.0 / V_P)))
    t_origin = float(t_p - (r_km / V_P))

    # Step 7 note: spectrogram computed on raw Z up to 10 Hz during exploratory step

    # Step 8: PGV (cm/s) from raw horizontal motion and magnitude M
    pgv_cm_s = float(np.max(np.sqrt(N**2 + E**2)) * 100.0)
    magnitude = float((np.log10(pgv_cm_s) + np.log10(r_km) + 1.0) / 0.55)

    return {
        "event": os.path.basename(csv_file),
        "t_p_s": round(t_p, 3),
        "t_s_s": round(t_s, 3),
        "t_peak_h_s": round(t_peak_h, 3),
        "R_km": round(r_km, 2),
        "t_origin_s": round(t_origin, 2),
        "PGV_cm_s": round(pgv_cm_s, 5),
        "M": round(magnitude, 2),
    }


def main():
    os.makedirs("results", exist_ok=True)
    rows = [
        analyse("data/seismogram_A.csv"),
        analyse("data/seismogram_B.csv"),
    ]
    df_out = pd.DataFrame(rows)
    df_out.to_csv("results/events.csv", index=False)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
