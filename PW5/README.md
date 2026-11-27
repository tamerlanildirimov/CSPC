# PW5 — Signal Processing: Where Was the Earthquake, and How Strong?

## Overview & Parameters
- **Channels**: `Z` (vertical), `N` (north-south), `E` (east-west), ground velocity in `m/s` (plotted in `mm/s` in exploratory figures), sampling rate `fs = 1 / (t[1] - t[0])` (`100 Hz`).
- **Wave speeds**: $v_P = 6.2\text{ km/s}$, $v_S = 3.6\text{ km/s}$.
- **Band-pass filter**: `0.5–10 Hz`; **envelope window**: `0.5 s` (with comparisons at `0.05 s` and `5 s` on `Z`).

---

## Steps 1–8 on `seismogram_A.csv`

### 1. Looking at the Record
- **Figures**: `step1_channels.png` and `step1_first60s.png`.
- **Observations**: The early, weaker shaking (P-wave) appears most clearly on the vertical channel `Z`, while the later, stronger shaking (S-wave and later wave train) has larger amplitude on the horizontal channels `N` and `E`. Zooming into the first `60 s` shows that the station is not completely dead-quiet: small background microseism/ambient vibrations are already present before the earthquake arrives.

### 2. Spectrum (`fft` and `fftfreq`)
- **Figures**: `step2a_fft_index_vs_freq.png` and `step2b_spectrum_loglog.png`.
- **Why `fftfreq` and symmetry around `0 Hz`**: `np.fft.fft` indexes bins from `0` to `N - 1`; `np.fft.fftfreq(N, d=1/fs)` maps those bins to physical frequencies in Hz (positive frequencies up to Nyquist `fs/2` and negative frequencies for the second half). For a real-valued signal, the Fourier transform has Hermitian symmetry ($X[-k] = X^*[k]$), so its magnitude $|X|$ is mirrored around `0 Hz`.
- **Quiet window vs full record (log-log)**: The first `60 s` captures background noise—strongest in low-frequency microseism bands (around sub-Hz / ~`0.1–0.5 Hz`, driven by ocean swell/waves hitting coasts) and high-frequency cultural/instrumental noise. The earthquake adds most of its energy in the intermediate seismic band roughly around `0.5–10 Hz`.

### 3. Inverse FFT (`ifft`) and Manual Band-Pass Filter
- **Figure**: `step3c_removed_signal.png`.
- **Why `np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z)` matters**: Filtering in the frequency domain assumes we can transform to frequency space, zero out unwanted frequencies, and transform back without distortion; verifying exact reconstruction confirms our `fft`/`ifft` scaling, indexing, and real-part extraction are consistent.
- **Why `0.5 Hz` and `10 Hz` cut-offs**: `0.5 Hz` suppresses strong low-frequency microseism/baseline drift, while `10 Hz` removes higher-frequency noise above the main body-wave seismic energy band.
- **What was removed (`z_removed`)**: Mostly slow low-frequency microseism oscillations and out-of-band noise outside `0.5–10 Hz`.

### 4. Envelopes & Window Length
- **Figure**: `step4_envelopes.png`.
- **Window trade-off**: A window that is **too short** (`0.05 s`) is spiky and follows individual wave cycles/noise fluctuations, making threshold crossings noisy. A window that is **too long** (`5 s`) smears sharp wave onsets backward and forward in time, delaying apparent arrival times and blurring peaks. A `0.5 s` window balances smoothing with temporal sharpness.

### 5. Arrival Times ($t_P$, $t_S$) vs Peak Envelope
- **Figure**: `step5_arrivals.png`.
- **Why arrival time is the onset, not the maximum**: $t_P$ marks when P-wave energy first rises above background on `Z` (`> 5%` of max envelope), and $t_S$ marks when S-wave energy starts on the horizontal envelope (`> 10%` of max after $t_P + 2\text{ s}$). Using the maximum amplitude instead of the onset gives a wrong travel-time difference $(t_S - t_P)$ because peak shaking occurs later in the wave train due to source duration, scattering, and multi-path interference—which would bias distance $R$.

### 6. Distance $R$ and Origin Time
- Using $R = \frac{t_S - t_P}{\frac{1}{v_S} - \frac{1}{v_P}}$ and origin time $t_{\text{origin}} = t_P - \frac{R}{v_P}$:
  - A `1 s` uncertainty in $t_S$ shifts $R$ by $\Delta R = \frac{1\text{ s}}{\frac{1}{3.6} - \frac{1}{6.2}} \approx 8.59\text{ km}$.

### 7. Spectrogram (Raw `Z`, up to `10 Hz`)
- **Figure**: `step7_spectrogram.png`.
- **Wave phases & frequency content**: The P-wave arrives first with higher-frequency energy, followed by the stronger S-wave, and then later, slower surface waves carrying lower-frequency energy.
- **Advantage over a single step-2 spectrum**: A single FFT averages frequency content over the entire record and loses *when* each frequency arrives; the spectrogram shows how frequency content evolves over time as faster and slower wave packets pass the station.

### 8. PGV and Magnitude
- Computed $\text{PGV} = \max\sqrt{N^2 + E^2}$ in `cm/s` over the raw record and magnitude:
  $$M = \frac{\log_{10}(\text{PGV}[\text{cm/s}]) + \log_{10}(R[\text{km}]) + 1.0}{0.55}$$
- **Why $\log_{10} R$ is included & effect of omitting it**: Seismic waves spread geometrically and attenuate with distance $R$, so amplitude drops with distance. If you ignored $\log_{10} R$ and recorded the *same* earthquake twice as far away, the smaller ground motion would make the estimated magnitude look *smaller* (underestimated).
- **PGV increase for $+1.0$ magnitude unit at fixed $R$**: From the formula, increasing $M$ by `1.0` increases $\log_{10}(\text{PGV})$ by `0.55`, so $\text{PGV}$ increases by a factor of $10^{0.55} \approx 3.55\times$.

---

## Steps 9–10: Automated Pipeline (`analyse.py`, `report.py`, `Snakefile`)

### Summary Table (`results/events.csv` and `results/report.txt`)
- Generated automatically by `analyse.py` (`seismogram_A.csv` and `seismogram_B.csv`) and summarized into `results/report.txt` by `report.py` (which also identifies which earthquake was closer and which was stronger).

### Snakemake Behavior Answers
1. **Deleting `results/` and running `snakemake --cores 1`**: Rebuilds `results/events.csv` via `analyse` and `results/report.txt` via `report` (and finishes with `all`).
2. **Running `snakemake --cores 1` again**: Reports that nothing needs to be done because both target outputs exist and are up to date relative to their inputs.
3. **Changing only the summary wording in `report.py`**: Only `report` (and `all`) reruns; `analyse` is skipped because `results/events.csv` and its inputs (`data/seismogram_A.csv`, `data/seismogram_B.csv`, `analyse.py`) have not changed.
4. **Changing cut-off `b` in `analyse.py`**: `analyse` reruns because `analyse.py` is newer than `results/events.csv`, which updates `results/events.csv` and therefore triggers `report` (and `all`) downstream. This dependency cascade is desirable because changing signal processing in `analyse.py` invalidates `results/events.csv` and `results/report.txt`, whereas editing report wording in `report.py` should not needlessly recompute seismic analysis.
