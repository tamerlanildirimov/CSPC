# PW3 — Statistical Analysis & Confounding

## Datasets & Sources
- **Heart Disease Cleveland (`heart.csv`)**: Cleveland Heart Disease dataset (303 rows, 14 columns), downloaded from Kaggle (`Heart Disease Cleveland`).
- **Chemicals & Cancer (`chemicals_cancer.csv`)**: provided via Moodle Lab 3 (`1000` rows, columns: `benzene`, `cadmium`, `pollution_index`, `age`, `malignancy`).

## Session 1: Distributions & Normality (`session1.py`)
- Checked summary statistics and Shapiro–Wilk normality test ($\alpha = 0.05$) for continuous variables (`age`, `chol`, `trestbps`, `thalach`):
  - `age`: $W = 0.9865$, $p = 0.006069$ (not normal by Shapiro–Wilk; roughly symmetric around $\approx 54.4$, $\text{SD} \approx 9.0$)
  - `chol`: $W = 0.9473$, $p = 5.912 \times 10^{-9}$ (not normal; right-skewed up to $564$)
  - `trestbps`: $W = 0.9665$, $p = 1.802 \times 10^{-6}$ (not normal; slightly right-skewed)
  - `thalach`: $W = 0.9765$, $p = 6.996 \times 10^{-5}$ (not normal; left-skewed / asymmetric)
- Saved distribution plots to `distributions.png`.

## Session 2: Group Comparisons, Correlation & Confounding (`session2.py`)

### Task 4: `thalach` by `target`
- `target = 0` ($n = 164$): mean $= 158.38$ ($\text{SEM} = 1.50$), median $= 161.0$.
- `target = 1` ($n = 139$): mean $= 139.26$ ($\text{SEM} = 1.92$), median $= 142.0$.
- Mann–Whitney $U = 16989.5$, $p = 1.861 \times 10^{-13}$ (Welch's $t = 7.858$, $p = 9.106 \times 10^{-14}$).
- Saved plot to `thalach_by_target.png`.

### Task 5: `age` vs `thalach`
- Spearman $\rho = -0.3916$, $p = 5.51 \times 10^{-12}$ (Pearson $r = -0.3939$, $p = 1.109 \times 10^{-12}$), indicating a moderate negative association between age and maximum heart rate.
- Saved plot to `age_vs_thalach.png`.

### Task 6: Naive Associations with `malignancy` (`chemicals_cancer.csv`)
- `benzene`: Pearson $r = 0.3847$ ($p = 1.276 \times 10^{-36}$), Spearman $\rho = 0.3765$ ($p = 4.956 \times 10^{-35}$).
- `cadmium`: Pearson $r = 0.8800$ ($p \approx 0$), Spearman $\rho = 0.8849$ ($p \approx 0$).

### Task 7: Controlling for Confounding (`40 < pollution_index < 60`, $n = 199$)
- `benzene`: Pearson $r = 0.7016$ ($p = 8.078 \times 10^{-31}$), Spearman $\rho = 0.7093$ ($p = 9.726 \times 10^{-32}$).
- `cadmium`: Pearson $r = 0.3157$ ($p = 5.569 \times 10^{-6}$), Spearman $\rho = 0.2972$ ($p = 2.016 \times 10^{-5}$).
- Restricting `pollution_index` shows that `pollution_index` acts as a confounder: the naive association for `cadmium` drops substantially once pollution is controlled, while the `benzene`–`malignancy` relationship becomes stronger within the restricted band.

### Bonus: Class Balance & Shannon Entropy
- `target` proportions: `0` $= 0.541254$, `1` $= 0.458746$.
- Shannon entropy: $0.9951\text{ bits}$ (out of $\log_2(2) = 1.0000\text{ bit}$), showing nearly balanced classes.
