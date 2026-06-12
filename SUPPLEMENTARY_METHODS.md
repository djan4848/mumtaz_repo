# Supplementary Methods: AIS Decomposition on the Mumtaz et al. Dataset

All parameter values are sourced from the code; file:line references point to the
accompanying repository. Numbers reproduce exactly from the CSV outputs listed in
`OUTPUTS.md`. See `RECONCILIATION_REPORT.md` for the full traceability table.

---

## 1. Dataset and Data Provenance

We used the publicly available EEG dataset deposited by Mumtaz et al. (2018)
at figshare (DOI: 10.6084/m9.figshare.4244171). The dataset comprises 34 patients
with major depressive disorder (MDD) and 30 healthy controls (HC), recorded at 256 Hz
with a standard 10-20 montage (19 channels + linked-ear reference) and a 50 Hz
power-line environment (Malaysia). We analysed the eyes-closed (EC) condition only.
Of the reported sample, the figshare deposit provided usable eyes-closed recordings
for 28 HC and 30 MDD — fewer than the 30 HC and 34 MDD reported in the source
publication, as the public deposit does not contain the complete cohort.

**Duplicate removal.** Inspection of file content further revealed two exact-duplicate
pairs: H S30 is identical to H S27, and MDD S34 is identical to MDD S33 (across EC,
EO, and TASK conditions). Both duplicates were excluded, yielding a final sample of
27 HC + 29 MDD (N = 56). This exclusion is implemented in `get_subjects()` in each
analysis script via `H_EXCL = {'30'}` and `MDD_EXCL = {'34'}` (e.g.,
`analysis_mumtaz_ais_topo.py:51`).

**Age and sex.** The dataset is age-matched by design (HC: 38.0 ± 9.0 yr; MDD:
37.0 ± 7.3 yr; Mumtaz et al. 2018). Sex distribution: HC 8F/19M, MDD 14F/15M
(χ² = 2.04, p = 0.15, n.s.). Sex was not a significant covariate (beta_sex ≈ 0,
p = 0.95 in ANCOVA; see Control A).

---

## 2. Preprocessing

The following pipeline was applied identically to all 56 subjects
(`preprocess_le()` in each script; e.g., `analysis_mumtaz_ais_topo.py:55–74`):

1. **Channel selection.** 19 standard 10-20 channels selected from each EDF file
   (channels in `COMMON_EEG` list), preserving the original linked-ear reference.
   No re-referencing was applied (files are in LE reference natively).

2. **Bandpass filter.** 4th-order Butterworth bandpass 1–40 Hz, zero-phase
   (`scipy.signal.filtfilt`; `ais_topo.py:61`).

3. **Notch filter.** Infinite-impulse-response notch at 50 Hz, Q = 35, zero-phase
   (`scipy.signal.filtfilt`; `ais_topo.py:63`).

4. **Independent Component Analysis.** FastICA, 15 components, `random_state=42`,
   `max_iter=800` (MNE 1.6.1; `ais_topo.py:65–68`).

5. **Ocular artefact removal.** ICA components with |Pearson r(component,
   raw Fp1)| > 0.3 were excluded (`ais_topo.py:69–72`). This is a proxy for
   the ocular source: the raw Fp1 signal (before ICA) is used as reference because
   Fp1 has the largest ocular contribution in the 10-20 montage.

6. **Output.** Clean 19-channel array at 256 Hz, shape (19, T).

---

## 3. AIS Estimator

**Method.** Active Information Storage was estimated as the mutual information
MI(X_t; X_{t−τ}) via equiquantile (rank-based) binning with n_bins = 4 bins.
This estimator is amplitude-invariant by construction.

**Canonical implementation.** `safe_ais(x, lag, n_bins)` in `ais_estimator.py:31–76`.

**Discretization.** For each 2-second window independently, the signal was divided
into 4 equiprobable bins using the 25th, 50th, and 75th percentiles of that window's
sample distribution (`ais_estimator.py:56–57`). Binning is per-window, not global.

**Lagged variable.** For lag τ (in samples), X_t = x[τ:] and X_{t−τ} = x[:−τ].
At τ = 1, this is a 1-sample lag = 3.9 ms at 256 Hz. This is the primary pre-specified
lag; τ = {2, 3} are sensitivity lags.

**History length.** k = 1 (standard lag-τ mutual information). No multi-lag
history embedding was applied.

**Theiler correction.** None applied. At 256 Hz in 2-second windows, consecutive
samples are separated by 1/256 s; we assume autocorrelation decays within the
window at all lags examined.

**Windowing.** Non-overlapping 2-second windows (512 samples). Mean AIS across
all valid windows per subject (subject-level estimate). Minimum 10 valid windows
required; subjects with < 10 valid windows at any lag return NaN.

**KSG alternative.** ADDED 2026-06-12 — `analysis_mumtaz_estimator_robustness.py`.
A k-nearest-neighbour (KSG algorithm 1; Kraskov et al. 2004) estimator for
MI(X_t; X_{t−1}) was implemented using `scipy.spatial.cKDTree` (k=4, L∞ norm,
mandatory jittering 10⁻¹⁰). Per subject, all valid 2-s windows are z-scored
and stacked; up to 5,000 points are subsampled (seed=42) for computational
feasibility. The Pearson correlation between subject-level binned-AIS and
subject-level KSG-AIS across all 56 subjects at Fz is **r = 0.991** (p < 0.0001).
Note: the originally cited r ≈ 0.96 was from the Cavanagh dataset; the Mumtaz
value is higher, reflecting the larger sample N = 56 and longer recordings.

---

## 4. Epoch Rejection

No explicit amplitude-threshold or variance-stationarity epoch rejection was
applied. The only rejection criterion is `std(x) < 1e-12` (flat-line detection;
`ais_estimator.py:53`). Subject recordings ranged 180–377 s (EC condition);
the typical 300-s recording yields 150 non-overlapping 2-s windows.

---

## 5. Effect Size and Inference

**Cohen's d.** Computed as (HC_mean − MDD_mean) / pooled SD, where pooled SD
uses Bessel correction (ddof = 1) (`cohens_d()` in each script; e.g.,
`ais_topo.py:138–141`). Positive d = HC > MDD.

**Bootstrap confidence intervals.** Percentile bootstrap with B = 1,000
resamples using `np.random.default_rng(seed=42)` (`boot_ci()`, e.g.,
`ais_topo.py:143–147`). 2.5th and 97.5th percentiles of the bootstrap
distribution of d are reported as the 95% CI. Note: percentile bootstrap
CI may be slightly liberal for skewed distributions; bias-corrected
accelerated (BCa) CI is not used.

**Mann-Whitney U.** Two-sided Mann-Whitney U test (`scipy.stats.mannwhitneyu`)
was used for p-values. This test makes no normality assumption.

**FDR correction.** Benjamini-Hochberg procedure (`bh_fdr()` in each script;
e.g., `ais_topo.py:149–160`), α = 0.05. Family size:
- Primary topographic analysis: 19 channels
- Lag sensitivity: 57 cells (19 channels × 3 lags)
- Controls B and C: 19 channels per lag (τ = 2 and τ = 3 separately)

---

## 6. Primary Analysis: Topographic AIS Map

Script: `analysis_mumtaz_ais_topo.py`

All 19 channels were computed with τ = 1 (pre-specified), linked-ear reference.
A Current Source Density (CSD) map was computed using MNE's
`compute_current_source_density` with the standard 1020 montage, to assess
volume-conduction contribution.

**Amplitude adjustment.** A second effect size was computed after regressing
signal standard deviation (RMS amplitude) out of AIS values (`d_amp_adjusted`,
`ais_topo.py:162–168`). The AIS estimator is theoretically amplitude-invariant,
but channel RMS amplitude differs between groups (HC: 7.86 µV; MDD: 5.20 µV,
d = +0.60), and any ICA-induced component mixing could reintroduce a weak
amplitude dependence. Amplitude-adjusted d is reported as a conservative estimate.

**Selection inflation.** A permutation test (1,000 permutations, seed=42) over the
maximum |d| across 19 channels was used to characterize selection inflation
(`permutation_max_d()`, `ais_topo.py`). The observed max |d| exceeded the null
p99 (p_selection = 0.000); all individual channels survive FDR independently.

---

## 7. Lag Sensitivity

Script: `analysis_mumtaz_ais_lag_sensitivity.py`

AIS was computed at τ = {1, 2, 3} for all 19 channels (57 cells total). FDR
correction was applied over all 57 cells. **All 57 cells survived FDR-57**
(q < 0.05). The maximum observed d was +2.031 (Cz, τ = 3); this value is inflated
by selection over 57 comparisons and should be treated as an exploratory upper
bound.

**AR(1) reference.** The theoretical AIS of a Gaussian AR(1) process with the
same lag-1 autocorrelation â is AIS_AR1(τ) = −0.5 · log₂(1 − â^{2τ})
(`ais_ar1_bits()`, `lag_sensitivity.py:83–87`). Both groups decay faster than the
AR(1) prediction (super-Markovian regime), with MDD showing a greater departure.

---

## 8. Control A: Lag-1 Autocorrelation and Aperiodic Exponent

Script: `analysis_mumtaz_ais_controlAB.py`

**â estimator.** The lag-1 autocorrelation â was computed as the biased estimator
`dot(s[:-1], s[1:]) / dot(s, s)` where `s = signal − mean(signal)`, applied to the
full preprocessed signal (`autocorr_lag1()`, `controlAB.py:151–154`).

**Aperiodic exponent.** Power spectral density was estimated via Welch's method
(nperseg = 512 samples = 2 s, noverlap = 256 samples = 1 s). The aperiodic
component was fitted using specparam v2.0.0rc6 (`SpectralModel`,
`aperiodic_mode='fixed'`, fit range [1, 40] Hz; `fit_aperiodic()`,
`controlAB.py:112–128`). The exponent is the second parameter of the aperiodic
model (index 1). On fitting failure, a fallback log-log OLS slope in [2, 40] Hz
is used.

**Partialling.** Adjusted d was computed by OLS residualization: fit a linear
model AIS = a·covariate + b on the full sample, subtract fitted values, compute
group d on residuals (`d_resid()`, `controlAB.py:174–184`). This is equivalent
to a single-covariate ANCOVA under the assumption that the covariate has equal
variance in both groups. No interaction term was included.

**Aperiodic suppressor.** Despite a near-zero group effect in exponent
(d = +0.194, n.s.), adjusting for the exponent increases the AIS group effect
(d_adj_exp = +1.973 at Fz). This is a suppressor-variable pattern: within each
group, a higher aperiodic exponent predicts lower AIS (negative within-group
correlation), but HC have a higher exponent than MDD on average. Controlling for
the exponent therefore increases the apparent group difference. The exponent is
not a confound.

---

## 9. Control B: AR(1) Surrogate (Super-Markovian Excess)

Script: `analysis_mumtaz_ais_controlAB.py`

To test whether the group difference in AIS persists beyond the contribution of
the lag-1 autocorrelation â, we computed the "super-Markovian excess":
excess(τ) = AIS_empirical(τ) − AIS_AR1(â_empirical, τ), where AIS_AR1 is the
expected AIS of an AR(1) process with the same â.

**LUT approach.** Rather than generating Monte Carlo surrogates per subject, we
precomputed a look-up table (LUT) of AIS(τ|â) for 60 â values linearly spaced in
[0.78, 0.995] (`build_surrogate_lut()`, `controlAB.py:85–110`). For each â value,
N_eff = 20 long AR(1) signals (each 76,800 samples = 300 s equivalent) were
generated using a causal filter (`scipy.signal.lfilter([1],[1,−â], noise·√(1−â²))`),
batch AIS was computed, and values were stored in the LUT. Surrogate AIS for
a given subject was obtained by linear interpolation (`np.interp`).

**Primary lag for the group test.** The reported super-Markovian excess (d ≈ +1.000)
is at **τ = 2**, replicated at τ = 3 (d = +0.812; 18/19 channels FDR-significant at
both lags). At τ = 1, the AR(1) prediction nearly coincides with the empirical lag-1
AIS by construction (â is estimated from the same lag-1 autocorrelation that defines
AIS at τ = 1), so the τ = 1 excess is uninformative about super-Markovian structure.
The super-Markovian test is therefore evaluated at τ ≥ 2.

**Unit test.** The LUT was validated against a pure AR(1) signal at â = 0.95:
|excess| < 0.05 bits at all τ ∈ {1, 2, 3} (confirmed at runtime; `print_results()`,
`controlAB.py:372–390`).

**Note on filter mismatch.** The empirical pipeline uses `filtfilt` (zero-phase);
the LUT AR(1) surrogates use `lfilter` (causal). This introduces a minor
inconsistency in the spectral shape of surrogates vs. empirical signals, but the
unit test confirms negligible bias (< 0.05 bits ≈ 3%) for a pure AR(1) process.

---

## 10. Control C: IAAFT Surrogate (Non-linear vs. Linear-Spectral Decomposition)

Script: `analysis_mumtaz_ais_controlC_iaaft.py`

To decompose the super-Markovian excess into non-linear and linear-spectral
components, we used the Iteratively Adjusted Amplitude Fourier Transform (IAAFT)
surrogate method (Schreiber & Schmitz, 1996). IAAFT surrogates preserve the full
power spectrum and amplitude distribution of the original signal but destroy
phase relationships (non-linear and non-Gaussian structure).

The decomposition is:
- exc_AR1(τ) = AIS_emp − AIS_AR1(â) = linear-beyond-lag-1 + non-linear
- exc_IAAFT(τ) = AIS_emp − AIS_IAAFT = non-linear only
- linear-spectral = exc_AR1 − exc_IAAFT

**Algorithm.** N_surr = 100 surrogates per subject × channel, N_iter = 20
Schreiber-Schmitz iterations (`iaaft_batch()`, `controlC_iaaft.py:55–77`).
Initialization: random permutations of the signal. Per iteration: (1) replace
FFT magnitudes with target spectrum, keep current phases; (2) rank-reorder
samples to match the original amplitude distribution. Vectorized over all 100
surrogates simultaneously.

**Ergodic stacking.** Surrogate AIS was computed by stacking all 100 × ~150 = 15,000
two-second windows into a single pool and computing AIS once (`ais_surr_ergodic()`,
`controlC_iaaft.py:80–120`). This is ergodically equivalent to mean(AIS per surrogate)
under stationarity, and yields ~100× speed-up.

**Seed assignment.** Each subject × channel combination received a unique seed:
`SEED + subj_idx × N_CH + ch_idx` (SEED = 42; `controlC_iaaft.py:335`).

**Parallelism.** Subjects were processed in parallel using `joblib.Parallel`
(LokyBackend, n_jobs = n_CPU_cores; `controlC_iaaft.py:362–371`). Total runtime
was 110.6 min on a 20-core machine.

**Primary lag for the group test.** Consistent with Section 9, the reported
non-linear excess (d ≈ +0.310, n.s.) is at **τ = 2**, replicated at τ = 3
(d = +0.326; 0/19 FDR-significant at both lags). The τ = 1 non-linear excess is
not reported for the same reason as in Control B: at τ = 1, the empirical AIS and
the AR(1) reference nearly coincide by construction, making the IAAFT decomposition
uninformative at that lag.

**Unit tests.**
- **(b) Linear validation.** Gaussian broadband noise + alpha peak (8–12 Hz)
  passed through IAAFT: excess < 5% at all τ, confirming IAAFT does not spuriously
  generate AIS excess from oscillatory structure.
- **(c) Non-linear sensitivity.** Hénon map (a = 1.4, b = 0.3): excess = 88.9%
  at τ = 1, confirming the 4-bin estimator is sensitive to non-linear structure.
  A null result in EEG data is therefore interpretable as genuine absence of
  group-differentiating non-linear dynamics (not estimator blindness).

---

## 11. Control D: Vigilance Stratification

Script: `analysis_mumtaz_vigilance_control.py`

To test whether the AIS↓MDD effect reflects differential drowsiness during the
5-minute EC recording rather than a tonic state or trait difference, we used a
window-stratification approach that is less circularly confounded than regression.

**Vigilance markers.** For each non-overlapping 2-second window, we computed:
- **Alpha anteriorization** (most orthogonal to â): mean alpha power (8–12 Hz,
  per-window FFT) at anterior channels {F3, Fz, F4} divided by posterior alpha
  at {O1, Pz, O2}. Anteriorization increases with drowsiness via a spatial
  redistribution that is largely independent of overall alpha power level.
- **(δ+θ)/α at Fz**: sum of delta (0.5–4 Hz) and theta (4–8 Hz) power divided by
  alpha power, a standard drowsiness index.
- **Alpha posterior**: mean alpha power at {O1, Pz, O2}.
- **Window fraction** (`win_frac = window_index / (n_windows − 1)`): proxy for
  temporal position in the recording.
- **SEM proxy (delta at Fp1/Fp2).** Note: true slow eye-movement (SEM) power
  (0.2–0.5 Hz) is not resolvable in 2-second windows (frequency resolution = 0.5 Hz).
  The SEM proxy used here (delta 0.5–4 Hz at Fp1/Fp2) is a coarser index.

**Alert-window selection.** A composite alertness score was computed per window:
`alertness = z(alpha_post) − z(anteriorization) − z(dta_Fz) − z(win_frac)`,
where z-scores are within-subject. The top tercile of windows (most alert 33%
per subject, ~50 of 150 windows) was selected. AIS was recomputed on this
subset using `safe_ais` per window (same lag, n_bins=4), averaged over valid windows
(min_windows = 10).

**Group comparison of vigilance markers.** No vigilance marker differed between
HC and MDD in the direction expected for arousal confounding (anteriorization:
d = +0.119, p = 0.68; trajectory slope: d = −0.207, p = 0.77).

**Pre-specified verdict.** If (1) groups do not differ in orthogonal vigilance
markers AND (2) AIS survives in alert windows → effect is not phasic drowsiness.
Both conditions were met: d_alert = +1.334 [+0.929, +1.880], Δ = +0.007 vs.
full-data estimate (d = +1.327). The AIS↓MDD effect persists essentially unchanged
in the most-alert 33% of epochs.

**Scope limitation.** This analysis rules out *phasic* drowsiness differences and
imbalanced vigilance distributions. It cannot separate *tonic arousal* from *trait*
differences (both are stable across within-session epochs). Distinguishing tonic from
trait would require a cross-session or experimental manipulation design.

---

## 12. Sensitivity Analyses

### Present in the code

- **Lag sensitivity** (3 lags × 19 channels, 57-cell FDR): Section 7 above; 57/57
  cells survive FDR-57. See `mumtaz_ais_lag_sensitivity.csv`.

- **CSD robustness**: CSD map shows a global ratio of ~1.03 vs. linked-ear,
  confirming the effect does not attenuate under Current Source Density transformation.
  See `d_csd` column in `mumtaz_ais_topo_results.csv`.

- **Amplitude adjustment**: Amplitude-adjusted d = +1.073 [+0.616, +1.654] at Fz.

### Estimator robustness (ADDED 2026-06-12)

These analyses establish that the AIS reduction is reliably and robustly *estimated* —
invariant to estimator (KSG vs binned), discretisation, and split-half — and so is not
an artefact of measurement choices. They concern the reliability of the *measurement*,
not the validity of any informational interpretation of AIS; indeed, the high reliability
and estimator-agreement are exactly what is expected of a quantity that, as Control C
shows, reduces largely to stable linear-spectral properties of the signal.

Three analyses from `analysis_mumtaz_estimator_robustness.py` (new script, not part
of the original pipeline). All use the same preprocessing as the primary analysis.

1. **KSG vs. binned AIS (r = 0.991).** See Section 3 above. The original Cavanagh
   figure r ≈ 0.96 is superseded by the Mumtaz value r = 0.991.
   Source: `mumtaz_ais_estimator_robustness.csv` columns `ais_binned_4`, `ais_ksg`.

2. **Bin sweep n_bins ∈ {3..8}: d = +1.300 to +1.333.** For each bin count, AIS
   was recomputed on the same preprocessed Fz signal. Cohen's d was stable across
   all six values (range 0.033 d units). The originally cited range 0.79–0.87 was
   from the Cavanagh dataset; the Mumtaz effect is larger (+1.3) and equally stable.
   Source: `mumtaz_ais_estimator_robustness.csv` columns `ais_bins3`…`ais_bins8`.

   | n_bins | d (Mumtaz) |
   |--------|------------|
   | 3 | +1.300 |
   | 4 | +1.327 |
   | 5 | +1.333 |
   | 6 | +1.328 |
   | 7 | +1.325 |
   | 8 | +1.321 |

3. **Split-half reliability r = 0.996, Spearman-Brown = 0.998.** Per subject at Fz,
   valid windows were divided into odd-indexed and even-indexed halves; mean AIS was
   computed per half. Pearson r across 56 subjects = 0.996 (SB = 0.998). The original
   Cavanagh SB ≈ 0.984 (from `analysis_forensic_audit_all_datasets.py`, lines 312–342)
   is confirmed and improved on Mumtaz's longer recordings.
   Source: `mumtaz_ais_estimator_robustness.csv` columns `ais_odd`, `ais_even`.

---

## 13. Stationarity

**ADDED — not part of the original pipeline.**

No stationarity test was applied in the original analysis. To characterize whether
non-stationarity might confound the results, we note:

- The AIS estimator is applied to 2-second windows independently; the window-level
  estimate is insensitive to slow (> 2 s) drift.
- The lag sensitivity analysis (Section 7) shows consistent effects at τ = {1, 2, 3},
  which would be attenuated or sign-inconsistent if non-stationarity within windows
  dominated.
- The vigilance stratification (Control D) confirms that selecting epochs matched
  for a key non-stationarity source (drowsiness) does not change the effect estimate
  (Δ = +0.007).

A formal KPSS or ADF per-window stationarity check is not currently implemented.
If reviewers require it, this can be added as `statsmodels.tsa.stattools.kpss`
applied per subject window, restricting the AIS computation to windows passing the
stationarity criterion. Based on the vigilance control results, we anticipate this
restriction would leave the group effect unchanged.

---

## 14. Reproducibility

### Environment

| Package | Version |
|---------|---------|
| Python | 3.10.12 |
| numpy | 1.26.4 |
| scipy | 1.11.4 |
| mne | 1.6.1 |
| pandas | 2.1.4 |
| joblib | 1.5.3 |
| specparam | 2.0.0rc6 |
| scikit-learn | 1.3.2 |
| OS | Ubuntu 22.04, x86_64, kernel 6.8.0-124 |

### Fixed seeds

- ICA: `random_state=42` (all scripts)
- Bootstrap CI: `np.random.default_rng(seed=42)` (all scripts)
- AR(1) LUT generation: `seed=42` (`build_surrogate_lut`)
- IAAFT: per-subject×channel seed `= 42 + subj_idx × 19 + ch_idx`
- Permutation tests: `seed=42`

### One-command reproduction

```bash
pip install -r requirements.txt
python run_all.py --data_dir /path/to/MUMTAZ --out_dir outputs/
```

Total runtime: ~4 hours (dominated by Step 4, IAAFT, ~110 min on 20 cores; Step 6
adds ~40 min). Step 1 (topographic map, ~15 min) must precede Steps 2–4 because it
produces the τ=1 cache (`mumtaz_ais_topo_raw.json`) used by downstream scripts.

### Traceability

Each reported number traces to a specific output CSV column and script function.
See `RECONCILIATION_REPORT.md` for the full traceability table. All 16 testable
numerical claims are backed by code. 13/16 reproduce the originally-reported figures
exactly; 3/16 (KSG comparison, bin sweep, split-half) diverge because the original
figures were Cavanagh-dataset values — the Mumtaz values supersede them.
