# Mumtaz AIS Decomposition

Reproducible analysis code for the forensic decomposition of the Active Information
Storage (AIS) resting-EEG effect in major depressive disorder (MDD), reported in:

> Jan, D. (2026). *[Paper title]*. [Journal]. DOI: [to be assigned]

## Overview

This repository reproduces a five-part decomposition of the AIS↓MDD effect
(d = +1.327 at Fz, p < 0.0001, N = 27 HC + 29 MDD) on the public Mumtaz et al.
(2018) dataset:

| Analysis | Key result |
|----------|-----------|
| Primary AIS map (19 channels) | d = +1.327, 19/19 channels FDR-sig |
| Lag sensitivity (τ = 1,2,3) | 57/57 cells FDR-sig |
| Control A: â + aperiodic exponent | d_adj_â = +0.115 (collapses); exponent = suppressor |
| Control B: AR(1) surrogate | d_excess = +1.000 (genuine; 18/19 FDR-sig) |
| Control C: IAAFT surrogate | d_NL = +0.310 (n.s.); effect is 77% linear-spectral |
| Control D: vigilance stratification | d_alert = +1.334 (Δ = +0.007 vs full data) |

## Requirements

- Python 3.10+
- See `requirements.txt` for exact package versions

```bash
pip install -r requirements.txt
```

## Data download (required — raw data not included)

The raw EEG data are deposited at figshare under DOI **10.6084/m9.figshare.4244171**.

```bash
# Option A: browser download
# Visit https://doi.org/10.6084/m9.figshare.4244171 and download all EDF files

# Option B: command line (requires figshare CLI or wget with direct links)
# mkdir -p data/MUMTAZ
# wget -P data/MUMTAZ <EDF file URLs from figshare>
```

After download, place all `.edf` files in a single directory (e.g., `data/MUMTAZ/`).
Expected naming convention: `H S1 EC.edf`, `MDD S1 EC.edf`, etc.

**Two duplicate subjects are excluded automatically by the code:**
- `H S30` (identical to `H S27` across all conditions)
- `MDD S34` (identical to `MDD S33` across all conditions)

## Reproduce all results (one command)

```bash
python run_all.py --data_dir data/MUMTAZ --out_dir outputs/
```

This runs all six steps sequentially. **Total runtime: ~4 hours** on a 20-core
machine (Step 4, IAAFT, dominates). All random seeds are fixed (seed=42 throughout).

### Running individual steps

```bash
python run_all.py --data_dir data/MUMTAZ --out_dir outputs/ --step 1  # topo only
python run_all.py --data_dir data/MUMTAZ --out_dir outputs/ --step 3  # Control A+B only
```

Step numbers: 1=topo, 2=lag sensitivity, 3=ctrl A+B, 4=ctrl C (IAAFT), 5=ctrl D (vigilance).
Step 1 must be run first (produces the τ=1 cache used by steps 2–4).

## Repository structure

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── CITATION.md
├── INVENTORY.md                      ← full script inventory and parameter provenance
├── RECONCILIATION_REPORT.md          ← claim-by-claim traceability table
├── OUTPUTS.md                        ← output files → manuscript claims mapping
├── SUPPLEMENTARY_METHODS.md          ← submission-ready methods section
├── run_all.py                        ← single entry point (see above)
│
├── ais_estimator.py                  ← canonical AIS estimator (shared library)
├── analysis_mumtaz_ais_topo.py
├── analysis_mumtaz_ais_lag_sensitivity.py
├── analysis_mumtaz_ais_controlAB.py
├── analysis_mumtaz_ais_controlC_iaaft.py
├── analysis_mumtaz_vigilance_control.py
├── analysis_mumtaz_estimator_robustness.py  ← NEW: estimator robustness checks
│
└── results/                          ← pre-computed verified outputs (no re-run needed)
    ├── mumtaz_ais_topo_results.csv
    ├── mumtaz_ais_lag_sensitivity.csv
    ├── mumtaz_ais_ar1_reference.csv
    ├── mumtaz_ais_controlA_ahat_aperiodic.csv
    ├── mumtaz_ais_controlB_surrogate.csv
    ├── mumtaz_ais_controlC_iaaft_surrogate.csv
    ├── mumtaz_ais_ec_subjects.csv
    ├── mumtaz_ais_estimator_robustness.csv
    ├── mumtaz_vigilance_control.csv
    └── mumtaz_vigilance_stats.csv
```

The `results/` directory contains pre-computed, verified outputs. Reviewers can
inspect every claim directly from these CSVs without re-running the pipeline.
Re-running `run_all.py` regenerates identical files (deterministic; all seeds fixed).

## Key parameters (at a glance)

| Parameter | Value | Location |
|-----------|-------|----------|
| AIS estimator | Binned MI (NOT KSG) | `ais_estimator.py:safe_ais` |
| n_bins | 4 | global config in each script |
| Discretization | Per-window equiquantile | `ais_estimator.py:57` |
| Window length | 2 s (512 samples @ 256 Hz) | `WIN_SEC=2.0` |
| Window overlap | None (non-overlapping) | `compute_ais_rest` |
| Min windows | 10 | `min_windows=10` |
| Lag τ | {1, 2, 3} samples | `LAGS=(1,2,3)` |
| History length | 1 (plain lag-τ MI) | `safe_ais` |
| Bandpass | Butter4, 1–40 Hz, zero-phase | `preprocess_le` |
| Notch | iirnotch 50 Hz, Q=35, zero-phase | `preprocess_le` |
| ICA | FastICA, 15 components, seed=42 | `preprocess_le` |
| Ocular removal | ICA comp with \|r(comp, Fp1)\| > 0.3 | `preprocess_le` |
| Reference | Linked Ears (file-native) | — |
| Effect size | Cohen's d, pooled SD | `cohens_d` |
| CI | Percentile bootstrap, B=1000, seed=42 | `boot_ci` |
| FDR | Benjamini-Hochberg, α=0.05 | `bh_fdr` |
| AR(1) surrogate | LUT (60 â values, n_eff=20 × 76800 samples) | `build_surrogate_lut` |
| IAAFT surrogates | N_surr=100, N_iter=20, Schreiber-Schmitz | `iaaft_batch` |

## Reproducibility notes

- All scripts call `np.random.default_rng(seed=42)` or pass `random_state=42` to ICA.
- ICA is non-deterministic across MNE versions; results may differ slightly if
  MNE ≠ 1.6.1. Pin to the version in `requirements.txt`.
- The AR(1) LUT uses a causal filter (`lfilter`, not `filtfilt`) for surrogate
  generation; this is different from the empirical preprocessing pipeline
  (which uses `filtfilt`). The unit test (|excess| < 0.05 bits for pure AR(1))
  validates that this does not introduce bias.
- `specparam==2.0.0rc6` is a release candidate. Stable specparam ≥ 2.0 may
  produce different aperiodic parameter values.

## Estimator robustness (Step 6 — NEW)

Three estimator/reliability analyses are implemented in
`analysis_mumtaz_estimator_robustness.py` (added 2026-06-12, not part of the
original pipeline):

| Analysis | Mumtaz result | Original Cavanagh figure |
|----------|--------------|--------------------------|
| KSG vs binned AIS correlation | **r = 0.991** | r ≈ 0.96 |
| Bin sweep d (n_bins 3–8) | **+1.30–+1.33** | 0.79–0.87 |
| Split-half Spearman-Brown | **SB = 0.998** | ≈ 0.984 |

The original figures were from a Cavanagh-dataset analysis. The manuscript should
report the Mumtaz values above. See `RECONCILIATION_REPORT.md` for full provenance.
