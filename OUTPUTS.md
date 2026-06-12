# OUTPUTS Manifest

Each output file → the manuscript claims it supports.

| Output file | Produced by | Supports |
|-------------|-------------|---------|
| `mumtaz_ais_topo_raw.json` | `analysis_mumtaz_ais_topo.py` | Cache only (τ=1 values used by all downstream scripts) |
| `mumtaz_ais_topo_results.csv` | `analysis_mumtaz_ais_topo.py` | **Claim 1** (d=+1.327); Fig. topographic map; 19/19 FDR-sig channels; CSD robustness |
| `mumtaz_ais_lag_sensitivity.csv` | `analysis_mumtaz_ais_lag_sensitivity.py` | **Claim 12** (57/57 FDR-sig); **Claim 13** (max d=+2.031 @ Cz τ=3, flagged as inflated); decay curves by region |
| `mumtaz_ais_ar1_reference.csv` | `analysis_mumtaz_ais_lag_sensitivity.py` | AR(1) decay reference; "super-Markovian" characterization |
| `mumtaz_ais_controlA_ahat_aperiodic.csv` | `analysis_mumtaz_ais_controlAB.py` | **Claims 2, 3, 4** (d_adj_ac=+0.115 collapses; d_ac=+1.358; d_exp=+0.194 n.s.); aperiodic suppressor result |
| `mumtaz_ais_controlB_surrogate.csv` | `analysis_mumtaz_ais_controlAB.py` | **Claims 5, 6, 7** (d_excess=+1.000; 18/19 FDR-sig τ=2; 18/19 τ=3) |
| `mumtaz_ais_controlC_iaaft_surrogate.csv` | `analysis_mumtaz_ais_controlC_iaaft.py` | **Claims 8, 9** (d_NL=+0.310 n.s.; 0/19 FDR-sig); decomposition 77% linear-spectral |
| `mumtaz_vigilance_control.csv` | `analysis_mumtaz_vigilance_control.py` | **Claims 10, 11** (d_alert=+1.334; Δ=+0.007); Control D "not phasic drowsiness" verdict |
| `mumtaz_vigilance_stats.csv` | `analysis_mumtaz_vigilance_control.py` | Summary stats table for Control D supplementary |
| `mumtaz_ais_estimator_robustness.csv` | `analysis_mumtaz_estimator_robustness.py` | **Claims 14, 15, 16** [NEW]: KSG/binned r=0.991; bin sweep d=+1.30–+1.33; split-half r=0.996/SB=0.998 |
| `mumtaz_ais_ec_subjects.csv` | produced by prior topo run (subject-level) | Subject-level AIS values; N verification |

## Claim-to-output cross-reference

| Claim | Output | Column | Exact value |
|-------|--------|--------|-------------|
| Raw d=+1.327 | topo_results.csv | `d_raw` @ Fz | 1.327 |
| Raw CI=[0.890,1.904] | topo_results.csv | `CI_lo`,`CI_hi` @ Fz | 0.890, 1.904 |
| 19/19 channels FDR-sig | topo_results.csv | `FDR_sig` | all "sig" |
| d_adj_ac=+0.115 | controlA_ahat.csv | `d_adj_ac` @ Fz | 0.115 |
| d_ac=+1.358 | controlA_ahat.csv | `d_ac` @ Fz | 1.358 |
| d_exp=+0.194 | controlA_ahat.csv | `d_exp` @ Fz | 0.194 |
| d_excess(τ=2)=+1.000 | controlB_surrogate.csv | `d_exc_t2` @ Fz | 1.000 |
| 18/19 FDR τ=2 | controlB_surrogate.csv | `FDR_sig_t2` | 18 "sig" |
| d_NL=+0.310 | controlC_iaaft_surrogate.csv | `d_exc_iaaft_t2` @ Fz | 0.310 |
| 0/19 FDR NL τ=2 | controlC_iaaft_surrogate.csv | `FDR_sig_t2` | 0 "sig" |
| d_alert=+1.334 | vigilance_control.csv | recomputed from `ais_fz_alert` | 1.334 |

## Originally Cavanagh-derived figures (now replaced with Mumtaz values)

| Original claim | Source | Mumtaz value (new) | Output column |
|---------------|--------|-------------------|---------------|
| KSG/binned r≈0.96 | Cavanagh dataset | **r = 0.991** | `ais_ksg`, `ais_binned_4` |
| Bin sweep d=0.79–0.87 | Cavanagh dataset | **+1.30–+1.33** | `ais_bins3`…`ais_bins8` |
| Split-half r≈0.98–0.996 | Cavanagh dataset | **r=0.996, SB=0.998** | `ais_odd`, `ais_even` |
