#!/usr/bin/env python3
"""
analysis_mumtaz_vigilance_control.py
MUMTAZ — Control de vigilancia: ¿el efecto â/espectral es estado (somnolencia) o sobrevive?

PASOS:
  0: control positivo + sanity de trayectoria somnolencia
  1: ¿difieren los grupos en vigilancia?
  2: â en ventanas de máxima alerta (estratificación)
  3: ANCOVA â ~ grupo + vigilancia (robustez, caveat)
  VEREDICTO: pre-fijado — ver especificación
"""
import warnings; warnings.filterwarnings('ignore')
import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy.signal import butter, filtfilt, iirnotch
from scipy.stats import pearsonr, mannwhitneyu, linregress
import mne

sys.path.insert(0, str(Path(__file__).parent))
from ais_estimator import safe_ais, compute_ais_rest

# ─── Paths (overridden by run_all.py; defaults are portable) ─────────────────
MUMTAZ_DIR = Path('data/MUMTAZ')
OUT_DIR    = Path('outputs')
OUT_CSV    = OUT_DIR / 'mumtaz_vigilance_control.csv'

# ─── Channel config ───────────────────────────────────────────────────────────
COMMON_EEG = ['EEG Fp1-LE','EEG F3-LE','EEG C3-LE','EEG P3-LE','EEG O1-LE',
               'EEG F7-LE','EEG T3-LE','EEG T5-LE','EEG Fz-LE',
               'EEG Fp2-LE','EEG F4-LE','EEG C4-LE','EEG P4-LE','EEG O2-LE',
               'EEG F8-LE','EEG T4-LE','EEG T6-LE','EEG Cz-LE','EEG Pz-LE']
CH_SHORT   = ['Fp1','F3','C3','P3','O1','F7','T3','T5','Fz',
              'Fp2','F4','C4','P4','O2','F8','T4','T6','Cz','Pz']
CH_IDX     = {ch: i for i, ch in enumerate(CH_SHORT)}

# Channel groups for vigilance markers
ANT_CHS  = ['F3', 'Fz', 'F4']    # anterior
POST_CHS = ['O1', 'Pz', 'O2']    # posterior
FP_CHS   = ['Fp1', 'Fp2']        # frontopolar (SEM proxy)

H_EXCL   = {'30'}
MDD_EXCL = {'34'}

SFREQ    = 256.
WIN_SEC  = 2.0
WIN_SIZE = int(WIN_SEC * SFREQ)   # 512 samples
# Frequency resolution in 2s FFT = 0.5 Hz → 0.2-0.5 Hz NOT resolvable
# SEM proxy uses delta (0.5-4 Hz) at Fp1/Fp2 instead; noted in VEREDICTO.
BANDS = {
    'delta': (0.5, 4.0),
    'theta': (4.0, 8.0),
    'alpha': (8.0, 12.0),
    'beta':  (12.0, 30.0),
}

# ─── Preprocessing (linked-ear) ───────────────────────────────────────────────
def preprocess_le(fpath):
    raw = mne.io.read_raw_edf(str(fpath), preload=True, verbose=False)
    sf  = raw.info['sfreq']
    raw.pick_channels(COMMON_EEG, ordered=True)
    data = raw.get_data()
    b, a = butter(4, [1., 40.], btype='bandpass', fs=sf)
    data = filtfilt(b, a, data, axis=1)
    b_n, a_n = iirnotch(50., Q=35, fs=sf)
    data = filtfilt(b_n, a_n, data, axis=1)
    raw_f = mne.io.RawArray(data, raw.info, verbose=False)
    ica   = mne.preprocessing.ICA(n_components=15, random_state=42, max_iter=800,
                                    method='fastica', verbose=False)
    ica.fit(raw_f, verbose=False)
    src = ica.get_sources(raw_f).get_data()
    bad = [ci for ci in range(src.shape[0])
           if abs(pearsonr(src[ci], data[0])[0]) > 0.3]
    ica.exclude = bad
    rc = raw_f.copy(); ica.apply(rc, verbose=False)
    return rc.get_data(), float(sf)

# ─── Per-window spectral power ────────────────────────────────────────────────
def band_power_window(seg, sf, lo, hi):
    """Mean power in [lo, hi] Hz for a 1-D window segment."""
    n = len(seg)
    freqs = np.fft.rfftfreq(n, 1./sf)
    psd   = (np.abs(np.fft.rfft(seg)) ** 2) / n
    mask  = (freqs >= lo) & (freqs < hi)
    return float(psd[mask].mean()) if mask.any() else np.nan

def compute_window_vigilance(data, sf=SFREQ):
    """
    For each non-overlapping 2s window, compute vigilance markers.
    data: (19, n_samples)
    Returns: DataFrame, one row per window.
    """
    n_win = data.shape[1] // WIN_SIZE
    rows  = []
    for w in range(n_win):
        seg = data[:, w*WIN_SIZE:(w+1)*WIN_SIZE]   # (19, 512)
        row = {'win_idx': w, 'win_frac': w / max(n_win-1, 1)}

        # Band powers per channel
        for ch in CH_SHORT:
            ci = CH_IDX[ch]
            for band, (lo, hi) in BANDS.items():
                row[f'{band}_{ch}'] = band_power_window(seg[ci], sf, lo, hi)

        # Derived markers
        alpha_ant  = np.nanmean([row[f'alpha_{c}'] for c in ANT_CHS])
        alpha_post = np.nanmean([row[f'alpha_{c}'] for c in POST_CHS])
        delta_Fz   = row['delta_Fz']
        theta_Fz   = row['theta_Fz']
        alpha_Fz   = row['alpha_Fz']

        row['alpha_ant']        = alpha_ant
        row['alpha_post']       = alpha_post
        # Anteriorization: higher → more drowsy (SPATIAL redistribution, most orthogonal)
        row['anteriorization']  = alpha_ant / (alpha_post + 1e-30)
        # (δ+θ)/α at Fz: higher → more drowsy
        row['dta_Fz']           = (delta_Fz + theta_Fz) / (alpha_Fz + 1e-30)
        # SEM proxy: delta Fp1+Fp2 (NOTE: true SEM 0.2-0.5 Hz not resolvable in 2s windows)
        row['sem_proxy']        = np.nanmean([row[f'delta_{c}'] for c in FP_CHS])
        rows.append(row)

    return pd.DataFrame(rows)

# ─── AIS on window subset ─────────────────────────────────────────────────────
def ais_window_subset(data_1ch, win_indices, lag=1, n_bins=4, min_windows=10):
    """
    Compute AIS@lag averaged over a subset of 2s windows.
    data_1ch: 1-D signal (full recording)
    win_indices: list of window indices to use
    """
    if len(win_indices) < min_windows:
        return np.nan
    vals = []
    for w in win_indices:
        seg = data_1ch[w*WIN_SIZE:(w+1)*WIN_SIZE]
        v   = safe_ais(seg, lag=lag, n_bins=n_bins)
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < min_windows:
        return np.nan
    return float(np.mean(vals))

# ─── Statistics ───────────────────────────────────────────────────────────────
def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1))
                 / (len(a)+len(b)-2))
    return float((a.mean()-b.mean())/sp) if sp > 1e-14 else 0.

def boot_ci(a, b, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    ds  = [cohens_d(rng.choice(a,len(a),True), rng.choice(b,len(b),True))
           for _ in range(n)]
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))

def bh_fdr(pvals, alpha=0.05):
    pvals = np.asarray(pvals, float)
    n = len(pvals)
    idx = np.argsort(pvals)
    adj = np.minimum(1., pvals[idx] * n / (np.arange(n)+1.))
    for i in range(n-2, -1, -1):
        adj[i] = min(adj[i], adj[i+1])
    out = np.empty(n); out[idx] = adj
    return out

def ancova_partial_d(y, group, covariate):
    """
    Compute group Cohen's d after partialling out covariate via OLS residuals.
    group: 0=H, 1=MDD; covariate: continuous.
    """
    y = np.asarray(y, float)
    cov = np.asarray(covariate, float)
    coef = np.polyfit(cov, y, 1)
    resid = y - np.polyval(coef, cov)
    h_r = resid[np.array(group)==0]
    m_r = resid[np.array(group)==1]
    d   = cohens_d(h_r, m_r)
    lo, hi = boot_ci(h_r, m_r)
    return d, lo, hi

# ─── Subject discovery ────────────────────────────────────────────────────────
def get_subjects():
    out = {}
    for f in sorted(MUMTAZ_DIR.glob('* EC.edf')):
        parts = f.stem.split()
        if len(parts) < 3: continue
        group, sid = parts[0], parts[1][1:]
        if group == 'H'   and sid in H_EXCL:   continue
        if group == 'MDD' and sid in MDD_EXCL: continue
        out[f.stem] = {'group': group, 'sid': sid, 'fpath': f}
    return out

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    subjects = get_subjects()
    h_list   = [(n, m) for n, m in sorted(subjects.items()) if m['group']=='H']
    mdd_list = [(n, m) for n, m in sorted(subjects.items()) if m['group']=='MDD']
    print(f"Subjects: H={len(h_list)}, MDD={len(mdd_list)}")

    # ── Per-subject records ──
    records = []   # one per subject
    for name, meta in h_list + mdd_list:
        print(f"  {name}...", end=' ', flush=True)
        try:
            data, sf = preprocess_le(meta['fpath'])
            n_win    = data.shape[1] // WIN_SIZE
            dur_s    = data.shape[1] / sf

            # AIS@Fz τ=1 (crude, for control positivo)
            ais_fz   = compute_ais_rest(data[CH_IDX['Fz']], sfreq=sf,
                                         window_sec=WIN_SEC, lag=1, n_bins=4)

            # AIS all 19 channels (crude)
            ais_19   = {ch: compute_ais_rest(data[CH_IDX[ch]], sfreq=sf,
                                              window_sec=WIN_SEC, lag=1, n_bins=4)
                        for ch in CH_SHORT}

            # Per-window vigilance
            wdf = compute_window_vigilance(data, sf)

            # ── Paso 0(b) ── duration info
            rec = {
                'group': meta['group'], 'subject': name,
                'n_win': n_win, 'dur_s': dur_s,
                'ais_fz': ais_fz,
            }
            for ch in CH_SHORT:
                rec[f'ais_{ch}'] = ais_19[ch]

            # ── Subject-level vigilance aggregates ──
            rec['mean_dta_Fz']          = float(wdf['dta_Fz'].mean())
            rec['mean_anteriorization'] = float(wdf['anteriorization'].mean())
            rec['mean_alpha_post']      = float(wdf['alpha_post'].mean())
            rec['mean_sem_proxy']       = float(wdf['sem_proxy'].mean())

            # Temporal trajectory: slope of dta_Fz over win_frac
            slope, _, _, _, _ = linregress(wdf['win_frac'], wdf['dta_Fz'])
            rec['slope_dta_Fz'] = float(slope)

            # Paso 0(c): check if dta increases early → late
            half = n_win // 2
            rec['dta_first_half'] = float(wdf.loc[wdf['win_idx'] < half, 'dta_Fz'].mean())
            rec['dta_second_half'] = float(wdf.loc[wdf['win_idx'] >= half, 'dta_Fz'].mean())

            # ── Paso 2: alert-window AIS ──
            # Composite alertness score per window (z-score within subject, higher = more alert)
            def zscore(x):
                s = x.std()
                return (x - x.mean()) / s if s > 1e-14 else x * 0.
            z_post  =  zscore(wdf['alpha_post'])
            z_ant   = -zscore(wdf['anteriorization'])   # lower ant = more alert
            z_dta   = -zscore(wdf['dta_Fz'])            # lower dta = more alert
            z_time  = -zscore(wdf['win_frac'])           # earlier = more alert
            alertness = z_post + z_ant + z_dta + z_time

            tercile_thresh = alertness.quantile(2/3)     # top tercile = most alert
            alert_idx = list(wdf.index[alertness >= tercile_thresh])

            # AIS@Fz on alert windows only
            rec['ais_fz_alert']  = ais_window_subset(data[CH_IDX['Fz']], alert_idx)
            rec['n_alert_win']   = len(alert_idx)

            # AIS all 19 channels on alert windows (for scalp comparison)
            for ch in CH_SHORT:
                rec[f'ais_alert_{ch}'] = ais_window_subset(data[CH_IDX[ch]], alert_idx)

            records.append(rec)
            print(f"OK  n_win={n_win}  alert={len(alert_idx)}  ais_fz={ais_fz:.4f}")
        except Exception as e:
            import traceback; traceback.print_exc()
            records.append({'group': meta['group'], 'subject': name, 'error': str(e)})
            print(f"ERROR: {e}")

    df = pd.DataFrame([r for r in records if 'error' not in r])
    h  = df[df['group']=='H']
    m  = df[df['group']=='MDD']
    group_arr = [0]*len(h) + [1]*len(m)
    all_df    = pd.concat([h, m], ignore_index=True)

    sep = '='*80

    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n{sep}")
    print("MUMTAZ — Control de Vigilancia | N=27H+29MDD | EC | primario=Fz")
    print(sep)

    # ── PASO 0a: control positivo ──
    d_fz = cohens_d(h['ais_fz'].values, m['ais_fz'].values)
    lo, hi = boot_ci(h['ais_fz'].values, m['ais_fz'].values)
    print(f"\n─── PASO 0a — Control positivo: AIS@Fz crudo ──────────────────────────")
    print(f"  d=+{d_fz:.3f}  CI=[{lo:+.3f},{hi:+.3f}]  target≈+1.33±0.10")
    ok = abs(d_fz - 1.327) < 0.15
    print(f"  → {'✓ REPRODUCE' if ok else '⚠ DESVIACIÓN — revisar'}")
    if not ok:
        print("  ADVERTENCIA: control positivo falla. Resultados siguientes NO confiables.")

    # ── PASO 0b: duración y ventanas ──
    print(f"\n─── PASO 0b — Duración y ventanas ─────────────────────────────────────")
    print(f"  {'Grupo':6}  {'N':3}  {'dur_s mean±SD':20}  {'n_win mean±SD':20}")
    for grp, gdf in [('H', h), ('MDD', m)]:
        dur_m, dur_s  = gdf['dur_s'].mean(), gdf['dur_s'].std()
        win_m, win_s  = gdf['n_win'].mean(), gdf['n_win'].std()
        print(f"  {grp:6}  {len(gdf):3}  {dur_m:.0f}±{dur_s:.0f}s              "
              f"{win_m:.0f}±{win_s:.0f} ventanas")

    # ── PASO 0c: sanity trayectoria somnolencia ──
    print(f"\n─── PASO 0c — Sanity: trayectoria somnolencia (dta aumenta con tiempo?) ─")
    for grp, gdf in [('H', h), ('MDD', m)]:
        slopes = gdf['slope_dta_Fz'].values
        pos_frac = (slopes > 0).mean()
        mean_sl  = slopes.mean()
        d1 = gdf['dta_first_half'].mean()
        d2 = gdf['dta_second_half'].mean()
        print(f"  {grp}: pendiente_media={mean_sl:+.4f}  "
              f"frac_positiva={pos_frac:.2f}  "
              f"dta_1ª_mitad={d1:.3f}  dta_2ª_mitad={d2:.3f}")
    # Group-level conclusion
    all_slopes = all_df['slope_dta_Fz'].values
    pos_frac_all = (all_slopes > 0).mean()
    if pos_frac_all > 0.65:
        print(f"  → ✓ SANITY OK: {pos_frac_all:.0%} sujetos muestran aumento dta "
              f"(somnolencia detectable). Paso1-trayectoria interpretable.")
    else:
        print(f"  → ⚠ SANITY DUDOSA: solo {pos_frac_all:.0%} muestran tendencia esperada. "
              f"Registros quizás demasiado cortos/estables. Trayectoria INCONCLUSIVA.")

    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n─── PASO 1 — ¿Difieren los grupos en vigilancia? ────────────────────────")
    vigilance_markers = [
        ('mean_dta_Fz',          '(δ+θ)/α Fz',            'menos ortogonal (comparte var con â)'),
        ('mean_anteriorization', 'anteriorización alfa',   'más ortogonal — redistribución espacial'),
        ('mean_alpha_post',      'alfa posterior',         'parcialmente ortogonal'),
        ('mean_sem_proxy',       'delta Fp1+Fp2 [proxy]',  'NOTA: SEM 0.2-0.5 Hz no resolvible en 2s'),
        ('slope_dta_Fz',         'pendiente dta (traj)',   'trayectoria temporal'),
    ]

    paso1_rows = []
    print(f"  {'Marcador':<28}  {'d H>MDD':>8}  {'CI':>20}  {'p (MW)':>8}  {'sig':>4}  Nota")
    for col, label, nota in vigilance_markers:
        h_v = h[col].dropna().values
        m_v = m[col].dropna().values
        d   = cohens_d(h_v, m_v)
        lo, hi = boot_ci(h_v, m_v)
        _, p   = mannwhitneyu(h_v, m_v, alternative='two-sided')
        sig    = '*' if p < 0.05 else 'n.s.'
        print(f"  {label:<28}  d={d:+.3f}  CI=[{lo:+.3f},{hi:+.3f}]  p={p:.3f}  {sig:>4}  {nota}")
        paso1_rows.append({'marker': label, 'd': d, 'CI_lo': lo, 'CI_hi': hi, 'p': p, 'sig': sig})

    # Interpretation
    ortho_markers = ['mean_anteriorization', 'slope_dta_Fz']
    ortho_ds = [r for r in paso1_rows if r['marker'] in
                ['anteriorización alfa', 'pendiente dta (traj)']]
    ortho_ns = [r for r in ortho_ds if r['sig']=='n.s.']
    print()
    if len(ortho_ns) == len(ortho_ds):
        print("  PASO 1 INTERPRETACIÓN: marcadores ortogonales NO difieren entre grupos.")
        print("  → Arousal NO puede ser el driver único (confound debe diferir).")
        print("    Efecto consistente con estado tónico o rasgo.")
        paso1_verdict = "no_differ"
    else:
        print("  PASO 1 INTERPRETACIÓN: ≥1 marcador ortogonal difiere entre grupos.")
        print("  → Diferencia de vigilancia existe; Paso 2 determina si â persiste.")
        paso1_verdict = "differ"

    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n─── PASO 2 — â en ventanas de máxima alerta (top tercil) ──────────────")
    print(f"  Compuesto alertness = z(alpha_post) − z(anteriorización) − z(dta) − z(win_frac)")
    print(f"  Selección: top 1/3 ventanas por sujeto | min 10 ventanas requeridas")

    h_alert = h['ais_fz_alert'].dropna().values
    m_alert = m['ais_fz_alert'].dropna().values
    h_crude = h['ais_fz'].values
    m_crude = m['ais_fz'].values

    d_alert = cohens_d(h_alert, m_alert)
    lo_a, hi_a = boot_ci(h_alert, m_alert)
    d_crude = cohens_d(h_crude, m_crude)
    lo_c, hi_c = boot_ci(h_crude, m_crude)

    n_alert_mean_h = h['n_alert_win'].mean()
    n_alert_mean_m = m['n_alert_win'].mean()

    print(f"\n  AIS@Fz  {'Cond':18}  {'d':>7}  {'CI':>22}  N_win_medio")
    print(f"  {'':4}  {'crudo (all win)':18}  d={d_crude:+.3f}  "
          f"CI=[{lo_c:+.3f},{hi_c:+.3f}]  H={h['n_win'].mean():.0f} M={m['n_win'].mean():.0f}")
    print(f"  {'':4}  {'alert (top 1/3)':18}  d={d_alert:+.3f}  "
          f"CI=[{lo_a:+.3f},{hi_a:+.3f}]  H={n_alert_mean_h:.0f} M={n_alert_mean_m:.0f}")

    # Survival check
    if lo_a > 0:
        survives = "SOBREVIVE (CI excluye 0)"
    elif hi_a < 0:
        survives = "COLAPSA (CI negativo)"
    else:
        survives = "PARCIAL/AMBIGUO (CI cruza 0)"

    print(f"\n  d_alert={d_alert:+.3f}  CI=[{lo_a:+.3f},{hi_a:+.3f}]  → {survives}")

    # Scalp: all 19 channels in alert windows
    print(f"\n  Scalp alert (τ=1), top 1/3 ventanas:")
    print(f"  {'CH':5}  {'d_crudo':>8}  {'d_alert':>8}  {'Δd':>7}  {'CI_alert':>22}  Supervive")
    p2_rows = []
    for ch in CH_SHORT:
        h_c_arr = h[f'ais_{ch}'].values
        m_c_arr = m[f'ais_{ch}'].values
        h_a_arr = h[f'ais_alert_{ch}'].dropna().values
        m_a_arr = m[f'ais_alert_{ch}'].dropna().values
        if len(h_a_arr) < 5 or len(m_a_arr) < 5:
            continue
        dc = cohens_d(h_c_arr, m_c_arr)
        da = cohens_d(h_a_arr, m_a_arr)
        la, ha = boot_ci(h_a_arr, m_a_arr)
        surv = 'sí' if la > 0 else ('no' if ha < 0 else 'parcial')
        print(f"  {ch:5}  {dc:+8.3f}  {da:+8.3f}  {da-dc:+7.3f}  "
              f"[{la:+.3f},{ha:+.3f}]  {surv}")
        p2_rows.append({'ch': ch, 'd_crude': dc, 'd_alert': da,
                         'CI_lo': la, 'CI_hi': ha, 'survives': surv})

    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n─── PASO 3 — ANCOVA â ~ grupo + vigilancia (robustez) ──────────────────")
    print("  CAVEAT: vigilancia comparte varianza con el espectro; colapso ≠ confound.")
    print("  Ponderación: Pasos 1-2 tienen mayor peso interpretativo.\n")

    ancova_rows = []
    ais_all = all_df['ais_fz'].values
    grp_all = [0]*len(h) + [1]*len(m)
    for cov_col, cov_label in [
        ('mean_dta_Fz',          '(δ+θ)/α@Fz'),
        ('mean_anteriorization', 'anteriorización'),
        ('mean_alpha_post',      'alpha_post'),
    ]:
        cov_all = all_df[cov_col].values
        d_adj, lo, hi = ancova_partial_d(ais_all, grp_all, cov_all)
        r, _ = pearsonr(cov_all, ais_all)
        print(f"  adj {cov_label}: d={d_adj:+.3f}  CI=[{lo:+.3f},{hi:+.3f}]  "
              f"r(cov,ais)={r:+.3f}")
        ancova_rows.append({'covariate': cov_label, 'd_adj': d_adj,
                             'CI_lo': lo, 'CI_hi': hi, 'r_cov': r})

    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n─── VEREDICTO (pre-fijado) ─────────────────────────────────────────────")

    p1_no_diff = (paso1_verdict == "no_differ")
    p2_survives = (lo_a > 0)

    if p1_no_diff and p2_survives:
        verdict = "NO es somnolencia diferencial. Consistente con estado tónico o rasgo."
        print(f"  ✓ Grupos NO difieren en marcadores ortogonales de vigilancia (Paso 1)")
        print(f"  ✓ â sobrevive en ventanas de máxima alerta (d={d_alert:+.3f}, CI=[{lo_a:+.3f},{hi_a:+.3f}]) (Paso 2)")
        print(f"  → VEREDICTO: {verdict}")
    elif not p1_no_diff and not p2_survives:
        verdict = "Somnolencia/estado es driver potencial. Interpretar con cautela."
        print(f"  ⚠ Grupos difieren en vigilancia (Paso 1)")
        print(f"  ⚠ â colapsa en ventanas alerta (Paso 2)")
        print(f"  → VEREDICTO: {verdict}")
    elif p1_no_diff and not p2_survives:
        verdict = "AMBIGUO: grupos iguales en vigilancia pero â no sobrevive en alerta. Puede ser varianza reducida."
        print(f"  Grupos NO difieren en vigilancia (Paso 1) — pero â no sobrevive en top-tercil (Paso 2)")
        print(f"  → VEREDICTO: {verdict}")
    else:
        verdict = "MIXTO: grupos difieren en vigilancia, pero â sobrevive en ventanas alerta. Ambos factores presentes."
        print(f"  Grupos difieren en algún marcador de vigilancia (Paso 1)")
        print(f"  Pero â SOBREVIVE en ventanas alerta (Paso 2): d={d_alert:+.3f}, CI=[{lo_a:+.3f},{hi_a:+.3f}]")
        print(f"  → VEREDICTO: {verdict}")

    print(f"\n  LÍMITE DE ALCANCE: este análisis separa somnolencia FÁSICA y diferencias de")
    print(f"  distribución de vigilancia. NO separa arousal TÓNICO de rasgo (ambos presentes")
    print(f"  incluso en ventanas alerta). Conclusión alcanzable: 'no es somnolencia fásica'.")
    print(f"  Tónico-vs-rasgo requeriría manipulación externa o datos multi-sesión.")

    # Nota sobre TDBRAIN
    frac_change = abs(d_alert - d_crude) / abs(d_crude) if d_crude != 0 else 0
    if frac_change > 0.2:
        print(f"\n  NOTA INDIRECTA TDBRAIN: la estratificación modifica d en {frac_change:.0%}.")
        print(f"  Si el gap MDD TDBRAIN (d=+0.527 corregido) parcialmente refleja diferencia")
        print(f"  de vigilancia, el efecto en ventanas alerta podría ser {d_alert/d_crude*0.527:.3f}.")
        print(f"  (Hipótesis — no prueba; requiere replicación directa.)")

    print(f"\n{sep}")
    print(f"Guardando: {OUT_CSV}")

    # ── Save CSV ──
    rows_out = []
    # Subject-level
    for _, row in all_df.iterrows():
        r = {'subject': row['subject'], 'group': row['group'],
             'dur_s': row['dur_s'], 'n_win': row['n_win'],
             'ais_fz': row['ais_fz'], 'ais_fz_alert': row['ais_fz_alert'],
             'n_alert_win': row['n_alert_win'],
             'mean_dta_Fz': row['mean_dta_Fz'],
             'mean_anteriorization': row['mean_anteriorization'],
             'mean_alpha_post': row['mean_alpha_post'],
             'mean_sem_proxy': row['mean_sem_proxy'],
             'slope_dta_Fz': row['slope_dta_Fz'],
             'dta_first_half': row['dta_first_half'],
             'dta_second_half': row['dta_second_half']}
        for ch in CH_SHORT:
            r[f'ais_{ch}'] = row.get(f'ais_{ch}', np.nan)
            r[f'ais_alert_{ch}'] = row.get(f'ais_alert_{ch}', np.nan)
        rows_out.append(r)
    pd.DataFrame(rows_out).to_csv(OUT_CSV, index=False)

    # ── Stats summary CSV ──
    stat_rows = []
    stat_rows.append({'type': 'crude_fz', 'channel': 'Fz', 'd': d_crude,
                       'CI_lo': lo_c, 'CI_hi': hi_c, 'note': 'all windows'})
    stat_rows.append({'type': 'alert_fz', 'channel': 'Fz', 'd': d_alert,
                       'CI_lo': lo_a, 'CI_hi': hi_a, 'note': 'top-tercile alert windows'})
    for r in paso1_rows:
        stat_rows.append({'type': 'vigilance_group_diff', 'channel': 'Fz',
                          'd': r['d'], 'CI_lo': r['CI_lo'], 'CI_hi': r['CI_hi'],
                          'note': r['marker']})
    for r in p2_rows:
        stat_rows.append({'type': 'alert_scalp', 'channel': r['ch'],
                          'd': r['d_alert'], 'CI_lo': r['CI_lo'], 'CI_hi': r['CI_hi'],
                          'note': f"alert_window d_crude={r['d_crude']:+.3f}"})
    for r in ancova_rows:
        stat_rows.append({'type': 'ancova', 'channel': 'Fz',
                          'd': r['d_adj'], 'CI_lo': r['CI_lo'], 'CI_hi': r['CI_hi'],
                          'note': f"adj_{r['covariate']}"})
    OUT_STATS = OUT_DIR / 'mumtaz_vigilance_stats.csv'
    pd.DataFrame(stat_rows).to_csv(OUT_STATS, index=False)
    print(f"Stats guardadas: {OUT_STATS}")

if __name__ == '__main__':
    main()
