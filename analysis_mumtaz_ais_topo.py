#!/usr/bin/env python3
"""
analysis_mumtaz_ais_topo.py
MUMTAZ — Mapa topográfico de AIS (exploración pura, 19 canales)

Paso 0: Control positivo — Fz reproduce d≈+1.33
Paso 1: Mapa primario (linked-ear) + d_amp_adj + FDR (BH)
Paso 2: Calibración de inflación por selección (1000 perms, max |d|)
Paso 3: Mapa CSD — ¿el efecto se afila o es difuso?
"""
import warnings; warnings.filterwarnings('ignore')
import sys, json, numpy as np, pandas as pd
from pathlib import Path
from scipy.signal import butter, filtfilt, iirnotch
from scipy.stats import pearsonr, mannwhitneyu
import mne

sys.path.insert(0, str(Path(__file__).parent))
from ais_estimator import safe_ais, compute_ais_rest

# ─── Paths (overridden by run_all.py; defaults are portable) ─────────────────
MUMTAZ_DIR = Path('data/MUMTAZ')
OUT_DIR    = Path('outputs')
OUT_CSV    = OUT_DIR / 'mumtaz_ais_topo_results.csv'
OUT_JSON   = OUT_DIR / 'mumtaz_ais_topo_raw.json'

# ─── Channel config ───────────────────────────────────────────────────────────
COMMON_EEG = ['EEG Fp1-LE','EEG F3-LE','EEG C3-LE','EEG P3-LE','EEG O1-LE',
               'EEG F7-LE','EEG T3-LE','EEG T5-LE','EEG Fz-LE',
               'EEG Fp2-LE','EEG F4-LE','EEG C4-LE','EEG P4-LE','EEG O2-LE',
               'EEG F8-LE','EEG T4-LE','EEG T6-LE','EEG Cz-LE','EEG Pz-LE']
CH_SHORT   = ['Fp1','F3','C3','P3','O1','F7','T3','T5','Fz',
              'Fp2','F4','C4','P4','O2','F8','T4','T6','Cz','Pz']
N_CH = len(CH_SHORT)  # 19

# Standard 10-20 anatomical order for table display (anterior→posterior)
CH_DISPLAY_ORDER = [
    'Fp1','Fp2',           # frontopolar
    'F7','F3','Fz','F4','F8',  # frontal
    'T3','C3','Cz','C4','T4',  # central+temporal
    'T5','P3','Pz','P4','T6',  # parietal+temporal
    'O1','O2',             # occipital
]

ARTIFACT_FLAGS = {
    'Fp1': 'OCULAR', 'Fp2': 'OCULAR',
    'T3': 'MUSCULAR', 'T4': 'MUSCULAR',
    'T5': 'MUSCULAR', 'T6': 'MUSCULAR',
}

H_EXCL   = {'30'}
MDD_EXCL = {'34'}

# ─── Preprocessing (linked-ear, no CSD) ───────────────────────────────────────
def preprocess_le(fpath):
    """Return clean 19-ch linked-ear array + sf. Same pipeline as primary AIS."""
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
    return rc.get_data(), float(sf)  # (19, n_samples)

def preprocess_csd(fpath):
    """Same but with CSD applied after ICA."""
    clean, sf = preprocess_le(fpath)
    info = mne.create_info(ch_names=CH_SHORT, sfreq=sf, ch_types='eeg')
    rt   = mne.io.RawArray(clean, info, verbose=False)
    rt.set_montage('standard_1020', verbose=False)
    csd  = mne.preprocessing.compute_current_source_density(rt, verbose=False).get_data()
    return csd, sf

# ─── AIS for all 19 channels ──────────────────────────────────────────────────
def compute_ais_19ch(data, sf):
    """Returns (19,) array of AIS values, NaN if degenerate."""
    vals = []
    for i in range(N_CH):
        v = compute_ais_rest(data[i], sfreq=sf, window_sec=2.0,
                              lag=1, n_bins=4, min_windows=10)
        vals.append(v)
    return np.array(vals)

# ─── Subject loop ─────────────────────────────────────────────────────────────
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

def run_all():
    subjects = get_subjects()
    h_n   = sum(1 for v in subjects.values() if v['group']=='H')
    mdd_n = sum(1 for v in subjects.values() if v['group']=='MDD')
    print(f"Subjects: H={h_n}, MDD={mdd_n}")

    records = []
    for name, meta in sorted(subjects.items()):
        try:
            print(f"  {name}...", end=' ', flush=True)
            data_le, sf = preprocess_le(meta['fpath'])
            ais_le      = compute_ais_19ch(data_le, sf)
            rms_le      = np.std(data_le, axis=1)  # (19,) — channel amplitudes

            data_csd, _ = preprocess_csd(meta['fpath'])
            ais_csd     = compute_ais_19ch(data_csd, sf)

            rec = {'group': meta['group'], 'subject': name}
            for i, ch in enumerate(CH_SHORT):
                rec[f'ais_{ch}']     = float(ais_le[i])
                rec[f'rms_{ch}']     = float(rms_le[i])
                rec[f'ais_csd_{ch}'] = float(ais_csd[i])
            records.append(rec)
            print("OK")
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"ERROR: {e}")
            records.append({'group': meta['group'], 'subject': name, 'error': str(e)})
    return records

# ─── Statistics ───────────────────────────────────────────────────────────────
def cohens_d(a, b):
    a, b = np.asarray(a,float), np.asarray(b,float)
    sp = np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
    return float((a.mean()-b.mean())/sp) if sp > 0 else 0.

def boot_ci(a, b, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    ds  = [cohens_d(rng.choice(a,len(a),True), rng.choice(b,len(b),True))
           for _ in range(n)]
    return float(np.percentile(ds,2.5)), float(np.percentile(ds,97.5))

def bh_fdr(pvals, alpha=0.05):
    """Benjamini-Hochberg FDR correction. Returns adjusted p-values."""
    pvals = np.asarray(pvals, float)
    n = len(pvals)
    sorted_idx = np.argsort(pvals)
    sorted_p   = pvals[sorted_idx]
    adj        = np.minimum(1., sorted_p * n / (np.arange(n)+1.))
    for i in range(n-2, -1, -1):
        adj[i] = min(adj[i], adj[i+1])
    out = np.empty(n)
    out[sorted_idx] = adj
    return out

def d_amp_adjusted(ais_arr, rms_arr, groups):
    """d after regressing out channel RMS amplitude."""
    coef = np.polyfit(rms_arr, ais_arr, 1)
    resid = ais_arr - np.polyval(coef, rms_arr)
    h_r = resid[groups == 0]
    m_r = resid[groups == 1]
    return cohens_d(h_r, m_r), h_r, m_r

def compute_channel_stats(records):
    valid  = [r for r in records if 'error' not in r]
    h_recs = [r for r in valid if r['group']=='H']
    m_recs = [r for r in valid if r['group']=='MDD']
    groups = np.array([0]*len(h_recs) + [1]*len(m_recs))
    all_r  = h_recs + m_recs
    print(f"Valid subjects: H={len(h_recs)}, MDD={len(m_recs)}")

    rows_le  = []   # linked-ear
    rows_csd = []   # CSD

    pvals_le = []
    for ch in CH_SHORT:
        k_le  = f'ais_{ch}'
        k_csd = f'ais_csd_{ch}'
        k_rms = f'rms_{ch}'

        h_le  = np.array([r[k_le] for r in h_recs  if k_le in r and np.isfinite(r[k_le])])
        m_le  = np.array([r[k_le] for r in m_recs  if k_le in r and np.isfinite(r[k_le])])
        rms_v = np.array([r[k_rms] for r in all_r  if k_rms in r and np.isfinite(r[k_rms])])
        ais_v = np.array([r[k_le] for r in all_r   if k_le in r and np.isfinite(r[k_le])])

        d_raw  = cohens_d(h_le, m_le)
        lo, hi = boot_ci(h_le, m_le)
        _, p   = mannwhitneyu(h_le, m_le, alternative='two-sided')
        pvals_le.append(float(p))

        # Amplitude adjustment (linked-ear only — RMS meaningful in µV)
        d_adj, h_r, m_r = d_amp_adjusted(ais_v, rms_v, groups)
        lo_adj, hi_adj  = boot_ci(h_r, m_r)

        rows_le.append({
            'channel': ch,
            'mean_H':    round(float(h_le.mean()),  4),
            'mean_MDD':  round(float(m_le.mean()), 4),
            'd_raw':     round(d_raw, 3),
            'CI_lo':     round(lo, 3), 'CI_hi': round(hi, 3),
            'd_adj':     round(d_adj, 3),
            'CI_adj_lo': round(lo_adj, 3), 'CI_adj_hi': round(hi_adj, 3),
            'p':         round(float(p), 4),
            'flag':      ARTIFACT_FLAGS.get(ch, ''),
        })

        # CSD
        h_csd = np.array([r[k_csd] for r in h_recs if k_csd in r and np.isfinite(r[k_csd])])
        m_csd = np.array([r[k_csd] for r in m_recs if k_csd in r and np.isfinite(r[k_csd])])
        d_csd  = cohens_d(h_csd, m_csd)
        lo_csd, hi_csd = boot_ci(h_csd, m_csd)
        rows_csd.append({'channel': ch, 'd_csd': round(d_csd, 3),
                          'CI_lo_csd': round(lo_csd, 3), 'CI_hi_csd': round(hi_csd, 3),
                          'mean_H_csd': round(float(h_csd.mean()), 4),
                          'mean_MDD_csd': round(float(m_csd.mean()), 4)})

    # BH FDR
    p_fdr = bh_fdr(pvals_le)
    for i, row in enumerate(rows_le):
        row['p_FDR'] = round(float(p_fdr[i]), 4)
        row['FDR_sig'] = 'sig' if p_fdr[i] < 0.05 else ''

    df_le  = pd.DataFrame(rows_le)
    df_csd = pd.DataFrame(rows_csd)
    df     = df_le.merge(df_csd, on='channel')
    return df, groups, all_r

# ─── Permutation calibration ──────────────────────────────────────────────────
def permutation_max_d(records, n_perm=1000, seed=42):
    """Empirical distribution of max |d| over 19 channels under null (label shuffle)."""
    valid  = [r for r in records if 'error' not in r]
    h_recs = [r for r in valid if r['group']=='H']
    m_recs = [r for r in valid if r['group']=='MDD']
    n_h, n_m = len(h_recs), len(m_recs)

    # Build (N, 19) AIS matrix
    all_r = h_recs + m_recs
    ais_mat = np.array([[r.get(f'ais_{ch}', np.nan) for ch in CH_SHORT]
                         for r in all_r])  # (56, 19)
    true_labels = np.array([0]*n_h + [1]*n_m)

    # Observed max |d|
    obs_ds = []
    for ch_idx in range(N_CH):
        vals = ais_mat[:, ch_idx]
        mask = np.isfinite(vals)
        h_v = vals[mask & (true_labels == 0)]
        m_v = vals[mask & (true_labels == 1)]
        obs_ds.append(abs(cohens_d(h_v, m_v)))
    obs_max = max(obs_ds)
    obs_max_ch = CH_SHORT[np.argmax(obs_ds)]

    # Null distribution
    rng = np.random.default_rng(seed)
    null_max = []
    for _ in range(n_perm):
        perm_labels = rng.permutation(true_labels)
        perm_ds = []
        for ch_idx in range(N_CH):
            vals = ais_mat[:, ch_idx]
            mask = np.isfinite(vals)
            h_v = vals[mask & (perm_labels == 0)]
            m_v = vals[mask & (perm_labels == 1)]
            perm_ds.append(abs(cohens_d(h_v, m_v)))
        null_max.append(max(perm_ds))

    null_max = np.array(null_max)
    p_sel = float(np.mean(null_max >= obs_max))
    pct95 = float(np.percentile(null_max, 95))
    pct99 = float(np.percentile(null_max, 99))

    return {
        'obs_max_d':     round(obs_max, 3),
        'obs_max_ch':    obs_max_ch,
        'p_selection':   round(p_sel, 4),
        'null_mean':     round(float(null_max.mean()), 3),
        'null_p95':      round(pct95, 3),
        'null_p99':      round(pct99, 3),
        'null_dist':     null_max.tolist(),
        'all_obs_ds':    {ch: round(d, 3) for ch, d in zip(CH_SHORT, obs_ds)},
    }

# ─── Print results ────────────────────────────────────────────────────────────
def print_results(df, perm_result):
    print("\n" + "="*105)
    print("MUMTAZ — MAPA TOPOGRÁFICO AIS (exploración pura)")
    print("="*105)

    # ── Control positivo ──────────────────────────────────────────────────────
    fz_row = df[df['channel']=='Fz'].iloc[0]
    d_fz = fz_row['d_raw']
    ok = abs(d_fz - 1.327) <= 0.10
    status = f"✓ REPRODUCE ({d_fz:+.3f} vs referencia +1.327)" if ok \
             else f"✗ DIVERGE ({d_fz:+.3f} vs referencia +1.327) — revisar pipeline"
    print(f"\n── PASO 0: CONTROL POSITIVO (Fz d≈+1.33) ──────────────────────────")
    print(f"  Fz: mean_H={fz_row['mean_H']:.4f}  mean_MDD={fz_row['mean_MDD']:.4f}  "
          f"d={d_fz:+.3f}  CI=[{fz_row['CI_lo']:+.3f},{fz_row['CI_hi']:+.3f}]")
    print(f"  {status}")
    if not ok:
        print("  PARAR — no interpretar el mapa.")
        return

    # ── Paso 1: mapa primario ────────────────────────────────────────────────
    print(f"\n── PASO 1: MAPA PRIMARIO (linked-ear, N_H={df['channel'].count()}) ────────────")
    header = (f"{'CH':5} {'mean_H':8} {'mean_MDD':9} {'d_raw':7} {'CI_raw':14} "
              f"{'d_adj':7} {'CI_adj':14} {'p':7} {'p_FDR':7} {'FDR':4} {'flag':8}")
    print(header)
    print("-"*105)

    # Display in anatomical order
    for ch in CH_DISPLAY_ORDER:
        r = df[df['channel']==ch]
        if r.empty: continue
        r = r.iloc[0]
        fdr_mark = '★' if r['FDR_sig']=='sig' else ' '
        flag = r['flag'] if r['flag'] else ''
        d_str   = f"{r['d_raw']:+.3f}"
        ci_str  = f"[{r['CI_lo']:+.3f},{r['CI_hi']:+.3f}]"
        adj_str = f"{r['d_adj']:+.3f}"
        ci_adj  = f"[{r['CI_adj_lo']:+.3f},{r['CI_adj_hi']:+.3f}]"
        p_str   = f"{r['p']:.4f}"
        pfdr    = f"{r['p_FDR']:.4f}"
        print(f"{ch:5} {r['mean_H']:8.4f} {r['mean_MDD']:9.4f} "
              f"{d_str:7} {ci_str:14} "
              f"{adj_str:7} {ci_adj:14} "
              f"{p_str:7} {pfdr:7} {fdr_mark:4} {flag}")

    n_sig_raw = sum(1 for _, r in df.iterrows()
                    if r['CI_lo'] > 0 and abs(r['d_raw']) >= 0.40)
    n_fdr     = df['FDR_sig'].eq('sig').sum()
    print(f"\n  Canales con |d|≥0.40, CI>0 (raw): {n_sig_raw}/19")
    print(f"  Canales que sobreviven FDR q<0.05: {n_fdr}/19")
    if n_fdr > 0:
        fdr_chs = df[df['FDR_sig']=='sig']['channel'].tolist()
        print(f"  FDR survivors: {fdr_chs}")

    # ── Paso 2: calibración inflación ────────────────────────────────────────
    print(f"\n── PASO 2: CALIBRACIÓN INFLACIÓN POR SELECCIÓN (1000 perms) ────────")
    pr = perm_result
    print(f"  Observado  max |d| = {pr['obs_max_d']:.3f}  (canal: {pr['obs_max_ch']})")
    print(f"  Null media          = {pr['null_mean']:.3f}")
    print(f"  Null p95            = {pr['null_p95']:.3f}")
    print(f"  Null p99            = {pr['null_p99']:.3f}")
    print(f"  p(selección)        = {pr['p_selection']:.4f}  "
          f"(fracción perms con max_null ≥ {pr['obs_max_d']:.3f})")
    if pr['p_selection'] < 0.05:
        print(f"  → El canal ganador supera la nube nula (p={pr['p_selection']:.4f})")
        print(f"    Aun así, el d={pr['obs_max_d']:.3f} ESTÁ INFLADO POR SELECCIÓN sobre 19.")
    else:
        print(f"  → El max observado NO supera la nube nula (p={pr['p_selection']:.4f})")
        print(f"    Cualquier d observado podría ser ruido de selección.")

    print(f"\n  *** NOTA OBLIGATORIA ***")
    print(f"  El d del canal ganador ({pr['obs_max_ch']}, d={pr['obs_max_d']:.3f}) está")
    print(f"  inflado por haber seleccionado el mayor de 19 comparaciones.")
    print(f"  Es una HIPÓTESIS generada, NO un resultado confirmado.")
    print(f"  Debe pre-registrarse y testearse en otra base independiente.")

    # ── Paso 3: mapa CSD ─────────────────────────────────────────────────────
    print(f"\n── PASO 3: MAPA CSD (Laplaciano) ────────────────────────────────────")
    print(f"  {'CH':5} {'d_LE(raw)':10} {'d_CSD':7} {'CI_CSD':14} {'Δd':7} descripción")
    print(f"  {'-'*70}")
    for ch in CH_DISPLAY_ORDER:
        r = df[df['channel']==ch]
        if r.empty: continue
        r = r.iloc[0]
        delta = r['d_csd'] - r['d_raw']
        if abs(delta) > 0.30:
            note = f"Δ={delta:+.2f} cambio notable"
        elif r['d_csd'] * r['d_raw'] < 0:
            note = "inversión de signo"
        else:
            note = ""
        ci_csd = f"[{r['CI_lo_csd']:+.3f},{r['CI_hi_csd']:+.3f}]"
        print(f"  {ch:5} {r['d_raw']:+.3f}{'★' if r['FDR_sig']=='sig' else ' ':6} "
              f"{r['d_csd']:+.3f}  {ci_csd:14} {delta:+.3f}  {note}")

    # ── Descripción topográfica ───────────────────────────────────────────────
    print(f"\n── DESCRIPCIÓN TOPOGRÁFICA ─────────────────────────────────────────")
    frontal_chs  = ['Fp1','Fp2','F7','F3','Fz','F4','F8']
    central_chs  = ['C3','Cz','C4']
    parietal_chs = ['P3','Pz','P4']
    temporal_chs = ['T3','T4','T5','T6']
    occipital_chs= ['O1','O2']

    def region_mean_d(chs, col='d_raw'):
        vals = [df[df['channel']==ch][col].values[0]
                for ch in chs if not df[df['channel']==ch].empty]
        return float(np.mean(vals)) if vals else np.nan

    def region_mean_d_csd(chs):
        return region_mean_d(chs, 'd_csd')

    print(f"\n  Región          d_raw(mean)  d_CSD(mean)  Δ")
    for label, chs in [('Frontal (7ch)', frontal_chs),
                        ('Central (3ch)', central_chs),
                        ('Parietal (3ch)', parietal_chs),
                        ('Temporal (4ch)', temporal_chs),
                        ('Occipital (2ch)', occipital_chs)]:
        dr = region_mean_d(chs)
        dc = region_mean_d_csd(chs)
        print(f"  {label:17} {dr:+.3f}       {dc:+.3f}       {dc-dr:+.3f}")

    # Topographic pattern characterization
    d_frontal  = region_mean_d(frontal_chs)
    d_central  = region_mean_d(central_chs)
    d_parietal = region_mean_d(parietal_chs)
    d_occip    = region_mean_d(occipital_chs)

    print(f"\n  Patrón primario (linked-ear):")
    if d_frontal > max(d_central, d_parietal, d_occip) + 0.15:
        print(f"  → FRONTAL ESPECÍFICO (d_frontal={d_frontal:+.3f} >> {max(d_central,d_parietal,d_occip):+.3f} otros)")
    else:
        print(f"  → DIFUSO — los efectos no se concentran en frontal")
        print(f"    frontal={d_frontal:+.3f}  central={d_central:+.3f}  "
              f"parietal={d_parietal:+.3f}  occipital={d_occip:+.3f}")

    d_frontal_csd  = region_mean_d_csd(frontal_chs)
    d_central_csd  = region_mean_d_csd(central_chs)
    d_parietal_csd = region_mean_d_csd(parietal_chs)
    print(f"\n  Patrón CSD (Laplaciano):")
    if d_frontal_csd > max(d_central_csd, d_parietal_csd) + 0.15:
        print(f"  → AFILA en frontal post-CSD: frontal={d_frontal_csd:+.3f} >> resto")
        print(f"  → Consistente con fuente frontal local (señal no puramente difusa)")
    else:
        ratio = (d_frontal_csd / d_frontal) if d_frontal != 0 else 0
        print(f"  → Se ATENÚA uniformemente post-CSD (ratio={ratio:.2f}) — señal difusa/global")


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    records = run_all()

    with open(OUT_JSON, 'w') as f:
        json.dump(records, f, indent=2, default=lambda x: None if np.isnan(x) else float(x))
    print(f"\nSaved raw JSON: {OUT_JSON.name}")

    df, groups, all_r = compute_channel_stats(records)
    perm_result       = permutation_max_d(records, n_perm=1000, seed=42)

    print_results(df, perm_result)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved CSV: {OUT_CSV.name}")
