#!/usr/bin/env python3
"""
analysis_mumtaz_ais_lag_sensitivity.py
MUMTAZ — Sensibilidad de AIS por zona y lag (19 canales × τ={1,2,3})

Paso 0: control positivo τ=1@Fz reproduce d≈+1.33
Paso 1: grid 57 celdas, d_raw + d_adj + FDR(BH-57)
Paso 2: curvas de decaimiento por zona/grupo
Paso 3: referencia AR(1) — decaimiento empírico vs predicho
Paso 4: permutación max|d| sobre 57 celdas
"""
import warnings; warnings.filterwarnings('ignore')
import sys, json, numpy as np, pandas as pd
from pathlib import Path
from itertools import product
from scipy.signal import butter, filtfilt, iirnotch
from scipy.stats import mannwhitneyu, pearsonr
import mne

sys.path.insert(0, str(Path(__file__).parent))
from ais_estimator import safe_ais, compute_ais_rest

# ─── Config (overridden by run_all.py; defaults are portable) ────────────────
MUMTAZ_DIR = Path('data/MUMTAZ')
TOPO_JSON  = Path('outputs/mumtaz_ais_topo_raw.json')
OUT_DIR    = Path('outputs')
LAGS       = [1, 2, 3]

COMMON_EEG = ['EEG Fp1-LE','EEG F3-LE','EEG C3-LE','EEG P3-LE','EEG O1-LE',
               'EEG F7-LE','EEG T3-LE','EEG T5-LE','EEG Fz-LE',
               'EEG Fp2-LE','EEG F4-LE','EEG C4-LE','EEG P4-LE','EEG O2-LE',
               'EEG F8-LE','EEG T4-LE','EEG T6-LE','EEG Cz-LE','EEG Pz-LE']
CH_SHORT   = ['Fp1','F3','C3','P3','O1','F7','T3','T5','Fz',
              'Fp2','F4','C4','P4','O2','F8','T4','T6','Cz','Pz']
N_CH = 19

ARTIFACT_FLAGS = {
    'Fp1':'OCULAR','Fp2':'OCULAR',
    'T3':'MUSCULAR','T4':'MUSCULAR','T5':'MUSCULAR','T6':'MUSCULAR',
}
# Anatomical display order
CH_ORDER = ['Fp1','Fp2','F7','F3','Fz','F4','F8',
            'T3','C3','Cz','C4','T4',
            'T5','P3','Pz','P4','T6','O1','O2']
REGIONS = {
    'Frontal':  ['Fp1','Fp2','F3','F4','F7','F8','Fz'],
    'Central':  ['C3','Cz','C4'],
    'Parietal': ['P3','Pz','P4'],
    'Temporal': ['T3','T4','T5','T6'],
    'Occipital':['O1','O2'],
}
H_EXCL, MDD_EXCL = {'30'}, {'34'}

# ─── Preprocessing ────────────────────────────────────────────────────────────
def preprocess_le(fpath):
    raw = mne.io.read_raw_edf(str(fpath), preload=True, verbose=False)
    sf  = raw.info['sfreq']
    raw.pick_channels(COMMON_EEG, ordered=True)
    data = raw.get_data()
    b, a   = butter(4, [1., 40.], btype='bandpass', fs=sf)
    data   = filtfilt(b, a, data, axis=1)
    b_n, a_n = iirnotch(50., Q=35, fs=sf)
    data   = filtfilt(b_n, a_n, data, axis=1)
    raw_f  = mne.io.RawArray(data, raw.info, verbose=False)
    ica    = mne.preprocessing.ICA(n_components=15, random_state=42, max_iter=800,
                                    method='fastica', verbose=False)
    ica.fit(raw_f, verbose=False)
    src  = ica.get_sources(raw_f).get_data()
    bad  = [ci for ci in range(src.shape[0])
            if abs(pearsonr(src[ci], data[0])[0]) > 0.3]
    ica.exclude = bad
    rc = raw_f.copy(); ica.apply(rc, verbose=False)
    return rc.get_data(), float(sf)   # (19, T)

# ─── AR(1) reference ─────────────────────────────────────────────────────────
def autocorr_lag1(signal):
    """Lag-1 autocorrelation of a 1D signal."""
    s = signal - signal.mean()
    c0 = np.dot(s, s)
    if c0 < 1e-20: return 0.
    return float(np.dot(s[:-1], s[1:]) / c0)

def ais_ar1_bits(rho, tau):
    """Theoretical AIS of an AR(1) with autocorr rho at lag tau (bits, Gaussian)."""
    val = 1.0 - rho ** (2 * tau)
    if val <= 1e-12 or val >= 1.0: return np.nan
    return float(-0.5 * np.log2(val))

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

def load_tau1_from_json():
    """Load precomputed τ=1 AIS values from topo analysis to avoid re-running ICA."""
    with open(TOPO_JSON) as f: recs = json.load(f)
    return {r['subject']: r for r in recs if 'error' not in r}

def run_all():
    tau1_cache = load_tau1_from_json()
    subjects   = get_subjects()
    h_n   = sum(1 for v in subjects.values() if v['group']=='H')
    mdd_n = sum(1 for v in subjects.values() if v['group']=='MDD')
    print(f"Subjects: H={h_n}, MDD={mdd_n}  |  τ=1 from cache, computing τ=2,3 + autocorr")

    records = []
    for name, meta in sorted(subjects.items()):
        rec = {'group': meta['group'], 'subject': name}
        # τ=1: pull from topo JSON
        cached = tau1_cache.get(name, {})
        for ch in CH_SHORT:
            rec[f'ais_{ch}_tau1'] = cached.get(f'ais_{ch}')
            rec[f'rms_{ch}']      = cached.get(f'rms_{ch}')

        # τ=2,3: need to re-preprocess (also need autocorr)
        try:
            print(f"  {name}...", end=' ', flush=True)
            data, sf = preprocess_le(meta['fpath'])
            for i, ch in enumerate(CH_SHORT):
                sig = data[i]
                rec[f'ais_{ch}_tau2'] = compute_ais_rest(
                    sig, sfreq=sf, window_sec=2.0, lag=2, n_bins=4, min_windows=10)
                rec[f'ais_{ch}_tau3'] = compute_ais_rest(
                    sig, sfreq=sf, window_sec=2.0, lag=3, n_bins=4, min_windows=10)
                rec[f'ac_{ch}']       = autocorr_lag1(sig)
            print("OK")
        except Exception as e:
            print(f"ERROR: {e}")
            rec['error'] = str(e)
        records.append(rec)
    return records

# ─── Statistics ───────────────────────────────────────────────────────────────
def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
    return float((a.mean()-b.mean())/sp) if sp > 0 else 0.

def boot_ci(a, b, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    ds  = [cohens_d(rng.choice(a,len(a),True), rng.choice(b,len(b),True)) for _ in range(n)]
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))

def bh_fdr(pvals):
    pvals = np.asarray(pvals, float)
    n = len(pvals)
    si = np.argsort(pvals)
    adj = np.minimum(1., pvals[si] * n / (np.arange(n)+1.))
    for i in range(n-2, -1, -1): adj[i] = min(adj[i], adj[i+1])
    out = np.empty(n); out[si] = adj
    return out

def d_amp_adjusted(ais_arr, rms_arr):
    """Return d of AIS residuals after regressing out RMS amplitude."""
    valid = np.isfinite(ais_arr) & np.isfinite(rms_arr)
    if valid.sum() < 6: return np.nan, np.full(len(ais_arr), np.nan)
    coef  = np.polyfit(rms_arr[valid], ais_arr[valid], 1)
    resid = np.full(len(ais_arr), np.nan)
    resid[valid] = ais_arr[valid] - np.polyval(coef, rms_arr[valid])
    return resid

# ─── Main statistics ─────────────────────────────────────────────────────────
def compute_grid_stats(records):
    valid  = [r for r in records if 'error' not in r]
    h_recs = [r for r in valid if r['group']=='H']
    m_recs = [r for r in valid if r['group']=='MDD']
    all_r  = h_recs + m_recs
    groups = np.array([0]*len(h_recs) + [1]*len(m_recs))
    print(f"Valid: H={len(h_recs)}, MDD={len(m_recs)}")

    rows, pvals = [], []
    for ch in CH_SHORT:
        rms_all = np.array([r.get(f'rms_{ch}', np.nan) for r in all_r], float)
        for tau in LAGS:
            key = f'ais_{ch}_tau{tau}'
            h_v  = np.array([r.get(key, np.nan) for r in h_recs], float)
            m_v  = np.array([r.get(key, np.nan) for r in m_recs], float)
            all_v = np.array([r.get(key, np.nan) for r in all_r], float)
            hv, mv = h_v[np.isfinite(h_v)], m_v[np.isfinite(m_v)]

            d_raw = cohens_d(hv, mv)
            lo, hi = boot_ci(hv, mv)
            _, p   = mannwhitneyu(hv, mv, alternative='two-sided')

            resid  = d_amp_adjusted(all_v, rms_all)
            h_r = resid[groups==0]; h_r = h_r[np.isfinite(h_r)]
            m_r = resid[groups==1]; m_r = m_r[np.isfinite(m_r)]
            if len(h_r) > 3 and len(m_r) > 3:
                d_adj = cohens_d(h_r, m_r)
                lo_adj, hi_adj = boot_ci(h_r, m_r)
            else:
                d_adj = lo_adj = hi_adj = np.nan

            pvals.append(float(p))
            rows.append({
                'channel': ch, 'tau': tau,
                'mean_H':   round(float(hv.mean()), 4),
                'mean_MDD': round(float(mv.mean()), 4),
                'd_raw':    round(d_raw, 3),
                'CI_lo':    round(lo, 3), 'CI_hi': round(hi, 3),
                'd_adj':    round(d_adj, 3) if np.isfinite(d_adj) else np.nan,
                'CI_adj_lo':round(lo_adj, 3) if np.isfinite(lo_adj) else np.nan,
                'CI_adj_hi':round(hi_adj, 3) if np.isfinite(hi_adj) else np.nan,
                'p': round(float(p), 4),
                'flag': ARTIFACT_FLAGS.get(ch, ''),
            })

    p_fdr = bh_fdr(pvals)
    for i, row in enumerate(rows):
        row['p_FDR']   = round(float(p_fdr[i]), 4)
        row['FDR_sig'] = 'sig' if p_fdr[i] < 0.05 else ''

    return pd.DataFrame(rows), h_recs, m_recs, all_r, groups

# ─── AR(1) reference ─────────────────────────────────────────────────────────
def compute_ar1_reference(h_recs, m_recs):
    """Compare empirical AIS(τ) to AR(1) prediction per channel per group."""
    out = []
    for ch in CH_SHORT:
        for grp_label, recs in [('H', h_recs), ('MDD', m_recs)]:
            ac  = np.array([r.get(f'ac_{ch}', np.nan) for r in recs], float)
            mean_rho = float(np.nanmean(ac))

            emp_tau, ar1_tau, ratio_tau = {}, {}, {}
            for tau in LAGS:
                key  = f'ais_{ch}_tau{tau}'
                vals = np.array([r.get(key, np.nan) for r in recs], float)
                emp_tau[tau] = float(np.nanmean(vals))
                ar1_tau[tau] = ais_ar1_bits(mean_rho, tau)

            # Normalized ratio vs τ=1
            for tau in [2, 3]:
                e1 = emp_tau[1]; e_t = emp_tau[tau]
                a1 = ar1_tau[1]; a_t = ar1_tau[tau]
                emp_r = e_t / e1 if (e1 > 0 and np.isfinite(e_t)) else np.nan
                ar1_r = a_t / a1 if (a1 is not None and a1 > 0 and np.isfinite(a_t)) else np.nan
                ratio_tau[tau] = (emp_r, ar1_r)

            out.append({
                'channel': ch, 'group': grp_label,
                'mean_rho': round(mean_rho, 4),
                'ais_emp_t1': round(emp_tau[1], 4),
                'ais_emp_t2': round(emp_tau[2], 4),
                'ais_emp_t3': round(emp_tau[3], 4),
                'ais_ar1_t1': round(ar1_tau[1], 4) if ar1_tau[1] else np.nan,
                'ais_ar1_t2': round(ar1_tau[2], 4) if ar1_tau[2] else np.nan,
                'ais_ar1_t3': round(ar1_tau[3], 4) if ar1_tau[3] else np.nan,
                'ratio_emp_t2': round(ratio_tau[2][0], 4) if np.isfinite(ratio_tau[2][0]) else np.nan,
                'ratio_ar1_t2': round(ratio_tau[2][1], 4) if np.isfinite(ratio_tau[2][1]) else np.nan,
                'ratio_emp_t3': round(ratio_tau[3][0], 4) if np.isfinite(ratio_tau[3][0]) else np.nan,
                'ratio_ar1_t3': round(ratio_tau[3][1], 4) if np.isfinite(ratio_tau[3][1]) else np.nan,
            })
    return pd.DataFrame(out)

# ─── Permutation max|d| over 57 cells ────────────────────────────────────────
def permutation_max_d(records, n_perm=1000, seed=42):
    valid  = [r for r in records if 'error' not in r]
    h_recs = [r for r in valid if r['group']=='H']
    m_recs = [r for r in valid if r['group']=='MDD']
    all_r  = h_recs + m_recs
    n_h, n_m = len(h_recs), len(m_recs)
    true_labels = np.array([0]*n_h + [1]*n_m)

    cells = [(ch, tau) for ch in CH_SHORT for tau in LAGS]  # 57

    mat = np.array([[r.get(f'ais_{ch}_tau{tau}', np.nan) for ch, tau in cells]
                    for r in all_r], float)  # (56, 57)

    obs_ds = []
    for j, (ch, tau) in enumerate(cells):
        col  = mat[:, j]
        mask = np.isfinite(col)
        hv   = col[mask & (true_labels==0)]
        mv   = col[mask & (true_labels==1)]
        obs_ds.append(abs(cohens_d(hv, mv)))
    obs_max  = max(obs_ds)
    obs_max_cell = cells[int(np.argmax(obs_ds))]

    rng = np.random.default_rng(seed)
    null_max = []
    for _ in range(n_perm):
        perm = rng.permutation(true_labels)
        ds_p = []
        for j in range(len(cells)):
            col  = mat[:, j]
            mask = np.isfinite(col)
            hv   = col[mask & (perm==0)]
            mv   = col[mask & (perm==1)]
            ds_p.append(abs(cohens_d(hv, mv)))
        null_max.append(max(ds_p))

    null_max = np.array(null_max)
    return {
        'obs_max_d':   round(obs_max, 3),
        'obs_max_cell': obs_max_cell,
        'p_selection': round(float(np.mean(null_max >= obs_max)), 4),
        'null_mean':   round(float(null_max.mean()), 3),
        'null_p95':    round(float(np.percentile(null_max, 95)), 3),
        'null_p99':    round(float(np.percentile(null_max, 99)), 3),
        'null_dist':   null_max.tolist(),
        'all_obs_ds':  {f'{ch}_t{tau}': round(d,3) for (ch,tau), d in zip(cells, obs_ds)},
    }

# ─── Print ────────────────────────────────────────────────────────────────────
def print_results(df, ar1_df, perm):
    print("\n" + "="*110)
    print("MUMTAZ — SENSIBILIDAD AIS POR LAG (19 canales × τ={1,2,3} = 57 celdas)")
    print("="*110)

    # Paso 0 control
    fz1 = df[(df['channel']=='Fz') & (df['tau']==1)].iloc[0]
    ok  = abs(fz1['d_raw'] - 1.327) <= 0.10
    print(f"\n── PASO 0: CONTROL POSITIVO ───────────────────────────────────────────────")
    print(f"  Fz τ=1: d={fz1['d_raw']:+.3f}  CI=[{fz1['CI_lo']:+.3f},{fz1['CI_hi']:+.3f}]  "
          f"referencia=+1.327  → {'✓ REPRODUCE' if ok else '✗ DIVERGE — PARAR'}")
    if not ok: return

    # Paso 1 grid
    print(f"\n── PASO 1: GRID 57 CELDAS (orden electrodo, luego τ) ─────────────────────")
    hdr = (f"{'CH':5}{'τ':3} {'mean_H':8} {'mean_MDD':9} {'d_raw':7} {'CI_raw':14} "
           f"{'d_adj':7} {'CI_adj':14} {'p':7} {'p_FDR':7} {'FDR':4} {'flag':8}")
    print(hdr); print("-"*110)
    for ch in CH_ORDER:
        for tau in LAGS:
            rows = df[(df['channel']==ch) & (df['tau']==tau)]
            if rows.empty: continue
            r = rows.iloc[0]
            fdr_mark = '★' if r['FDR_sig']=='sig' else ' '
            ci_raw = f"[{r['CI_lo']:+.3f},{r['CI_hi']:+.3f}]"
            ci_adj = (f"[{r['CI_adj_lo']:+.3f},{r['CI_adj_hi']:+.3f}]"
                      if pd.notna(r['CI_adj_lo']) else '  [—,—]  ')
            d_adj_str = (f"{r['d_adj']:+.3f}" if pd.notna(r['d_adj']) else '  —   ')
            print(f"{ch:5}{tau:3} {r['mean_H']:8.4f} {r['mean_MDD']:9.4f} "
                  f"{r['d_raw']:+.3f}  {ci_raw:14} "
                  f"{d_adj_str:7}  {ci_adj:14} "
                  f"{r['p']:7.4f} {r['p_FDR']:7.4f} {fdr_mark:4} {r['flag']}")

    n_fdr = df['FDR_sig'].eq('sig').sum()
    print(f"\n  FDR-57 survivors (q<0.05): {n_fdr}/57")
    if n_fdr > 0:
        surv = df[df['FDR_sig']=='sig'][['channel','tau','d_raw']].values
        for ch, tau, d in surv:
            print(f"    {ch} τ={int(tau)}: d={d:+.3f}")

    # Paso 2 decay curves
    print(f"\n── PASO 2: CURVAS DE DECAIMIENTO POR ZONA ────────────────────────────────")
    print(f"  {'Región':11} {'τ':3} {'mean_H':8} {'mean_MDD':8}  d_raw  dirección")
    print(f"  {'-'*55}")
    for reg, chs in REGIONS.items():
        for tau in LAGS:
            rows = df[(df['channel'].isin(chs)) & (df['tau']==tau)]
            mean_h   = rows['mean_H'].mean()
            mean_mdd = rows['mean_MDD'].mean()
            d_mean   = rows['d_raw'].mean()
            print(f"  {reg:11} {tau:3}  {mean_h:8.4f}  {mean_mdd:8.4f}  {d_mean:+.3f}")
        # decay ratio
        d1 = df[(df['channel'].isin(chs)) & (df['tau']==1)]['d_raw'].mean()
        d3 = df[(df['channel'].isin(chs)) & (df['tau']==3)]['d_raw'].mean()
        trend = "≈stab" if abs(d3-d1)<0.10 else ("↑" if d3>d1 else "↓")
        print(f"  {'':11}     Δ(τ3-τ1)={d3-d1:+.3f}  {trend}")
        print()

    # Paso 3 AR(1) reference
    print(f"\n── PASO 3: REFERENCIA AR(1) ──────────────────────────────────────────────")
    print(f"  AIS_AR1(τ) = −0.5·log2(1−â^{{2τ}}), â = autocorr lag-1 por canal/sujeto")
    print(f"  ratio_emp(τ) = AIS_emp(τ)/AIS_emp(1);  ratio_AR1(τ) = AIS_AR1(τ)/AIS_AR1(1)")
    print(f"  Si ratio_emp > ratio_AR1 → decaimiento MÁS LENTO que AR(1) (memoria larga)\n")

    # Summarize by region + group
    print(f"  {'Región':11} {'Grupo':5} {'â':6}  "
          f"{'emp_t1':7} {'ar1_t1':7}  "
          f"{'r_emp_t2':9} {'r_ar1_t2':9}  "
          f"{'r_emp_t3':9} {'r_ar1_t3':9}  excede_AR1?")
    print(f"  {'-'*95}")
    for reg, chs in REGIONS.items():
        for grp in ['H', 'MDD']:
            sub = ar1_df[(ar1_df['channel'].isin(chs)) & (ar1_df['group']==grp)]
            if sub.empty: continue
            rho   = sub['mean_rho'].mean()
            e1    = sub['ais_emp_t1'].mean()
            a1    = sub['ais_ar1_t1'].mean()
            re2   = sub['ratio_emp_t2'].mean()
            ra2   = sub['ratio_ar1_t2'].mean()
            re3   = sub['ratio_emp_t3'].mean()
            ra3   = sub['ratio_ar1_t3'].mean()
            slower = (re2 > ra2) and (re3 > ra3)
            faster = (re2 < ra2) and (re3 < ra3)
            verdict = "LENTA (no-Markov)" if slower else ("RAPIDA" if faster else "MIXTA")
            print(f"  {reg:11} {grp:5} {rho:6.3f}  "
                  f"{e1:7.4f} {a1:7.4f}  "
                  f"{re2:9.4f} {ra2:9.4f}  "
                  f"{re3:9.4f} {ra3:9.4f}  {verdict}")
        print()

    # Paso 4 permutation
    print(f"\n── PASO 4: INFLACIÓN POR SELECCIÓN (1000 perms, max|d| sobre 57) ─────────")
    ch_win, tau_win = perm['obs_max_cell']
    print(f"  Observado max |d| = {perm['obs_max_d']:.3f}  ({ch_win} τ={tau_win})")
    print(f"  Null: mean={perm['null_mean']:.3f}  p95={perm['null_p95']:.3f}  p99={perm['null_p99']:.3f}")
    print(f"  p(selección) = {perm['p_selection']:.4f}")
    if perm['p_selection'] < 0.05:
        print(f"  → Ganador supera la nube nula — pero INFLADO por selección sobre 57 celdas.")
    else:
        print(f"  → Max observado NO supera la nube nula.")
    print(f"\n  *** NOTA OBLIGATORIA ***")
    print(f"  d={perm['obs_max_d']:.3f} en celda ({ch_win}, τ={tau_win}) está inflado por")
    print(f"  haber elegido el máximo de 57 comparaciones (19 canales × 3 lags).")
    print(f"  Es una HIPÓTESIS exploratoria. Requiere pre-registro y test en base independiente.")

# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    records  = run_all()

    df, h_r, m_r, all_r, groups = compute_grid_stats(records)
    ar1_df   = compute_ar1_reference(h_r, m_r)
    perm     = permutation_max_d(records, n_perm=1000, seed=42)

    print_results(df, ar1_df, perm)

    df.to_csv(OUT_DIR / 'mumtaz_ais_lag_sensitivity.csv', index=False)
    ar1_df.to_csv(OUT_DIR / 'mumtaz_ais_ar1_reference.csv', index=False)
    print(f"\nSaved: mumtaz_ais_lag_sensitivity.csv, mumtaz_ais_ar1_reference.csv")
