#!/usr/bin/env python3
"""
analysis_mumtaz_ais_controlC_iaaft.py
Control C: IAAFT surrogate — is the super-Markovian excess non-linear or spectral?

Logic:
  exc_AR1(τ)   = AIS_emp − AIS_AR1(â)        [linear beyond lag-1] + [non-linear]
  exc_IAAFT(τ) = AIS_emp − AIS_IAAFT          [non-linear only]
  linspec      = exc_AR1 − exc_IAAFT           [linear-spectral: alpha/spectral shape]

If d_exc_IAAFT CI excludes 0 → non-linear structure differs by group.
If d_exc_IAAFT collapses CI→0 but d_exc_AR1 was significant → effect is linear-spectral.
"""
import warnings; warnings.filterwarnings('ignore')
import sys, json, time, numpy as np, pandas as pd
from pathlib import Path
from scipy.signal import butter, filtfilt, iirnotch
from scipy.stats import pearsonr, mannwhitneyu
import mne

sys.path.insert(0, str(Path(__file__).parent))

# ─── Config (overridden by run_all.py; defaults are portable) ────────────────
MUMTAZ_DIR = Path('data/MUMTAZ')
TOPO_JSON  = Path('outputs/mumtaz_ais_topo_raw.json')
CTRL_B_CSV = Path('outputs/mumtaz_ais_controlB_surrogate.csv')
OUT_DIR    = Path('outputs')
LAGS       = (1, 2, 3)
N_BINS     = 4
WIN_SEC    = 2.0
SFREQ      = 256.
N_SURR     = 100   # IAAFT surrogates per channel/subject
N_ITER     = 20    # IAAFT iterations (Schreiber-Schmitz standard)
SEED       = 42

COMMON_EEG = ['EEG Fp1-LE','EEG F3-LE','EEG C3-LE','EEG P3-LE','EEG O1-LE',
               'EEG F7-LE','EEG T3-LE','EEG T5-LE','EEG Fz-LE',
               'EEG Fp2-LE','EEG F4-LE','EEG C4-LE','EEG P4-LE','EEG O2-LE',
               'EEG F8-LE','EEG T4-LE','EEG T6-LE','EEG Cz-LE','EEG Pz-LE']
CH_SHORT   = ['Fp1','F3','C3','P3','O1','F7','T3','T5','Fz',
              'Fp2','F4','C4','P4','O2','F8','T4','T6','Cz','Pz']
N_CH = 19
ARTIFACT_FLAGS = {'Fp1':'OCULAR','Fp2':'OCULAR',
                  'T3':'MUSCULAR','T4':'MUSCULAR','T5':'MUSCULAR','T6':'MUSCULAR'}
H_EXCL, MDD_EXCL = {'30'}, {'34'}
REGIONS = {
    'Frontal':  ['Fp1','Fp2','F3','F4','F7','F8','Fz'],
    'Central':  ['C3','Cz','C4'],
    'Parietal': ['P3','Pz','P4'],
    'Temporal': ['T3','T4','T5','T6'],
    'Occipital':['O1','O2'],
}

# ─── IAAFT (Schreiber-Schmitz 1996) ──────────────────────────────────────────
def iaaft_batch(signal, n_surr=N_SURR, n_iter=N_ITER, seed=SEED):
    """
    Generate n_surr IAAFT surrogates in batch (vectorised over surrogates).
    Preserves: power spectrum (all linear autocorrelations) + amplitude distribution.
    Destroys:  phase relationships (non-linear / non-Gaussian structure).
    Returns (n_surr, len(signal)).
    """
    rng = np.random.default_rng(seed)
    n   = len(signal)
    sorted_amp  = np.sort(signal)                          # target amplitude distribution
    target_mags = np.abs(np.fft.rfft(signal))              # target power spectrum

    # Initialise with independent random permutations
    surrs = np.stack([rng.permutation(signal) for _ in range(n_surr)])  # (n_surr, n)

    for _ in range(n_iter):
        # Spectral adjustment: replace FFT magnitudes, keep new phases
        S    = np.fft.rfft(surrs, axis=1)                              # (n_surr, n//2+1)
        S_a  = target_mags[np.newaxis, :] * np.exp(1j * np.angle(S))  # (n_surr, n//2+1)
        surrs = np.fft.irfft(S_a, n=n, axis=1)                        # (n_surr, n)
        # Amplitude adjustment: rank-reorder to match original distribution
        surrs = sorted_amp[np.argsort(np.argsort(surrs, axis=1), axis=1)]
    return surrs  # (n_surr, n)

# ─── AIS on surrogate via ergodic stacking ────────────────────────────────────
def ais_surr_ergodic(surrs, lags=LAGS, n_bins=N_BINS, win_sec=WIN_SEC,
                     sfreq=SFREQ, min_win=10):
    """
    Compute mean surrogate AIS by stacking all windows from all surrogates.
    Ergodically equivalent to mean(AIS_per_surrogate) for stationary processes;
    avoids separate AIS calls per surrogate (~100× speedup).
    """
    n_surr, n_sig = surrs.shape
    win_size  = int(win_sec * sfreq)
    n_win_per = n_sig // win_size
    if n_surr * n_win_per < min_win:
        return {lag: np.nan for lag in lags}

    # Stack: (n_surr * n_win_per, win_size)
    all_wins = surrs[:, :n_win_per * win_size].reshape(n_surr * n_win_per, win_size)
    n_tot    = all_wins.shape[0]

    # Per-window equiquantile binning (4 bins → values 0,1,2,3)
    q1, q2, q3 = np.percentile(all_wins, [25, 50, 75], axis=1)  # (n_tot,) each
    bins = ((all_wins >= q1[:, None]).astype(np.int8) +
            (all_wins >= q2[:, None]).astype(np.int8) +
            (all_wins >= q3[:, None]).astype(np.int8))           # (n_tot, win_size)

    results = {}
    for lag in lags:
        xt, xl  = bins[:, lag:], bins[:, :-lag]
        n_pairs = xt.shape[1]
        row     = np.repeat(np.arange(n_tot), n_pairs)
        flat    = (xt * n_bins + xl).ravel()
        jt      = np.bincount(row * n_bins*n_bins + flat,
                               minlength=n_tot*n_bins*n_bins
                               ).reshape(n_tot, n_bins, n_bins).astype(np.float32)
        s = jt.sum(axis=(1, 2)); ok = s > 0
        if ok.sum() < min_win:
            results[lag] = np.nan; continue
        jt[ok] /= s[ok, None, None]
        pt   = jt.sum(2, keepdims=True); pl = jt.sum(1, keepdims=True)
        prod = pt * pl; lr = np.zeros_like(jt)
        m    = (jt > 0) & (prod > 0); lr[m] = np.log2(jt[m] / prod[m])
        results[lag] = float((jt * lr).sum(axis=(1, 2))[ok].mean())
    return results

# ─── Fast AIS (vectorised canonical equivalent) ───────────────────────────────
def batch_ais(signal, sfreq=SFREQ, win_sec=WIN_SEC, lags=LAGS, n_bins=N_BINS, min_win=10):
    win_size = int(win_sec * sfreq)
    n_win    = len(signal) // win_size
    if n_win < min_win:
        return {lag: np.nan for lag in lags}
    wins  = signal[:n_win*win_size].reshape(n_win, win_size)
    inner = np.percentile(wins, [25, 50, 75], axis=1).T        # (n_win, 3)
    bins  = ((wins >= inner[:, 0:1]).astype(np.int8) +
             (wins >= inner[:, 1:2]).astype(np.int8) +
             (wins >= inner[:, 2:3]).astype(np.int8))
    results = {}
    for lag in lags:
        xt, xl  = bins[:, lag:], bins[:, :-lag]
        n_pairs = xt.shape[1]
        row     = np.repeat(np.arange(n_win), n_pairs)
        flat    = (xt * n_bins + xl).ravel()
        jt      = np.bincount(row * n_bins*n_bins + flat,
                              minlength=n_win*n_bins*n_bins
                              ).reshape(n_win, n_bins, n_bins).astype(float)
        s       = jt.sum(axis=(1, 2)); ok = s > 0
        jt[ok] /= s[ok, None, None]
        pt = jt.sum(2, keepdims=True); pl = jt.sum(1, keepdims=True)
        d  = pt * pl; lr = np.zeros_like(jt)
        m  = (jt > 0) & (d > 0); lr[m] = np.log2(jt[m] / d[m])
        mis = (jt * lr).sum(axis=(1, 2))
        results[lag] = float(mis[ok].mean()) if ok.sum() >= min_win else np.nan
    return results

# ─── Unit tests ───────────────────────────────────────────────────────────────
def unit_test_positive(tau1_cache):
    """(a) Fz τ=1 must reproduce d=+1.327 ±0.10."""
    print("\n─── PASO 0a — Control positivo AIS@Fz τ=1 ────────────────────────────")
    subjects = get_subjects()
    h_v, m_v = [], []
    for name, meta in subjects.items():
        val = tau1_cache.get(name, {}).get('ais_Fz')
        if val is not None:
            (h_v if meta['group']=='H' else m_v).append(val)
    h_arr, m_arr = np.array(h_v), np.array(m_v)
    d = cohens_d(h_arr, m_arr)
    lo, hi = boot_ci(h_arr, m_arr)
    ok = 1.227 <= d <= 1.427
    print(f"  H={len(h_arr)}, MDD={len(m_arr)}")
    print(f"  d={d:+.3f}  CI=[{lo:+.3f},{hi:+.3f}]  target=+1.327±0.10")
    print(f"  → {'✓ REPRODUCE' if ok else '✗ FALLO — PARAR'}")
    return ok

def unit_test_linear():
    """
    (b) Gaussian noise + alpha peak → exc_IAAFT ≈ 0.
    IAAFT preserves spectral structure → no spurious excess from oscillations.
    Uses short signal (60s) for speed.
    """
    print("\n─── PASO 0b — Unit test LINEAL: Gaussiano + pico alfa ─────────────────")
    rng  = np.random.default_rng(42)
    n    = int(SFREQ * 60)   # 60s
    noise = rng.standard_normal(n)
    b_a, a_a = butter(4, [8/(SFREQ/2), 12/(SFREQ/2)], 'bandpass')
    signal = noise + filtfilt(b_a, a_a, noise) * 3   # broadband + amplified alpha

    t0 = time.time()
    ais_emp  = batch_ais(signal, lags=LAGS)
    surrs    = iaaft_batch(signal, n_surr=19, n_iter=N_ITER, seed=42)
    ais_surr = ais_surr_ergodic(surrs, lags=LAGS)
    dt = time.time() - t0

    print(f"  n={n} ({n/SFREQ:.0f}s) | 19 surrogates × {N_ITER} iter | {dt:.1f}s")
    all_ok = True
    for tau in LAGS:
        emp, surr = ais_emp[tau], ais_surr[tau]
        exc = emp - surr
        pct = abs(exc) / (abs(emp) + 1e-10) * 100
        ok  = pct < 5.0
        all_ok = all_ok and ok
        print(f"  τ={tau}: emp={emp:.5f}  surr={surr:.5f}  "
              f"excess={exc:+.5f} ({pct:.1f}%)  {'✓' if ok else '⚠ >5%'}")
    verdict = '✓ IAAFT no crea exceso espurio a partir de oscilaciones' if all_ok \
              else '⚠ Exceso espurio detectado — interpretar con cautela'
    print(f"  → {verdict}")
    return all_ok

def unit_test_nonlinear():
    """
    (c) Hénon map → exc_IAAFT ≠ 0.
    If flat → estimator too coarse (4-bin); declare test INCONCLUSIVE.
    """
    print("\n─── PASO 0c — Unit test NO-LINEAL: mapa de Hénon ─────────────────────")
    n     = int(SFREQ * 60)   # 60s equivalent
    a_h, b_h = 1.4, 0.3
    x = np.zeros(n + 500); y = np.zeros(n + 500)
    x[0], y[0] = 0.631, 0.189   # on-attractor starting point
    for i in range(n + 499):
        x[i+1] = 1.0 - a_h * x[i]**2 + y[i]
        y[i+1] = b_h * x[i]
    signal = x[500:]

    if not np.all(np.isfinite(signal)):
        # Fallback: logistic map r=3.9
        r_val = 3.9
        x2 = np.zeros(n + 500); x2[0] = 0.5
        for i in range(n + 499):
            x2[i+1] = r_val * x2[i] * (1 - x2[i])
        signal = x2[500:]
        print("  (fallback: mapa logístico r=3.9)")
    signal = (signal - signal.mean()) / (signal.std() + 1e-20)

    t0 = time.time()
    ais_emp  = batch_ais(signal, lags=LAGS)
    surrs    = iaaft_batch(signal, n_surr=19, n_iter=N_ITER, seed=42)
    ais_surr = ais_surr_ergodic(surrs, lags=LAGS)
    dt = time.time() - t0

    print(f"  n={n} ({n/SFREQ:.0f}s equivalent) | {dt:.1f}s")
    sensitive = False
    for tau in LAGS:
        emp, surr = ais_emp[tau], ais_surr[tau]
        exc = emp - surr
        pct = abs(exc) / (abs(emp) + 1e-10) * 100
        sig = pct > 5.0
        sensitive = sensitive or sig
        print(f"  τ={tau}: emp={emp:.5f}  surr={surr:.5f}  "
              f"excess={exc:+.5f} ({pct:.1f}%)  {'DETECTABLE' if sig else 'plano'}")
    if sensitive:
        print("  → ✓ Estimador ES sensible a no-linealidad")
        print("     Interpretar d_exc_IAAFT como reflejo genuino de estructura NL.")
    else:
        print("  → ⚠ ESTIMADOR DEMASIADO GRUESO — test INCONCLUSO")
        print("     4 bins insuficientes para detectar NL del Hénon a esta escala.")
        print("     Si d_exc_IAAFT colapsa en datos reales, no concluir 'sin NL'.")
    return sensitive

# ─── Preprocessing (canonical) ───────────────────────────────────────────────
def preprocess_le(fpath):
    raw = mne.io.read_raw_edf(str(fpath), preload=True, verbose=False)
    sf  = raw.info['sfreq']
    raw.pick_channels(COMMON_EEG, ordered=True)
    data   = raw.get_data()
    b, a_f = butter(4, [1., 40.], btype='bandpass', fs=sf)
    data   = filtfilt(b, a_f, data, axis=1)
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

# ─── Statistics ───────────────────────────────────────────────────────────────
def cohens_d(a, b):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    b = np.asarray(b, float); b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2: return np.nan
    sp = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else 0.

def boot_ci(a, b, n=1000, seed=42):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    b = np.asarray(b, float); b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2: return np.nan, np.nan
    rng = np.random.default_rng(seed)
    ds  = [cohens_d(rng.choice(a, len(a), True), rng.choice(b, len(b), True))
           for _ in range(n)]
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))

def bh_fdr(pvals):
    pvals = np.asarray(pvals, float); n = len(pvals)
    si    = np.argsort(pvals)
    adj   = np.minimum(1., pvals[si] * n / (np.arange(n) + 1.))
    for i in range(n-2, -1, -1): adj[i] = min(adj[i], adj[i+1])
    out = np.empty(n); out[si] = adj; return out

# ─── Subject management ───────────────────────────────────────────────────────
def get_subjects():
    out = {}
    for f in sorted(MUMTAZ_DIR.glob('* EC.edf')):
        parts = f.stem.split()
        if len(parts) < 3: continue
        group, sid = parts[0], parts[1][1:]
        if group == 'H'   and sid in H_EXCL:   continue
        if group == 'MDD' and sid in MDD_EXCL: continue
        out[f.stem] = {'group': group, 'fpath': f}
    return out

def load_tau1_cache():
    with open(TOPO_JSON) as f: recs = json.load(f)
    return {r['subject']: r for r in recs if 'error' not in r}

# ─── Per-subject computation ──────────────────────────────────────────────────
def process_subject(name, meta, tau1_cache, subj_idx):
    """
    For each channel:
      - AIS empirical (τ=1 from cache, τ=2,3 fresh)
      - IAAFT surrogates → surrogate AIS (ergodic)
      - exc_IAAFT = AIS_emp − AIS_IAAFT
    """
    rec = {'group': meta['group'], 'subject': name}
    try:
        data, sf = preprocess_le(meta['fpath'])
        for ch_idx, ch in enumerate(CH_SHORT):
            sig = data[ch_idx]
            # Empirical AIS
            cached_t1 = tau1_cache.get(name, {}).get(f'ais_{ch}')
            rec[f'ais_{ch}_t1'] = cached_t1
            d23 = batch_ais(sig, lags=(2, 3))
            rec[f'ais_{ch}_t2'] = d23[2]
            rec[f'ais_{ch}_t3'] = d23[3]
            # IAAFT surrogate (unique seed per subject × channel)
            s_seed = SEED + subj_idx * N_CH + ch_idx
            surrs    = iaaft_batch(sig, n_surr=N_SURR, n_iter=N_ITER, seed=s_seed)
            ais_ia   = ais_surr_ergodic(surrs, lags=LAGS)
            for tau in LAGS:
                rec[f'ais_iaaft_{ch}_t{tau}'] = ais_ia.get(tau, np.nan)
            # Excess: emp − IAAFT_surrogate
            for tau in LAGS:
                emp_v  = rec.get(f'ais_{ch}_t{tau}')
                surr_v = rec.get(f'ais_iaaft_{ch}_t{tau}')
                if emp_v is not None and surr_v is not None \
                        and np.isfinite(float(emp_v)) and np.isfinite(float(surr_v)):
                    rec[f'exc_iaaft_{ch}_t{tau}'] = float(emp_v) - float(surr_v)
                else:
                    rec[f'exc_iaaft_{ch}_t{tau}'] = np.nan
    except Exception as e:
        import traceback; traceback.print_exc()
        rec['error'] = str(e)
    return rec

def run_subjects():
    subjects   = get_subjects()
    tau1_cache = load_tau1_cache()
    h_n = sum(1 for v in subjects.values() if v['group']=='H')
    m_n = sum(1 for v in subjects.values() if v['group']=='MDD')
    print(f"\nSubjects: H={h_n}, MDD={m_n} | N_SURR={N_SURR}, N_ITER={N_ITER}")
    subject_list = sorted(subjects.items())

    try:
        from joblib import Parallel, delayed
        import multiprocessing
        n_jobs = min(multiprocessing.cpu_count(), len(subject_list))
        print(f"joblib parallelism: n_jobs={n_jobs}")
        results = Parallel(n_jobs=n_jobs, verbose=3)(
            delayed(process_subject)(name, meta, tau1_cache, k)
            for k, (name, meta) in enumerate(subject_list)
        )
        return list(results)
    except ImportError:
        print("joblib unavailable — running serially")
        records = []
        for k, (name, meta) in enumerate(subject_list):
            t0 = time.time()
            print(f"  [{k+1}/{len(subject_list)}] {name}...", end=' ', flush=True)
            rec = process_subject(name, meta, tau1_cache, k)
            dt  = time.time() - t0
            print('ERROR' if 'error' in rec else f'OK ({dt:.0f}s)')
            records.append(rec)
        return records

# ─── Analysis ─────────────────────────────────────────────────────────────────
def analyze(records):
    valid  = [r for r in records if 'error' not in r]
    h_recs = [r for r in valid if r['group']=='H']
    m_recs = [r for r in valid if r['group']=='MDD']
    print(f"\nValid: H={len(h_recs)}, MDD={len(m_recs)}")

    # Load exc_AR1 from Control B
    ctrlb = pd.read_csv(CTRL_B_CSV).set_index('channel')

    rows, pvals_t2, pvals_t3 = [], []  , []

    for ch in CH_SHORT:
        row = {'channel': ch, 'flag': ARTIFACT_FLAGS.get(ch, '')}

        # Group means and stats for IAAFT excess at all τ
        for tau in LAGS:
            h_e = np.array([r.get(f'exc_iaaft_{ch}_t{tau}', np.nan) for r in h_recs], float)
            m_e = np.array([r.get(f'exc_iaaft_{ch}_t{tau}', np.nan) for r in m_recs], float)
            row[f'mean_exc_iaaft_H_t{tau}']   = float(np.nanmean(h_e))
            row[f'mean_exc_iaaft_MDD_t{tau}'] = float(np.nanmean(m_e))

            hv = h_e[np.isfinite(h_e)]; mv = m_e[np.isfinite(m_e)]
            d  = cohens_d(hv, mv)
            lo, hi = boot_ci(hv, mv) if np.isfinite(d) else (np.nan, np.nan)
            row[f'd_exc_iaaft_t{tau}']     = round(d, 3)
            row[f'CI_lo_exc_iaaft_t{tau}'] = round(lo, 3) if np.isfinite(lo) else np.nan
            row[f'CI_hi_exc_iaaft_t{tau}'] = round(hi, 3) if np.isfinite(hi) else np.nan

            if tau in (2, 3):
                _, p = (mannwhitneyu(hv, mv, alternative='two-sided')
                        if len(hv) > 0 and len(mv) > 0 else (None, np.nan))
                (pvals_t2 if tau==2 else pvals_t3).append(float(p))

        # Copy exc_AR1 from Control B CSV for comparison/decomposition
        if ch in ctrlb.index:
            for tau in (2, 3):
                for grp in ('H', 'MDD'):
                    row[f'mean_exc_ar1_{grp}_t{tau}'] = ctrlb.loc[ch, f'mean_exc_{grp}_t{tau}']
                row[f'd_exc_ar1_t{tau}']     = ctrlb.loc[ch, f'd_exc_t{tau}']
                row[f'CI_lo_exc_ar1_t{tau}'] = ctrlb.loc[ch, f'CI_lo_exc_t{tau}']
                row[f'CI_hi_exc_ar1_t{tau}'] = ctrlb.loc[ch, f'CI_hi_exc_t{tau}']
                # Decomposition: linear-spectral component (group means)
                for grp in ('H', 'MDD'):
                    ar1_v  = row.get(f'mean_exc_ar1_{grp}_t{tau}', np.nan)
                    iaaft_v = row.get(f'mean_exc_iaaft_{grp}_t{tau}', np.nan)
                    row[f'linspec_{grp}_t{tau}'] = (
                        float(ar1_v) - float(iaaft_v)
                        if np.isfinite(ar1_v) and np.isfinite(iaaft_v) else np.nan
                    )

        rows.append(row)

    df = pd.DataFrame(rows)

    # FDR over 19 channels
    fdr_t2 = bh_fdr(pvals_t2)
    fdr_t3 = bh_fdr(pvals_t3)
    df['p_t2']         = pvals_t2
    df['p_FDR_t2']     = fdr_t2.round(4)
    df['p_t3']         = pvals_t3
    df['p_FDR_t3']     = fdr_t3.round(4)
    df['FDR_sig_t2']   = df['p_FDR_t2'].apply(lambda x: 'sig' if x < 0.05 else 'n.s.')
    df['FDR_sig_t3']   = df['p_FDR_t3'].apply(lambda x: 'sig' if x < 0.05 else 'n.s.')
    return df

# ─── Report ───────────────────────────────────────────────────────────────────
def print_report(df, nl_sensitive):
    print("\n" + "="*82)
    print("MUMTAZ — Control C: Descomposición AR1 vs IAAFT (N_surr=100, N_iter=20)")
    print("N = 27H + 29MDD | EC | primario = Fz (pre-especificado)")
    print("="*82)

    fz = df[df['channel']=='Fz'].iloc[0]

    print("\n─── Fz (primario) ──────────────────────────────────────────────────────")
    for tau in (2, 3):
        ar1_h  = fz.get(f'mean_exc_ar1_H_t{tau}', np.nan)
        ar1_m  = fz.get(f'mean_exc_ar1_MDD_t{tau}', np.nan)
        d_ar1  = fz.get(f'd_exc_ar1_t{tau}', np.nan)
        ia_h   = fz[f'mean_exc_iaaft_H_t{tau}']
        ia_m   = fz[f'mean_exc_iaaft_MDD_t{tau}']
        d_ia   = fz[f'd_exc_iaaft_t{tau}']
        lo_ia  = fz[f'CI_lo_exc_iaaft_t{tau}']
        hi_ia  = fz[f'CI_hi_exc_iaaft_t{tau}']
        ls_h   = fz.get(f'linspec_H_t{tau}', np.nan)
        ls_m   = fz.get(f'linspec_MDD_t{tau}', np.nan)
        fdr    = fz[f'FDR_sig_t{tau}']
        print(f"\n  τ={tau}:")
        print(f"    exc_AR1    H={ar1_h:+.5f}  MDD={ar1_m:+.5f}  d={d_ar1:+.3f}")
        print(f"    exc_IAAFT  H={ia_h:+.5f}  MDD={ia_m:+.5f}  d={d_ia:+.3f}  "
              f"CI=[{lo_ia:+.3f},{hi_ia:+.3f}]  {fdr}")
        print(f"    linspec    H={ls_h:+.5f}  MDD={ls_m:+.5f}  "
              f"(exc_AR1 − exc_IAAFT, grupo)")

    print("\n─── Tabla completa: 19 canales, τ=2 ───────────────────────────────────")
    hdr = (f"{'CH':<5} {'exc_AR1_H':>10} {'exc_AR1_M':>10} {'d_AR1':>7} │ "
           f"{'exc_IA_H':>9} {'exc_IA_M':>9} {'d_IAAFT':>8}  CI_IAAFT           FDR    flag")
    print(hdr)
    sig2 = sig3 = 0
    for _, row in df.iterrows():
        ch    = row['channel']
        sig2 += (row['FDR_sig_t2'] == 'sig')
        d2    = row['d_exc_iaaft_t2']
        lo2   = row['CI_lo_exc_iaaft_t2']
        hi2   = row['CI_hi_exc_iaaft_t2']
        ar1h  = row.get('mean_exc_ar1_H_t2', np.nan)
        ar1m  = row.get('mean_exc_ar1_MDD_t2', np.nan)
        dar1  = row.get('d_exc_ar1_t2', np.nan)
        iafh  = row['mean_exc_iaaft_H_t2']
        iafm  = row['mean_exc_iaaft_MDD_t2']
        fdr   = row['FDR_sig_t2']
        flag  = row['flag']
        print(f"{ch:<5} {ar1h:>10.4f} {ar1m:>10.4f} {dar1:>7.3f} │ "
              f"{iafh:>9.4f} {iafm:>9.4f} {d2:>8.3f}  [{lo2:+.3f},{hi2:+.3f}]  {fdr:<5}  {flag}")

    print("\n─── τ=3 ────────────────────────────────────────────────────────────────")
    hdr3 = (f"{'CH':<5} {'d_AR1':>8} {'d_IAAFT':>9}  CI_IAAFT           FDR    flag")
    print(hdr3)
    for _, row in df.iterrows():
        ch    = row['channel']
        sig3 += (row['FDR_sig_t3'] == 'sig')
        dar1  = row.get('d_exc_ar1_t3', np.nan)
        d3    = row['d_exc_iaaft_t3']
        lo3   = row['CI_lo_exc_iaaft_t3']
        hi3   = row['CI_hi_exc_iaaft_t3']
        fdr   = row['FDR_sig_t3']
        flag  = row['flag']
        print(f"{ch:<5} {dar1:>8.3f} {d3:>9.3f}  [{lo3:+.3f},{hi3:+.3f}]  {fdr:<5}  {flag}")

    print(f"\nFDR-19 significativo: τ=2: {sig2}/19, τ=3: {sig3}/19")

    # Scalp mean decomposition
    ar1_h2  = df['mean_exc_ar1_H_t2'].mean()
    ar1_m2  = df['mean_exc_ar1_MDD_t2'].mean()
    ia_h2   = df['mean_exc_iaaft_H_t2'].mean()
    ia_m2   = df['mean_exc_iaaft_MDD_t2'].mean()
    ls_h2   = df['linspec_H_t2'].mean()
    ls_m2   = df['linspec_MDD_t2'].mean()

    print("\n─── Descomposición scalp media (τ=2) ──────────────────────────────────")
    print(f"  exc_AR1   H={ar1_h2:+.4f}  MDD={ar1_m2:+.4f}")
    print(f"  exc_IAAFT H={ia_h2:+.4f}  MDD={ia_m2:+.4f}  ← NO-LINEAL puro")
    print(f"  linspec   H={ls_h2:+.4f}  MDD={ls_m2:+.4f}  ← LINEAL-espectral (alfa etc.)")

    # Verdict
    fz_lo2 = fz['CI_lo_exc_iaaft_t2']
    fz_hi2 = fz['CI_hi_exc_iaaft_t2']
    fz_d2  = fz['d_exc_iaaft_t2']
    fz_lo3 = fz['CI_lo_exc_iaaft_t3']
    fz_d3  = fz['d_exc_iaaft_t3']

    print("\n─── VEREDICTO (pre-fijado) ─────────────────────────────────────────────")
    if not nl_sensitive:
        print("  ⚠ Unit test (c) plano: estimador 4-bin no detectó NL en Hénon.")
        print("  Resultado INCONCLUSO — no concluir 'sin estructura NL' si IAAFT colapsa.")
    elif fz_lo2 > 0:
        print(f"  Fz d_exc_IAAFT(τ=2)={fz_d2:+.3f}  CI=[{fz_lo2:+.3f},{fz_hi2:+.3f}]")
        print(f"  CI EXCLUYE 0 en dirección H>MDD (MDD pierde memoria NL más rápido).")
        print(f"  ✓ Hay estructura NO-LINEAL genuina que difiere por grupo.")
        print(f"  AIS captura algo que el espectro de potencia (Fourier) no describe.")
        print(f"  JUSTIFICADA la perspectiva informacional como añadir sobre análisis espectral.")
    else:
        print(f"  Fz d_exc_IAAFT(τ=2)={fz_d2:+.3f}  CI=[{fz_lo2:+.3f},{fz_hi2:+.3f}]")
        print(f"  CI CRUZA 0 — exceso super-markoviano es LINEAL-ESPECTRAL.")
        print(f"  El efecto se describe por espectro de potencia (alfa/forma); sin excedente NL.")
        print(f"  Discriminador honesto: 'â + contenido espectral', no AIS no-lineal.")

    print("\n" + "="*82)


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    t_start = time.time()

    subjects   = get_subjects()
    tau1_cache = load_tau1_cache()

    # ── PASO 0: tres controles ─────────────────────────────────────────────
    ok_a = unit_test_positive(tau1_cache)
    if not ok_a:
        print("FALLO en control positivo — abortando.")
        sys.exit(1)

    ok_b = unit_test_linear()
    ok_c = unit_test_nonlinear()

    print(f"\nResumen controles: (a)={'✓' if ok_a else '✗'}  "
          f"(b)={'✓' if ok_b else '⚠'}  "
          f"(c)={'✓ sensible NL' if ok_c else '⚠ INCONCLUSO (estimador grueso)'}")

    # ── PASO 1: bucle sujetos ──────────────────────────────────────────────
    print("\nIniciando IAAFT por sujeto/canal...")
    t1 = time.time()
    records = run_subjects()
    print(f"Tiempo sujetos: {(time.time()-t1)/60:.1f} min")

    # ── PASOS 2-3: estadísticos + descomposición ───────────────────────────
    df = analyze(records)

    # Save
    out_csv = OUT_DIR / 'mumtaz_ais_controlC_iaaft_surrogate.csv'
    df.to_csv(out_csv, index=False)
    print(f"Guardado: {out_csv}")

    print_report(df, nl_sensitive=ok_c)

    dt = time.time() - t_start
    print(f"Tiempo total: {dt/60:.1f} min")
