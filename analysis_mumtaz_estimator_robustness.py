#!/usr/bin/env python3
"""
analysis_mumtaz_estimator_robustness.py
NEW — NOT part of original pipeline. Added 2026-06-12 for pre-submission validation.

Three estimator / reliability analyses on Mumtaz EEG data:
  (14) KSG-AIS vs binned-AIS: Pearson r across subjects at Fz
  (15) Bin sweep: Cohen's d at Fz for n_bins in {3,4,5,6,7,8}
  (16) Split-half reliability: r(odd-windows, even-windows) at Fz

Adapted from:
  12_ksg_internal_baseline.py          — KSG-CMI implementation (scipy cKDTree)
  analysis_forensic_audit_all_datasets.py — split-half window logic

All three analyses reuse the canonical Mumtaz preprocessing pipeline defined in
analysis_mumtaz_ais_topo.py (preprocess_le, identical parameters).

Output: mumtaz_ais_estimator_robustness.csv
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import butter, filtfilt, iirnotch
from scipy.stats import pearsonr, mannwhitneyu
from scipy.spatial import cKDTree
from scipy.special import digamma
import mne

import sys
# ais_estimator.py lives in the same directory as this script
sys.path.insert(0, str(Path(__file__).parent))
from ais_estimator import safe_ais

# ─── Paths (overridden by run_all.py; defaults are portable) ─────────────────
MUMTAZ_DIR = Path('data/MUMTAZ')   # pass --data_dir via run_all.py or edit here
OUT_DIR    = Path('outputs')
OUT_CSV    = OUT_DIR / 'mumtaz_ais_estimator_robustness.csv'

# ─── Channel config (identical to topo script) ────────────────────────────────
COMMON_EEG = ['EEG Fp1-LE','EEG F3-LE','EEG C3-LE','EEG P3-LE','EEG O1-LE',
               'EEG F7-LE','EEG T3-LE','EEG T5-LE','EEG Fz-LE',
               'EEG Fp2-LE','EEG F4-LE','EEG C4-LE','EEG P4-LE','EEG O2-LE',
               'EEG F8-LE','EEG T4-LE','EEG T6-LE','EEG Cz-LE','EEG Pz-LE']
CH_SHORT   = ['Fp1','F3','C3','P3','O1','F7','T3','T5','Fz',
              'Fp2','F4','C4','P4','O2','F8','T4','T6','Cz','Pz']
FZ_IDX     = CH_SHORT.index('Fz')  # 8

H_EXCL   = {'30'}
MDD_EXCL = {'34'}

SFREQ    = 256.
WIN_SEC  = 2.0
WIN_SIZE = int(SFREQ * WIN_SEC)   # 512
LAG      = 1
N_BINS   = 4
MIN_WIN  = 10
BIN_SWEEP = [3, 4, 5, 6, 7, 8]
KSG_K    = 4
KSG_MAXPTS = 5000  # per-subject subsample for KSG speed

# ─── Preprocessing (verbatim from analysis_mumtaz_ais_topo.py) ────────────────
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


# ─── KSG bivariate MI (Kraskov algorithm 1) ───────────────────────────────────
def ksg_mi(X_arr, Y_arr, k=KSG_K):
    """MI(X;Y) via Kraskov-Stögbauer-Grassberger algorithm 1.
    Returns value in bits, clipped to ≥0. Adapted from 12_ksg_internal_baseline.py.
    """
    X = np.asarray(X_arr, dtype=float).reshape(-1, 1)
    Y = np.asarray(Y_arr, dtype=float).reshape(-1, 1)
    N = len(X)
    rng = np.random.default_rng(42)
    X = X + 1e-10 * rng.standard_normal(X.shape)
    Y = Y + 1e-10 * rng.standard_normal(Y.shape)

    XY = np.hstack([X, Y])
    tree_xy = cKDTree(XY)
    dists, _ = tree_xy.query(XY, k=k + 1, p=np.inf)
    eps = dists[:, k]
    radius = eps + 1e-12

    tree_x = cKDTree(X)
    tree_y = cKDTree(Y)
    # query_ball_point includes query point, so count = n_x(i)+1 in Kraskov notation
    n_x = np.array([len(tree_x.query_ball_point(X[i], radius[i], p=np.inf))
                    for i in range(N)])
    n_y = np.array([len(tree_y.query_ball_point(Y[i], radius[i], p=np.inf))
                    for i in range(N)])

    mi = digamma(k) + digamma(N) - np.mean(digamma(n_x) + digamma(n_y))
    return max(0.0, float(mi / np.log(2)))


def ksg_ais_subject(sig, sf=SFREQ, lag=LAG, k=KSG_K, max_pts=KSG_MAXPTS, seed=42):
    """Subject-level KSG-AIS: stack all valid 2s windows, subsample, compute KSG MI."""
    win_size = int(sf * WIN_SEC)
    n_win    = len(sig) // win_size
    X_parts, Y_parts = [], []
    for i in range(n_win):
        w = sig[i * win_size:(i + 1) * win_size].astype(float)
        std = w.std()
        if std < 1e-10 or not np.isfinite(std):
            continue
        w = (w - w.mean()) / std  # within-window z-score (mirrors ksg baseline script)
        X_parts.append(w[lag:])
        Y_parts.append(w[:-lag])
    if not X_parts:
        return np.nan
    X_all = np.concatenate(X_parts)
    Y_all = np.concatenate(Y_parts)
    rng = np.random.default_rng(seed)
    if len(X_all) > max_pts:
        idx = rng.choice(len(X_all), max_pts, replace=False)
        X_all, Y_all = X_all[idx], Y_all[idx]
    return ksg_mi(X_all, Y_all, k=k)


# ─── Binned AIS per window (for sweep and split-half) ─────────────────────────
def window_ais_series(sig, sf=SFREQ, lag=LAG, n_bins=N_BINS):
    """Returns list of per-window binned AIS values (np.nan for degenerate windows)."""
    win_size = int(sf * WIN_SEC)
    n_win    = len(sig) // win_size
    vals = []
    for i in range(n_win):
        w = sig[i * win_size:(i + 1) * win_size]
        vals.append(safe_ais(w, lag=lag, n_bins=n_bins))
    return vals


# ─── Cohen's d (pooled SD, ddof=1) — consistent with all other scripts ────────
def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else np.nan


# ─── Subject discovery ────────────────────────────────────────────────────────
def get_subjects():
    out = {}
    for f in sorted(MUMTAZ_DIR.glob('* EC.edf')):
        parts = f.stem.split()
        if len(parts) < 3:
            continue
        group, sid = parts[0], parts[1][1:]
        if group == 'H'   and sid in H_EXCL:   continue
        if group == 'MDD' and sid in MDD_EXCL: continue
        out[f.stem] = {'group': group, 'sid': sid, 'fpath': f}
    return out


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    subjects = get_subjects()
    print(f"Subjects: H={sum(v['group']=='H' for v in subjects.values())}, "
          f"MDD={sum(v['group']=='MDD' for v in subjects.values())}")

    records = []
    for name, meta in sorted(subjects.items()):
        try:
            print(f"  {name}...", end=' ', flush=True)
            data, sf = preprocess_le(meta['fpath'])
            sig_fz   = data[FZ_IDX]

            # ── Binned AIS baseline (n_bins=4) ───────────────────────────────
            ais_win = window_ais_series(sig_fz, sf=sf, lag=LAG, n_bins=4)
            valid   = [v for v in ais_win if np.isfinite(v)]
            if len(valid) < MIN_WIN:
                print("skip (too few windows)")
                continue
            ais_binned = float(np.mean(valid))

            # ── KSG-AIS ──────────────────────────────────────────────────────
            ais_ksg = ksg_ais_subject(sig_fz, sf=sf)

            # ── Bin sweep ────────────────────────────────────────────────────
            sweep = {}
            for nb in BIN_SWEEP:
                wins_nb = window_ais_series(sig_fz, sf=sf, lag=LAG, n_bins=nb)
                v_nb = [v for v in wins_nb if np.isfinite(v)]
                sweep[nb] = float(np.mean(v_nb)) if len(v_nb) >= MIN_WIN else np.nan

            # ── Split-half reliability ────────────────────────────────────────
            odd_vals  = [valid[i] for i in range(0, len(valid), 2)]
            even_vals = [valid[i] for i in range(1, len(valid), 2)]
            ais_odd  = float(np.mean(odd_vals))  if odd_vals  else np.nan
            ais_even = float(np.mean(even_vals)) if even_vals else np.nan

            rec = {
                'subject': name, 'group': meta['group'],
                'n_win': len(valid),
                'ais_binned_4': ais_binned,
                'ais_ksg': ais_ksg,
                'ais_odd': ais_odd, 'ais_even': ais_even,
            }
            for nb in BIN_SWEEP:
                rec[f'ais_bins{nb}'] = sweep[nb]
            records.append(rec)
            print(f"OK  binned={ais_binned:.4f}  ksg={ais_ksg:.4f}")

        except Exception as e:
            print(f"ERROR: {e}")
            continue

    df = pd.DataFrame(records)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {len(df)} subjects → {OUT_CSV}")

    # ─── Report ───────────────────────────────────────────────────────────────
    h   = df[df.group == 'H']
    mdd = df[df.group == 'MDD']
    print(f"\n{'='*60}")
    print(f"ESTIMATOR ROBUSTNESS — NEW analyses (Mumtaz, N={len(h)}H + {len(mdd)}MDD)")
    print(f"{'='*60}")

    # Claim 14: KSG vs binned correlation
    merged = df[['ais_binned_4', 'ais_ksg']].dropna()
    if len(merged) >= 5:
        r14, p14 = pearsonr(merged.ais_binned_4, merged.ais_ksg)
        print(f"\n(14) KSG vs binned-AIS correlation (N={len(merged)} subjects, Fz):")
        print(f"     r = {r14:.3f}  (p = {p14:.4f})")
        print(f"     Reference (Cavanagh): r ≈ 0.96")
    else:
        print("\n(14) Insufficient data for KSG correlation")

    # Claim 15: Bin sweep
    print(f"\n(15) Bin sweep — Cohen's d vs n_bins (Fz, HC > MDD = positive):")
    d_sweep = {}
    for nb in BIN_SWEEP:
        col = f'ais_bins{nb}'
        h_v   = h[col].dropna().values
        mdd_v = mdd[col].dropna().values
        if len(h_v) >= 3 and len(mdd_v) >= 3:
            d_nb  = cohens_d(h_v, mdd_v)
            _, p_nb = mannwhitneyu(h_v, mdd_v, alternative='two-sided')
            d_sweep[nb] = d_nb
            print(f"     n_bins={nb}: d = {d_nb:+.3f}  p = {p_nb:.4f}")
        else:
            print(f"     n_bins={nb}: insufficient data")
    if d_sweep:
        vals = list(d_sweep.values())
        print(f"     Range d: [{min(vals):.2f}, {max(vals):.2f}]")
        print(f"     Reference (Cavanagh): d ≈ 0.79–0.87")

    # Claim 16: Split-half reliability
    sh = df[['ais_odd', 'ais_even']].dropna()
    if len(sh) >= 5:
        r16, p16 = pearsonr(sh.ais_odd, sh.ais_even)
        sb16 = 2 * r16 / (1 + r16)
        print(f"\n(16) Split-half reliability — odd/even 2s windows (Fz, N={len(sh)}):")
        print(f"     r(odd, even) = {r16:.3f}  (p = {p16:.4f})")
        print(f"     Spearman-Brown = {sb16:.3f}")
        print(f"     Reference (Cavanagh SB): ≈ 0.984")
    else:
        print("\n(16) Insufficient data for split-half")

    # Summary
    print(f"\n{'─'*60}")
    print("VERDICT:")
    if d_sweep:
        d_range = [min(d_sweep.values()), max(d_sweep.values())]
        print(f"  Bin sweep:  d range [{d_range[0]:.2f}, {d_range[1]:.2f}]  "
              f"({'stable' if d_range[1]-d_range[0] < 0.3 else 'unstable'})")
    if len(merged) >= 5:
        print(f"  KSG/binned: r = {r14:.3f}  "
              f"({'consistent' if r14 >= 0.90 else 'divergent'} with Cavanagh r=0.96)")
    if len(sh) >= 5:
        print(f"  Split-half: SB = {sb16:.3f}  "
              f"({'reliable' if sb16 >= 0.80 else 'moderate'})")
    print(f"{'─'*60}")

    return df


if __name__ == '__main__':
    main()
