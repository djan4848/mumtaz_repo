#!/usr/bin/env python3
"""
run_all.py — Single entry point to reproduce all reported results.

Usage:
    python run_all.py --data_dir /path/to/MUMTAZ [--out_dir outputs/]

Prerequisites:
    1. Download the raw data (see README for instructions)
    2. pip install -r requirements.txt
    3. Run this script

Runtime: ~4 hours on a 20-core machine (IAAFT step dominates).
All random seeds are fixed; results are deterministic given the same data.
"""
import argparse, sys, time
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser(description='Reproduce all Mumtaz AIS decomposition results')
    p.add_argument('--data_dir', required=True,
                   help='Directory containing MUMTAZ EDF files (H Sxx EC.edf, MDD Sxx EC.edf, ...)')
    p.add_argument('--out_dir',  default='outputs',
                   help='Output directory for CSV/JSON files (default: outputs/)')
    p.add_argument('--step', type=int, default=0,
                   help='Start from step N (0=all, 1=topo, 2=lag, 3=ctrlAB, 4=ctrlC, 5=vigilance, 6=estimator_robustness)')
    return p.parse_args()

def patch_paths(scripts_dir, data_dir, out_dir):
    """Monkey-patch the path constants in each analysis module."""
    import importlib.util, types

    patches = {
        'MUMTAZ_DIR': str(data_dir),
        'OUT_DIR':    str(out_dir),
    }
    def load_script(name):
        spec = importlib.util.spec_from_file_location(name, scripts_dir / f'{name}.py')
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    return load_script, patches

def main():
    args    = parse_args()
    data    = Path(args.data_dir).resolve()
    outdir  = Path(args.out_dir).resolve()
    scripts = Path(__file__).parent

    if not data.exists():
        print(f"ERROR: data_dir not found: {data}")
        sys.exit(1)
    outdir.mkdir(parents=True, exist_ok=True)

    # Verify ≥1 EC file present
    ec_files = list(data.glob('* EC.edf'))
    if not ec_files:
        print(f"ERROR: No '* EC.edf' files found in {data}. Check data_dir.")
        sys.exit(1)
    print(f"Found {len(ec_files)} EC files in {data}")

    sys.path.insert(0, str(scripts))

    t_total = time.time()

    # ── Step 1: Topographic map + primary result ──────────────────────────────
    if args.step in (0, 1):
        print("\n" + "="*70)
        print("STEP 1/5: Topographic AIS map (primary analysis)")
        print("  Output: mumtaz_ais_topo_results.csv, mumtaz_ais_topo_raw.json")
        print("  Runtime: ~15 min")
        print("="*70)
        t0 = time.time()
        import analysis_mumtaz_ais_topo as topo
        topo.MUMTAZ_DIR = data
        topo.OUT_DIR    = outdir
        topo.OUT_CSV    = outdir / 'mumtaz_ais_topo_results.csv'
        topo.OUT_JSON   = outdir / 'mumtaz_ais_topo_raw.json'
        records = topo.run_all()
        topo.OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        import json
        json.dump([r for r in records if 'error' not in r],
                  open(topo.OUT_JSON, 'w'), indent=2)
        topo.compute_channel_stats(records)  # also saves OUT_CSV internally
        print(f"  Step 1 complete: {(time.time()-t0)/60:.1f} min")

    # ── Step 2: Lag sensitivity ───────────────────────────────────────────────
    if args.step in (0, 2):
        print("\n" + "="*70)
        print("STEP 2/5: Lag sensitivity (19 ch × τ={1,2,3})")
        print("  Output: mumtaz_ais_lag_sensitivity.csv, mumtaz_ais_ar1_reference.csv")
        print("  Runtime: ~15 min")
        print("="*70)
        t0 = time.time()
        import analysis_mumtaz_ais_lag_sensitivity as lag
        lag.MUMTAZ_DIR = data
        lag.OUT_DIR    = outdir
        lag.TOPO_JSON  = outdir / 'mumtaz_ais_topo_raw.json'
        records2 = lag.run_all()
        df2, h_r2, m_r2, all_r2, g2 = lag.compute_grid_stats(records2)
        ar1_df2 = lag.compute_ar1_reference(h_r2, m_r2)
        perm2   = lag.permutation_max_d(records2, n_perm=1000, seed=42)
        lag.print_results(df2, ar1_df2, perm2)
        df2.to_csv(outdir / 'mumtaz_ais_lag_sensitivity.csv', index=False)
        ar1_df2.to_csv(outdir / 'mumtaz_ais_ar1_reference.csv', index=False)
        print(f"  Step 2 complete: {(time.time()-t0)/60:.1f} min")

    # ── Step 3: Control A+B ───────────────────────────────────────────────────
    if args.step in (0, 3):
        print("\n" + "="*70)
        print("STEP 3/5: Control A (â + exponent) + Control B (AR1 surrogate)")
        print("  Output: mumtaz_ais_controlA_ahat_aperiodic.csv, mumtaz_ais_controlB_surrogate.csv")
        print("  Runtime: ~15 min")
        print("="*70)
        t0 = time.time()
        import analysis_mumtaz_ais_controlAB as ab
        ab.MUMTAZ_DIR = data
        ab.OUT_DIR    = outdir
        ab.TOPO_JSON  = outdir / 'mumtaz_ais_topo_raw.json'
        ab.build_surrogate_lut(n_rho=60, n_eff=20, seed=42)
        recs3 = ab.run_subjects()
        dfA, dfB, h3, m3, g3 = ab.analyze(recs3)
        ab.print_results(dfA, dfB, h3, m3)
        dfA.to_csv(outdir / 'mumtaz_ais_controlA_ahat_aperiodic.csv', index=False)
        dfB.to_csv(outdir / 'mumtaz_ais_controlB_surrogate.csv',       index=False)
        print(f"  Step 3 complete: {(time.time()-t0)/60:.1f} min")

    # ── Step 4: Control C — IAAFT ─────────────────────────────────────────────
    if args.step in (0, 4):
        print("\n" + "="*70)
        print("STEP 4/5: Control C (IAAFT nonlinear surrogate)")
        print("  Output: mumtaz_ais_controlC_iaaft_surrogate.csv")
        print("  Runtime: ~110 min (100 surrogates × 56 subjects × 19 channels, parallelised)")
        print("="*70)
        t0 = time.time()
        import analysis_mumtaz_ais_controlC_iaaft as cc
        cc.MUMTAZ_DIR = data
        cc.OUT_DIR    = outdir
        cc.TOPO_JSON  = outdir / 'mumtaz_ais_topo_raw.json'
        cc.CTRL_B_CSV = outdir / 'mumtaz_ais_controlB_surrogate.csv'
        subjects   = cc.get_subjects()
        tau1_cache = cc.load_tau1_cache()
        ok_a = cc.unit_test_positive(tau1_cache)
        ok_b = cc.unit_test_linear()
        ok_c = cc.unit_test_nonlinear()
        if not ok_a:
            print("FAIL: positive control failed. Aborting step 4.")
        else:
            recs4 = cc.run_subjects()
            df4   = cc.analyze(recs4)
            df4.to_csv(outdir / 'mumtaz_ais_controlC_iaaft_surrogate.csv', index=False)
            cc.print_report(df4, nl_sensitive=ok_c)
        print(f"  Step 4 complete: {(time.time()-t0)/60:.1f} min")

    # ── Step 5: Control D — vigilance ─────────────────────────────────────────
    if args.step in (0, 5):
        print("\n" + "="*70)
        print("STEP 5/6: Control D (vigilance stratification)")
        print("  Output: mumtaz_vigilance_control.csv, mumtaz_vigilance_stats.csv")
        print("  Runtime: ~35 min")
        print("="*70)
        t0 = time.time()
        import analysis_mumtaz_vigilance_control as vc
        vc.MUMTAZ_DIR = data
        vc.OUT_DIR    = outdir
        vc.OUT_CSV    = outdir / 'mumtaz_vigilance_control.csv'
        vc.main()
        print(f"  Step 5 complete: {(time.time()-t0)/60:.1f} min")

    # ── Step 6: Estimator robustness (NEW — not original pipeline) ───────────────
    if args.step in (0, 6):
        print("\n" + "="*70)
        print("STEP 6/6: Estimator robustness [NEW — not original pipeline]")
        print("  Analyses: KSG vs binned r, bin sweep d, split-half reliability")
        print("  Output: mumtaz_ais_estimator_robustness.csv")
        print("  Runtime: ~40 min")
        print("="*70)
        t0 = time.time()
        import analysis_mumtaz_estimator_robustness as er
        er.MUMTAZ_DIR = data
        er.OUT_DIR    = outdir
        er.OUT_CSV    = outdir / 'mumtaz_ais_estimator_robustness.csv'
        er.main()
        print(f"  Step 6 complete: {(time.time()-t0)/60:.1f} min")

    print(f"\nAll steps complete. Total time: {(time.time()-t_total)/60:.0f} min")
    print(f"Outputs in: {outdir}")

if __name__ == '__main__':
    main()
