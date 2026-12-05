import numpy as np
from source.evaluation.mondrian_evaluation import per_rating_coverage
from source.workflow import run_pipeline


def main(seeds=range(10), n=20000):
    seeds = list(seeds)
    runs = [run_pipeline(n=n, seed=s) for s in seeds]
    print(f"=== Overall metrics, mean +/- std over {len(seeds)} seeds (n={n}) ===")
    for k in ["test_coverage", "oos_coverage", "raw_coverage_uncalibrated",
              "test_mean_width_bps", "test_mae_bps", "baseline_mae_bps",
              "shift_coverage", "shift_recal_coverage"]:
        v = np.array([r[k] for r in runs])
        print(f"{k:<28}{v.mean():>10.4f} +/- {v.std(ddof=1):.4f}")
    print("drift detected under shift in", int(sum(r["drift_detected_shift"] for r in runs)),
          "of", len(seeds), "seeds; false alarms:",
          int(sum(r["drift_detected_in_dist"] for r in runs)))

    pr = [per_rating_coverage(n=n, seed=s) for s in seeds]
    print("\n=== Per-rating coverage (target 0.90), mean +/- std over seeds ===")
    print(f"{'rating':<8}{'global':>18}{'mondrian':>18}")
    for r in pr[0]:
        g = np.array([p[r]["global"] for p in pr])
        m = np.array([p[r]["mondrian"] for p in pr])
        print(f"{r:<8}{g.mean():>10.3f} +/- {g.std(ddof=1):.3f}{m.mean():>10.3f} +/- {m.std(ddof=1):.3f}")
    wg = np.array([min(v["global"] for v in p.values()) for p in pr])
    wm = np.array([min(v["mondrian"] for v in p.values()) for p in pr])
    print(f"\nworst-bucket coverage: global {wg.mean():.3f}, mondrian {wm.mean():.3f}")


if __name__ == "__main__":
    main()