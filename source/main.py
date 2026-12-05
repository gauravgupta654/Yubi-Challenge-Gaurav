import time
from source.workflow import run_pipeline


def main(n=20000, seed=42):
    t0 = time.perf_counter()
    res = run_pipeline(n=n, seed=seed)
    print("=== Yubi Problem 2: Illiquid Asset Valuation (CQR) ===")
    for k, v in res.items():
        print(f"{k:<30}{v:>12.4f}")
    print(f"{'runtime_s':<30}{time.perf_counter() - t0:>12.2f}")


if __name__ == "__main__":
    main()