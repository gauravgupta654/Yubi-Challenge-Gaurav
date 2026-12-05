# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Hitesh Kumar
**Institution & Roll Identifier:** VIT Bhopal | 23BCE10038
**GitHub Repository Link:** https://github.com/HiteshKumar360/yubi-challenge-hitesh
**Target Commit Hash:** 81dc00f1b43863e523940ac6c551393082351f9c (code frozen at this commit; the commit in my submission email differs only by this line)

## 1. Problem Definition
Illiquid bonds rarely trade, so no market price exists. For each bond the engine returns a price estimate with an interval [L, U] that covers the true value 90% of the time on unseen bonds, and it detects and recovers when the market regime shifts.

## 2. Solution Approach
**User flow**
1. Supply bond features (rating, tenor, coupon, sector, size, days since last trade) and the curve yield.
2. Receive a median price and a 90% price interval.
3. As trades are observed, a drift monitor checks coverage and recalibrates on drift.

**Decisions**
- *Spread, not price:* spreads are better behaved; price is monotone in spread, so coverage carries over exactly.
- *LightGBM quantile regression:* accurate, fast and deterministic on small tabular data.
- *Conformal (CQR) over Bayesian intervals:* finite-sample, distribution-free guarantee; cost: marginal, not per-bond.
- *Per-rating (Mondrian) calibration:* CCC coverage 0.862 → 0.911 for ~3% wider intervals.

## 3. User Interface
CLI only: one command prints the metrics table.

## 4. System Architecture & Technical Approach
**Formulation.** Let s = y − y_curve(tenor). Quantile models (levels α/2, 1−α/2) train on 60% of the data. A disjoint 20% calibration set gives scores E = max(q̂_lo − s, s − q̂_hi). Per rating, Q̂ is the ⌈(1−α)(n+1)⌉-th smallest score, and the interval is [q̂_lo − Q̂, q̂_hi + Q̂]. If that rank exceeds n, Q̂ = ∞ instead of silently under-covering; groups under 100 points use the pooled Q̂. The upper spread bound maps to the lower price.

**Pipeline.** Seeded generator → split → LightGBM → Mondrian CQR → price conversion → drift monitor. Dependencies pinned in dependencies.lock; Docker base python:3.12.10-slim.

**Drift monitor.** Without drift, misses among the last 300 observed trades are about Binomial(300, 0.10). If P(X ≥ misses) < 10⁻³, drift is flagged and a global CQR is refit on those trades.

## 5. Invariants, Concurrency & Edge Conditions
**Tested invariants:** exact conformal rank; empty calibration set raises; rank > n gives ∞; 95% quantile ≥ 90% quantile; coverage within ±0.03 of 0.90 on test and out-of-sample data; price coverage equals spread coverage; lower ≤ median ≤ upper; positive finite prices; identical output for identical seeds; drift flagged under regime shift, no false alarm in-distribution.

**Edge cases:** tenor 0 and 0.01, zero-coupon bonds, NaN features, duplicate bonds, extreme tenor/staleness, a 3-point Mondrian group, unseen rating.

## 6. Empirical Benchmarks
10 seeds × 20,000 synthetic bonds (7 ratings, 5 sectors, tenor 0.25–30y, Student-t noise); mean ± std. Out-of-sample data uses fresh seeds; the regime shift scales spreads and noise by 1.5. Environment: Intel i5-12450H (8 cores), 16 GB RAM, Windows, Docker 29.9.2, Python 3.12.10; metrics measured natively.
- Coverage (target 0.90): test 0.9002 ± 0.0089; out-of-sample 0.8995 ± 0.0077; uncalibrated model 0.8687.
- Mean width 91.9 ± 3.0 bps; MAE 20.1 vs 39.5 bps for a rating-mean baseline.
- Regime shift: coverage 0.077; drift detected in 10/10 seeds, 0 false alarms; after recalibration 0.888 ± 0.022 at about 5× the width (seed 42).
- Throughput: ~28.8k bonds/s (3 LightGBM models, one thread, 100,000 bonds, excluding calibration and pricing). Pipeline: 1.8 s (5.5 s wall-clock in container, excluding image build).
Raw output: benchmark_metrics.txt.

## 7. Trade-Off Analysis & Scalability Limits
- Mondrian adds ~3% width and noisier sparse buckets (AAA std 0.030) for per-rating validity; guarantees stay marginal per rating, not per bond.
- After a regime shift, recalibrated intervals are about 5× wider: honest but loose.
- Simplifications: annual coupons, no day-count or accrued interest; synthetic data only; one-time shift handled, not continuous drift.
- At 10× scale (not measured), I expect sparse rating buckets, the 300-trade detection delay and single-threaded training (kept for determinism) to bind first. Remedies: adaptive conformal updates, hierarchical pooling of sparse buckets, sharded parallel training with fixed seeds.

## 8. AI Assistance Audit Log
**Tool:** Claude (chat) for scaffolding, code and test drafts; I ran and reviewed everything.
1. *Conformal level bug:* the draft capped the quantile level at 1.0, so small calibration sets silently returned the maximum score and under-covered. Fixed: return ∞ when rank > n; unit-tested.
2. *Wrong shift detector:* the AI proposed a feature-space (Mahalanobis) OOD detector. My stress test shifts spread given features, not the features, so it would see nothing; replaced with the residual-based drift monitor.