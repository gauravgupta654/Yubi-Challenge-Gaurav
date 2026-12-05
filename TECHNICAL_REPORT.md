# Problem 2 – Illiquid Bond Pricing & Uncertainty Estimation

**Candidate Name:** Gaurav Gupta  
**Institution & Roll Identifier:** VIT Bhopal | 23BAI10357  
**GitHub Repository Link:** https://github.com/gauravgupta654/Yubi-Challenge-Gaurav  


## 1. Problem Definition

Illiquid bonds do not trade frequently, which makes their market value difficult to determine. The valuation engine estimates a fair price for each bond and produces a 90% prediction interval [L, U] designed to cover the actual value on unseen bonds. It also monitors market conditions and adapts when a significant regime change occurs.

## 2. Solution Approach

**User flow**

1. Provide bond attributes such as credit rating, maturity, coupon, sector, issue size, days since last trade, and the corresponding curve yield.
2. Obtain a predicted median price and its associated 90% uncertainty interval.
3. Incorporate new trade observations into a monitoring mechanism that evaluates coverage and triggers recalibration when required.

**Design decisions**

- *Spread modeling instead of direct price modeling:* Yield spreads provide a more meaningful target for credit-risk estimation. Since bond prices are monotonic with respect to yields, spread intervals can be translated into price intervals while preserving coverage.
- *LightGBM quantile regression:* Used to estimate conditional spread quantiles with efficient training and inference on structured tabular data.
- *Conformalized Quantile Regression (CQR):* Selected over purely Bayesian intervals to obtain finite-sample marginal coverage under exchangeability.
- *Rating-based Mondrian calibration:* Separate calibration for rating categories improves CCC coverage from 0.862 to 0.911 at the cost of approximately 3% wider intervals.

## 3. User Interface

The application provides a command-line interface rather than a graphical dashboard.

A single command executes the evaluation process and displays a consolidated metrics table containing coverage, interval width, prediction error, throughput, and drift-monitoring results.

## 4. System Architecture & Technical Approach

**Mathematical formulation.** Define the bond's yield spread as:

\[
s = y - y_{\text{curve}}(\text{tenor})
\]

The lower and upper conditional quantile models are trained at levels \(\alpha/2\) and \(1-\alpha/2\), respectively, using 60% of the dataset. A separate 20% calibration partition is used to compute conformity scores:

\[
E_i = \max(\hat q_{\text{lo}}-s_i,\ s_i-\hat q_{\text{hi}})
\]

For each rating group, the calibration correction is determined using the order statistic at rank:

\[
k = \left\lceil(1-\alpha)(n+1)\right\rceil
\]

The calibrated spread interval becomes:

\[
[\hat q_{\text{lo}}-\hat Q,\ \hat q_{\text{hi}}+\hat Q]
\]

When the required rank exceeds the number of calibration observations, the correction is set to infinity instead of producing an under-calibrated interval. Rating groups with fewer than 100 observations use the pooled correction. The final spread boundaries are converted into prices, with the higher spread corresponding to the lower price.

**Pipeline.** Seeded synthetic data generation → dataset splitting → LightGBM quantile models → Mondrian CQR calibration → bond price estimation → drift monitoring.

Dependencies are pinned in `dependencies.lock`, and the Docker environment uses `python:3.12.10-slim` for reproducible execution.

**Drift monitor.** Under stable conditions, the number of misses in a rolling window of 300 observations is expected to follow approximately a Binomial(300, 0.10) distribution. If the upper-tail probability for the observed miss count falls below \(10^{-3}\), the system flags a regime change and refits the global CQR calibration using recent trades.

## 5. Invariants, Concurrency & Edge Conditions

**Tested invariants:** Correct conformal order-statistic selection; empty calibration data raises an exception; rank greater than sample size produces an infinite correction; the 95% interval is never narrower than the 90% interval; test and out-of-sample coverage remain within ±0.03 of 0.90; spread and price interval coverage are consistent; lower price ≤ median price ≤ upper price; generated prices remain positive and finite; fixed seeds produce reproducible results; regime shifts are detected while in-distribution data does not trigger false alarms.

**Edge cases:** Zero and near-zero tenor (0 and 0.01), zero-coupon bonds, missing numerical features, duplicated bond records, extremely long tenor, excessive trading inactivity, rating groups with only three observations, and ratings not present during training.

## 6. Empirical Benchmarks

Experiments use 10 random seeds with 20,000 synthetic bonds per seed. The dataset contains 7 credit ratings, 5 sectors, tenors between 0.25 and 30 years, and Student-t distributed noise. Out-of-sample evaluation uses independently generated seeds, while regime-shift experiments increase spreads and noise by a factor of 1.5.

Environment: Intel i5-12450H (8 cores), 16 GB RAM, Windows, Docker 29.9.2, Python 3.12.10. Metrics are measured natively.

- **Coverage (target 0.90):** Test 0.9002 ± 0.0089; out-of-sample 0.8995 ± 0.0077; uncalibrated model 0.8687.
- **Average interval width:** 91.9 ± 3.0 bps; MAE 20.1 bps compared with 39.5 bps for the rating-mean baseline.
- **Regime shift:** Coverage falls to 0.077; drift is identified in 10/10 seeds with zero observed false alarms. Following recalibration, coverage reaches 0.888 ± 0.022 with approximately 5× wider intervals (seed 42).
- **Throughput:** Approximately 28.8k bonds/sec using three LightGBM models with one thread and 100,000 bonds, excluding calibration and price conversion.
- **Pipeline execution:** 1.8 seconds natively and 5.5 seconds in the container, excluding image build.

Detailed benchmark results are available in `benchmark_metrics.txt`.

## 7. Trade-Off Analysis & Scalability Limits

- Rating-wise Mondrian calibration increases interval width by approximately 3%, improving group-specific coverage while introducing higher variability in sparse categories (AAA standard deviation 0.030). The guarantee remains marginal within each rating group rather than individual-bond conditional coverage.
- Following a regime change, recalibrated intervals become approximately 5× wider. This favors coverage reliability over interval sharpness.
- Current simplifications include annual coupon payments, no day-count convention or accrued interest calculations, synthetic data only, and support for a single major regime shift rather than continuous adaptation.
- At 10× scale (not benchmarked), sparse rating groups, the 300-trade detection window, and deterministic single-threaded training are expected to become the main bottlenecks. Possible improvements include adaptive conformal updates, hierarchical pooling for small rating buckets, and parallelized training with controlled random seeds.

## 8. AI Assistance Audit Log

**Tool:** Claude (chat) for initial scaffolding, code suggestions, and test drafts. All implementation details were reviewed and executed independently.

1. *Conformal quantile calculation issue:* The initial draft limited the quantile level to 1.0, which caused small calibration samples to return the maximum available score and potentially under-cover. This was corrected by returning infinity whenever the required rank exceeds the sample count, and the behavior was verified using unit tests.
2. *Incorrect drift detection approach:* An initial AI suggestion relied on a Mahalanobis-distance-based feature-space detector. The stress test changed spreads conditional on existing features, so the detector could not identify the shift. It was replaced with a residual-based coverage monitor that detects changes in prediction performance.