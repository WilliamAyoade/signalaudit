# signalaudit results
Python 3.11.15 ; OSAP release 202510 ; machine Apple M3 Pro, 18 GB RAM (Darwin 25.5.0, arm64) ; date 2026-10-25
## M1 Data
signals 212 of 212 ; months 1188 (1926-01 to 2024-12) ; signals with >=5 post-pub years 208
## M2 Multiple testing (in-sample discoveries ; share positive post-publication)
t>1.96 180 ; 89%   |  t>3.0 109 ; 93%   |  Holm 5% 85 ; 94%   |  BY 5% 120 ; 92%
## M3 Decay (pooled, month-clustered SEs)
in-sample mean 0.687 %/mo ; beta_OOS -0.247 (t -3.85) ; beta_Post -0.369 (t -6.49) ; decay 54%
## M4 Shrinkage (cross-section: post-pub mean on in-sample mean)
raw slope 0.576 R2 0.273 ; shrunk slope 0.678 R2 0.164
## M5 Walk-forward portfolios, 1991-2024, 10% vol
Sharpe: EW all 1.31 ; EW t>3 1.39 ; top-10 in-sample 1.71 ; KNS SDF 1.49 ; KNS max DD -33.9% ; KNS alpha t 8.62
## M6 Deflated Sharpe
trials 77 ; DSR 0.154 ; PSR 1.000
## M7
pytest 18 passing

## M8 Speed (event-time retention; half-life)
retention by years since pub: 0-1 0.43 [0.17, 0.69] ; 1-2 0.78 [0.41, 1.16] ; 2-3 0.07 [-0.29, 0.42] ; 3-5 0.56 [0.33, 0.80] ; 5-10 0.48 [0.28, 0.68] ; 10+ 0.44 [0.20, 0.68]
half-life 0.10 yrs [0.10, 1.70] ; long-run retention r_inf 0.47 [0.31, 0.63]
by era: pre-2000 h 17.83 r_inf 0.00 ; 2000-09 h 0.10 r_inf 0.43 ; 2010+ h 0.10 r_inf 0.36
era speed (retention, first 5 yrs after pub / later; month-block bootstrap 95% CI, 1000 draws): pre-2000 (n 48) early 0.89 [0.38, 1.43] late 0.48 [0.27, 0.78] ; 2000+ (n 164) early 0.37 [0.15, 0.63] late 0.45 [0.23, 0.75] ; early difference -0.53 [-1.08, 0.04] (p 0.080) ; late difference -0.03 [-0.33, 0.25] (p 0.834)
## M9 What makes an idea spread (retention after publication; interaction t ; Holm p)
journal: finance 0.47 vs accounting 0.42 (t 0.57 ; Holm 1) ; joint model t -0.56 (Holm 1)
cost: high 0.42 vs low 0.48 (t -1.51 ; Holm 1) ; data: accounting 0.48 price 0.41 analyst 0.36 trading 0.46 other 0.63
form: continuous 0.47 discrete 0.42 ; attention (descriptive): finance low-cite 0.43 high-cite 0.51 ; accounting low-cite 0.53 high-cite 0.36 ; other low-cite 0.45 high-cite 0.35
scaled-return version (in-sample t>1.96, n=180): journal t -1.12 ; cost t 0.20
## M10 Predicting survival at publication (n 208)
10x20 CV R^2: baseline -0.225 ; strength-only line 0.213 ; ridge 0.181 ; trees 0.141 | MSE ratio vs baseline: ridge 0.669 ; trees 0.701
time split (fit <=2004, test 2005+, n_test 125): R^2 baseline -0.197 ; strength-only line 0.250 ; ridge 0.196 ; trees 0.110 ; Spearman best 0.506
vs strength-only line (MSE reduction): CV ridge -4.1% trees -9.2% ; time split ridge -7.2% trees -18.7% ; winner None
top features: is_mean, is_t, data_price, no_filter, monthly
## M11
pytest 28 passing ; runtime 122 s

### Learning notes
- Journal mapping (code, name, n). Finance: JF (Journal of Finance, 67); JFE (Journal of Financial Economics, 53); RFS (Review of Financial Studies, 14); JFQA (Journal of Financial and Quantitative Analysis, 5); MS (Management Science, 4); FAJ (Financial Analysts Journal, 2); JFM (Journal of Financial Markets, 2); ROF (Review of Finance, 2); JEmpFin (Journal of Empirical Finance, 1); JFR (Journal of Financial Research, 1); JOIM (Journal of Investment Management, 1). Accounting: AR (The Accounting Review, 17); JAE (Journal of Accounting and Economics, 17); RAS (Review of Accounting Studies, 6); JAR (Journal of Accounting Research, 5); BAR (British Accounting Review, 1); CAR (Contemporary Accounting Research, 1); JBFA (Journal of Business Finance & Accounting, 1); RFQA (Review of Quantitative Finance and Accounting, 1). Other: JPE (Journal of Political Economy, 3); Book (Book, 2); Other (Other, 2); WP (Working paper, 2); QJE (Quarterly Journal of Economics, 1); RED (Review of Economic Dynamics, 1).
- M8: retention is 1 + bucket coefficient / average in-sample mean (0.687%/mo). Intervals on the buckets are delta-method 95% CIs. The half-life interval is a percentile CI from 1000 of 1000 block bootstraps (12-month blocks). The 10+ midpoint is the mean years since publication of the signal-months in that bucket (18.4 years). The fitted half-life is on the lower bound of 0.1 years: the precisely estimated buckets are already near the long-run retention, so the path is not a slow exponential.
- M8 sanity: retention in the first post-publication year is 0.43; M3 out-of-sample retention is 0.64 and post-publication retention is 0.46. First-year retention does not lie between them.
- M9: finance is the journal reference, low cost is the cost reference, accounting data is the data reference, continuous is the form reference, and pre-2000 is the era reference. Holm adjusts every single-trait interaction together, and separately every joint-model interaction. The joint journal coefficient is the one to quote: it holds cost, data type, and era in the same regression. Joint retention at the sample mix of those controls: finance 0.49, accounting 0.32. Scaled regressions divide each signal by its own in-sample mean and keep signals with in-sample t > 1.96, so a near-zero in-sample mean cannot blow the ratio up. Citations are measured in 2025 and are descriptive only. The t-stat is the difference in post-publication returns; retention then divides by that group's own in-sample mean, so the two can rank groups differently. No interaction, single-trait or joint, has a Holm p-value below 5%. Era half-lives are not used as a comparison when a fit sits on the 0.1-year or zero long-run bound.
- M10: baseline is the normal-normal shrinkage forecast, with the prior re-estimated on the training papers of each split. Full-sample shrinkage MSE is 3.260815e-05 (M4 shrunk MSE 3.260815e-05). The shrinkage forecast has no post-publication haircut, so it overpredicts every signal (negative R^2). The strength-only line (OLS of post-publication mean on in-sample mean and t, fit on each split's training papers) learns that haircut and is the fair comparison. A model is counted as a winner only when its MSE is lower than BOTH baselines on the repeated cross-validation and on the post-2004 papers; the quoted improvement is against the strength-only line. Winner: None. Top features are the five largest full-sample standardized ridge coefficients. No citation feature is used.

---
### Notes and supporting numbers (all from results/metrics.json)
- Runtime 9.0s; pandas 2.2.3, numpy 2.4.6.
- M1: periods per signal from SignalDoc: in-sample = Jan(SampleStartYear)..Dec(SampleEndYear); out-of-sample = after that through Dec(publication year); post-publication = after Dec(publication year). 0 signals dropped for missing dates.
- M2: t-stats are Newey-West (6 lags) on in-sample monthly long-short returns; p-values two-sided normal; a discovery also needs t > 0 (OSAP signs every signal so long-short is expected positive). Shares are over discoveries with >= 60 post-publication months (t>1.96: 179, t>3: 109, Holm: 85, BY: 120). Headline rule: BY 5% (FDR control valid under dependence). Signals BY does not discover: 92, of which 74% have positive post-pub mean. FF5+momentum alpha t > 3 in-sample: 96 signals; > 1.96: 143.
- M2 average monthly returns (%): BY discoveries in-sample 0.857 vs post-pub 0.406.
- M3: 136,338 signal-months, 212 signals, 1188 month clusters (pre-sample months excluded). In-sample mean is the average of per-signal in-sample means. Out-of-sample decay 36%. Restricted to the 120 BY discoveries: in-sample mean 0.857%/mo, beta_Post -0.449 (t -6.09), decay 52%.
- M4: prior mean 0.631%/mo, prior sd 0.352%/mo (ML), average weight on own estimate 0.75; n = 208 signals with >= 60 post-pub months. Forecast MSE of post-pub mean: raw 0.366, shrunk 0.326 (x1e-4); reduction 11%.
- M5: 34 annual rebalances (Dec 1990..), out-of-sample 1991-01 to 2024-12; training window starts 1963-07; a signal is eligible at year-end Y if published in year <= Y and has >= 60 months of history (14 signals in the first fold, 212 in the last). KNS CV picked median K = 5, median gamma = 10. Robustness variant choosing (K, gamma) by fold Sharpe instead of KNS R^2: Sharpe 2.36, max DD -19.2%, alpha t 10.55, median K = 30 (added after seeing the headline result; counted as a trial in M6, not used as the headline). Best fixed grid point in hindsight: kns_K30_g0.0316 (Sharpe 2.44; picking it would be look-ahead, shown only as context for the DSR).
- M5 table (annualized; 10% vol target):

| strategy | Sharpe | mean | vol | max DD | FF5+Mom alpha | alpha t |
|---|---|---|---|---|---|---|
| (a) EW all | 1.31 | 16.9% | 12.9% | -29.2% | 15.2% | 8.20 |
| (b) EW t>3 | 1.39 | 20.2% | 14.5% | -35.7% | 17.2% | 8.65 |
| (c) top-10 Sharpe | 1.71 | 22.5% | 13.2% | -19.9% | 22.2% | 10.41 |
| (d) KNS SDF | 1.49 | 20.6% | 13.8% | -33.9% | 19.4% | 8.62 |

- M6: trials = 72 fixed KNS (K, gamma) grid points + 2 CV-selected KNS variants + 3 baselines + 0 development variants. Each trial is a full walk-forward series. KNS monthly SR 0.431 (annual 1.49), T = 408, skew -0.03, kurtosis 8.15; variance of trial SRs (monthly) 0.04041; expected max SR under the null 0.490 monthly (1.70 annual).
