# signalaudit

Tests which of the 212 published stock-return signals in the Open Source Asset Pricing dataset hold up.

**Python · pandas · NumPy · statsmodels · scikit-learn**

- **120 of 212 signals survive** correction for multiple testing
- **Signal returns fall 54% after publication,** mostly within one year
- **Sharpe ratio 1.49 over 34 out-of-sample years** for a portfolio built from past data only (equal weights: 1.31), before trading costs
- **Not proof of skill:** across the 77 versions tested, the deflated Sharpe ratio is 0.15, about a 15% probability the result exceeds luck

![Return retained after publication](figures/event_time.png)

## Run it

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests     # 28 tests (2 need the downloaded data)
```

Full pipeline: `scripts/download.py`, then `scripts/run_all.py` (~10 s) and `scripts/run_learning.py`. Public data, downloaded by script, not stored in the repo.

---

## Results

All returns long-short, before trading costs. Full results: [RESULTS.md](RESULTS.md).

| Question | Answer |
|---|---|
| How many signals are significant? | t > 1.96: 180. t > 3: 109. Holm: 85. **BY (5% false discovery rate): 120** |
| Do they work after publication? | 92% of BY's 120 earn a positive return |
| How much do they decay? | **54%** (t = −6.5). McLean and Pontiff: 58% |
| How fast? | 43% of the return remains in year one, close to the long-run level |
| Does shrinkage forecast better? | Yes: 11% lower forecast error than in-sample means |
| Walk-forward portfolios, 1991–2024 (Sharpe) | Equal weight 1.31, top-10 by past Sharpe 1.71, **regularized SDF (stochastic discount factor) 1.49** |
| Is 1.49 luck? | Not ruled out: deflated Sharpe 0.15 after 77 trials |
| Do traits known at publication predict survival? | No. Journal, cost, data type and era: no difference after correction. A model on these traits lost to a baseline by 7% |

![Retention after publication by signal trait](figures/decay_by_group.png)

**Two-step decline:** returns fall 36% once data leaves the paper's sample, before anyone could trade on it (data mining). They fall further after publication (investors trade the effect away).

## Limitations

- **No trading costs.** High-turnover signals lose most, which likely inflates the top-10 portfolio.
- **Published signals only:** in-sample t-stats are biased upward; post-publication numbers are more reliable.
- **Noisy timing:** year-by-year retention has wide intervals; the data support only that most of the decline occurs in year one.
- **One trial added after seeing results** (Sharpe 2.36): reported, counted in the 77, not the headline.

## Method

<details>
<summary>Periods and the multiple-testing rule</summary>

- **Periods:** in-sample is the paper's sample. Out-of-sample runs to the end of the publication year. Post-publication is everything after.
- **Tests:** Newey-West t-stats (6 lags). Headline rule: Benjamini-Yekutieli (BY) at 5%, valid when signals are correlated (many are near-duplicates). Holm is the strict benchmark.

</details>

<details>
<summary>Walk-forward portfolios and the regularized SDF</summary>

- **Walk-forward:** each December 1990–2023, a strategy uses only past returns of signals published by then, and holds its weights for 12 months at a 10% volatility target.
- **Regularized SDF** (Kozak, Nagel and Santosh): keep the top K principal components and shrink with an L2 penalty γ; low-variance components with noisy means get little weight. K and γ are chosen by forward-only cross-validation within each training window.
- **77 trials:** 72 fixed (K, γ) settings, 2 cross-validated variants, 3 baselines.

</details>

<details>
<summary>Look-ahead controls</summary>

- The engine asserts on each fold that training data ends at the rebalance date and each signal was published by then.
- Two tests: a spy strategy records the data each fold sees; scrambling all future returns leaves the weights bit-for-bit unchanged.

</details>

<details>
<summary>Purpose of each correction</summary>

- **t > 2 is insufficient:** of 200 signals with no effect, about 10 pass by chance. Harvey, Liu and Zhu (2016) recommend t > 3.
- **Holm vs BY:** Holm bounds the probability of any false discovery, which is very strict across hundreds of tests. BY bounds the share of false discoveries at 5%. BY's 120 hold up after publication nearly as well as Holm's 85 (92% vs 94%).
- **Shrinkage:** the best-looking signals are partly luck. Empirical Bayes pulls each estimate toward the mean, more for noisier estimates.
- **Deflated Sharpe:** the best of N trials looks good by chance. It compares the result with the expected maximum of N trials instead of 0.

</details>

## Layout

```
signalaudit/   load, tests, decay, shrink, sdf, backtest, dsr, learning
scripts/       download, run_all, run_learning
tests/         pytest, including the look-ahead tests
results/       CSV and JSON outputs behind RESULTS.md
figures/       retention charts
```

<details>
<summary>References</summary>

- Chen and Zimmermann, *Open Source Cross-Sectional Asset Pricing*, Critical Finance Review (2022)
- McLean and Pontiff, *Does academic research destroy stock return predictability?*, Journal of Finance (2016)
- Harvey, Liu and Zhu, *…and the cross-section of expected returns*, Review of Financial Studies (2016)
- Kozak, Nagel and Santosh, *Shrinking the cross-section*, Journal of Financial Economics (2020)
- Bailey and López de Prado, *The deflated Sharpe ratio*, Journal of Portfolio Management (2014)
- Benjamini and Yekutieli, *The control of the false discovery rate in multiple testing under dependency*, Annals of Statistics (2001)

</details>

MIT License.
