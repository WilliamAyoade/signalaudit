# signalaudit

Which published stock-return signals actually hold up? An audit of all 212 in the Open Source Asset Pricing dataset.

**Python · pandas · NumPy · statsmodels · scikit-learn**

- **120 of 212 signals survive** a multiple-testing correction
- **About half of a signal's return disappears** after its paper is published, mostly within a year
- **1.49 Sharpe over 34 unseen years** for a portfolio weighted on past data only (1.31 equal-weight), before trading costs
- **But not proof of skill:** after counting all 77 configurations tried, the deflated Sharpe ratio is 0.15

![Return retained after publication](figures/event_time.png)

## Run it

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests     # 28 tests (2 need the downloaded data)
```

Full pipeline: `scripts/download.py`, then `scripts/run_all.py` (about 10 s) and `scripts/run_learning.py`. Data is public, downloaded by script, and not stored here.

---

## Results

All returns are long-short and **before trading costs**. Everything else: [RESULTS.md](RESULTS.md).

| Question | Answer |
|---|---|
| How many signals are real? | t > 1.96: 180. t > 3: 109. Holm: 85. **BY (5% false discovery rate): 120** |
| Do they keep working after publication? | 92% of BY's 120 still earn a positive return |
| How much do they decay? | **54% lower** after publication (t = −6.5). McLean and Pontiff found 58% |
| How fast? | 43% of the return is left in year one, about the long-run level |
| Does shrinkage forecast better? | Yes: 11% lower forecast error than raw in-sample means |
| Best walk-forward portfolio, 1991–2024 | Equal weight 1.31, top-10 by past Sharpe 1.71, **regularized SDF 1.49** |
| Is 1.49 luck? | Can't rule it out: deflated Sharpe 0.15 after 77 trials |
| Can traits known at publication predict survival? | No. Journal, cost, data type and era: no difference after correction. A model on them lost to a simple baseline by 7% |

![Retention after publication by signal trait](figures/decay_by_group.png)

**Why the drop comes in two steps:** returns fall 36% as soon as data leaves the paper's sample, before anyone could trade on it (data mining). They fall further after publication (investors trading the idea away).

## Limitations

- **No trading costs.** High-turnover signals would lose the most, which probably flatters the top-10 portfolio.
- **Published signals only,** so in-sample t-stats are biased upward. Trust the post-publication numbers.
- **Noisy timing:** year-by-year retention has wide intervals, so the safe reading is only "most of the drop comes in year one".
- **One extra trial added after seeing results** (Sharpe 2.36). It is reported, counted in the 77, and not the headline.

## Method

<details>
<summary>Periods and the multiple-testing rule</summary>

- **Periods:** in-sample is the paper's own sample. Out-of-sample runs to the end of the publication year. Post-publication is everything after.
- **Tests:** Newey-West t-stats (6 lags). The headline rule is Benjamini-Yekutieli at 5%, which stays valid when signals are correlated (many are near-duplicates). Holm is the strict benchmark.

</details>

<details>
<summary>Walk-forward portfolios and the regularized SDF</summary>

- **Walk-forward:** each December from 1990 to 2023, a strategy sees only past returns for signals published by then, then holds its weights for 12 months at a 10% volatility target.
- **Regularized SDF** (Kozak, Nagel and Santosh): keep the top K principal components and shrink with an L2 penalty γ, so low-variance components with noisy means get little weight. K and γ are chosen by forward-only cross-validation inside each training window.
- **77 trials:** 72 fixed (K, γ) settings, 2 cross-validated variants, 3 baselines.

</details>

<details>
<summary>Guarding against look-ahead</summary>

- The engine asserts on every fold that training data ends at the rebalance date and every signal was published by then.
- Tests check it two ways: a spy strategy records what each fold sees, and scrambling every future return leaves the weights bit-for-bit unchanged.

</details>

<details>
<summary>Why each correction matters</summary>

- **t > 2 is not enough:** test 200 useless signals and about 10 pass by chance. Harvey, Liu and Zhu (2016) argue for t > 3.
- **Holm vs BY:** Holm limits the chance of even one false discovery, which is very strict with hundreds of tests. BY limits the share of false discoveries to 5%. BY's 120 hold up after publication nearly as well as Holm's 85 (92% vs 94%).
- **Shrinkage:** the best-looking signals are partly lucky. Empirical Bayes pulls each estimate toward the average, harder for noisier ones.
- **Deflated Sharpe:** the best of N tries looks good by luck alone. It measures the result against that expected maximum instead of against 0.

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
