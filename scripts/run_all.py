"""Reproduce every number in RESULTS.md (M1-M7) from the raw files in data/.

    python scripts/download.py   # once
    python scripts/run_all.py
"""
from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from signalaudit import backtest, decay, dsr, load, sdf, shrink  # noqa: E402
from signalaudit import tests as st  # noqa: E402

RES = ROOT / "results"
FIRST_REBALANCE_YEAR = 1990
MIN_POST_MONTHS = 60

# Strategy variants looked at during development that are not in the final walk-forward
# (each is one more trial for the deflated Sharpe ratio). Keep this honest.
DEV_VARIANTS: list[str] = []


def _sysctl(key: str) -> str:
    try:
        return subprocess.run(
            ["/usr/sbin/sysctl", "-n", key], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        return ""


def machine() -> str:
    chip = _sysctl("machdep.cpu.brand_string") or platform.processor()
    mem = _sysctl("hw.memsize")
    mem = f", {int(mem) / 2**30:.0f} GB RAM" if mem.isdigit() else ""
    return f"{chip}{mem} ({platform.system()} {platform.release()}, {platform.machine()})"


def run_pytest() -> int:
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")],
        capture_output=True, text=True, cwd=ROOT,
    )
    (RES / "pytest.txt").write_text(out.stdout + out.stderr)
    m = re.search(r"(\d+) passed", out.stdout)
    failed = re.search(r"(\d+) failed", out.stdout)
    if failed:
        print(out.stdout)
        raise SystemExit("pytest failures")
    return int(m.group(1)) if m else 0


def main() -> None:
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    M: dict = {}

    # M1 data -------------------------------------------------------------------------------
    panel, doc, info = load.load_osap()
    factors = load.load_factors()
    labels = load.period_labels(panel, doc)
    long = load.to_long(panel, doc)
    M["M1"] = info
    doc.to_csv(RES / "signal_doc_kept.csv")
    print("M1", info)

    # single-signal tests + M2 multiple testing -------------------------------------------------
    stats_df = st.signal_stats(panel, labels, factors)
    disc = st.discoveries(stats_df["is_t"])
    stats_df.join(disc).join(doc[["sample_start", "sample_end", "pub_year", "category"]]).to_csv(
        RES / "signal_stats.csv"
    )
    mt = st.multiple_testing_summary(stats_df, MIN_POST_MONTHS)
    mt.to_csv(RES / "multiple_testing.csv")
    M["M2"] = mt.reset_index().to_dict(orient="records")
    M["M2_extra"] = {
        "alpha_t_gt_3": int((stats_df["is_alpha_t"] > 3).sum()),
        "alpha_t_gt_1.96": int((stats_df["is_alpha_t"] > 1.96).sum()),
        "median_is_t": float(stats_df["is_t"].median()),
        "min_post_months_for_share": MIN_POST_MONTHS,
    }
    print(mt)

    # M3 decay ------------------------------------------------------------------------------
    dec = decay.decay_regression(long)
    pd.Series(dec).to_csv(RES / "decay.csv", header=["value"])
    # same regression restricted to BY discoveries (closer to McLean-Pontiff's sample of
    # signals that were significant in the original papers)
    by_sigs = disc.index[disc["by_5pct"]]
    dec_by = decay.decay_regression(long[long["signal"].isin(by_sigs)])
    pd.Series(dec_by).to_csv(RES / "decay_by_discoveries.csv", header=["value"])
    M["M3"] = dec
    M["M3_by_discoveries"] = dec_by
    print("M3", dec)

    # M4 shrinkage --------------------------------------------------------------------------
    shrunk, m0, tau2 = shrink.eb_shrink(stats_df["is_mean"], stats_df["is_se"])
    has_post = stats_df["post_months"] >= MIN_POST_MONTHS
    post = stats_df.loc[has_post, "post_mean"]
    raw_eval = shrink.forecast_eval(stats_df.loc[has_post, "is_mean"], post)
    shr_eval = shrink.forecast_eval(shrunk[has_post], post)
    pd.DataFrame(
        {"is_mean": stats_df["is_mean"], "is_se": stats_df["is_se"], "shrunk": shrunk,
         "post_mean": stats_df["post_mean"], "post_months": stats_df["post_months"]}
    ).to_csv(RES / "shrinkage.csv")
    M["M4"] = {
        "prior_mean": m0, "prior_sd": float(np.sqrt(tau2)),
        "avg_shrink_factor": float(np.mean(tau2 / (tau2 + stats_df["is_se"] ** 2))),
        "raw": raw_eval, "shrunk": shr_eval,
        "mse_reduction_pct": (raw_eval["mse"] - shr_eval["mse"]) / raw_eval["mse"] * 100,
    }
    pd.DataFrame({"raw": raw_eval, "shrunk": shr_eval}).to_csv(RES / "shrinkage_eval.csv")
    print("M4", M["M4"])

    # M5 walk-forward portfolios -------------------------------------------------------------
    kns_log: list = []
    strategies = {
        "ew_all": backtest.equal_weight,
        "ew_t3": backtest.equal_weight_t3,
        "top10_sharpe": backtest.top_sharpe,
        "kns": lambda tr: sdf.kns_family(tr, kns_log),
    }
    rets, folds = backtest.walk_forward(panel, doc, strategies, first_year=FIRST_REBALANCE_YEAR)
    rets.to_csv(RES / "walkforward_returns.csv")
    pd.DataFrame(kns_log).to_csv(RES / "kns_cv_choices.csv", index=False)
    pd.DataFrame(
        [{"year": f.year, "train_first": str(f.train_first), "train_last": str(f.train_last),
          "test_first": str(f.test_first), "test_last": str(f.test_last),
          "n_signals": f.n_signals, "max_pub_year": f.max_pub_year,
          "n_ew_t3": int((f.weights["ew_t3"] != 0).sum()),
          "kns_gross_leverage": float(f.weights["kns_cv"].abs().sum())}
         for f in folds]
    ).to_csv(RES / "walkforward_folds.csv", index=False)
    perf = backtest.evaluate(rets, factors)
    perf.to_csv(RES / "portfolio_metrics.csv")
    headline = perf.loc[["ew_all", "ew_t3", "top10_sharpe", "kns_cv"]]
    M["M5"] = {
        "period": f"{rets.index.min()} to {rets.index.max()}",
        "n_rebalances": len(folds),
        "signals_first_fold": folds[0].n_signals,
        "signals_last_fold": folds[-1].n_signals,
        "kns_median_K": float(pd.DataFrame(kns_log)["K"].median()),
        "kns_median_gamma": float(pd.DataFrame(kns_log)["gamma"].median()),
        "strategies": headline.to_dict(orient="index"),
        "kns_cv_sharpe": perf.loc["kns_cv_sharpe"].to_dict(),
        "kns_sharpe_crit_median_K": float(pd.DataFrame(kns_log)["K_sharpe_crit"].median()),
        "best_fixed_grid": perf.drop(headline.index)["sharpe_ann"].idxmax(),
        "best_fixed_grid_sharpe": float(perf.drop(headline.index)["sharpe_ann"].max()),
    }
    print(headline)

    # M6 deflated Sharpe --------------------------------------------------------------------
    trial_srs = rets.apply(lambda r: r.mean() / r.std()).dropna()
    n_trials = len(trial_srs) + len(DEV_VARIANTS)
    sr, n_obs, skew, kurt = dsr.sr_moments(rets["kns_cv"])
    var_sr = float(trial_srs.var(ddof=1))
    M["M6"] = {
        "n_trials": n_trials,
        "trials_breakdown": {
            "kns_grid_points": len(sdf.grid()),
            "kns_cv_variants": 2,
            "baselines": 3,
            "dev_variants": len(DEV_VARIANTS),
        },
        "sr_monthly": sr, "sr_annual": sr * np.sqrt(12), "n_obs": n_obs,
        "skew": skew, "kurtosis": kurt,
        "var_trial_sr_monthly": var_sr,
        "expected_max_sr_monthly": dsr.expected_max_sr(var_sr, n_trials),
        "expected_max_sr_annual": dsr.expected_max_sr(var_sr, n_trials) * np.sqrt(12),
        "dsr": dsr.dsr(sr, var_sr, n_trials, n_obs, skew, kurt),
        "psr_vs_0": dsr.psr(sr, 0.0, n_obs, skew, kurt),
    }
    pd.Series({k: v for k, v in M["M6"].items() if not isinstance(v, dict)}).to_csv(
        RES / "dsr.csv", header=["value"]
    )
    print("M6", M["M6"])

    # M7 tests ------------------------------------------------------------------------------
    M["M7"] = {"pytest_passed": run_pytest()}
    print("M7", M["M7"])

    M["env"] = {
        "python": platform.python_version(),
        "machine": machine(),
        "date": date.today().isoformat(),
        "runtime_sec": round(time.time() - t0, 1),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    (RES / "metrics.json").write_text(json.dumps(M, indent=2, default=str))
    write_results_md(M)
    print(f"done in {time.time() - t0:.0f}s")


def write_results_md(M: dict) -> None:
    m1, m3, m4, m5, m6, env = M["M1"], M["M3"], M["M4"], M["M5"], M["M6"], M["env"]
    mt = {r["rule"]: r for r in M["M2"]}
    s = m5["strategies"]
    pct = lambda x: f"{x * 100:.0f}"  # noqa: E731
    end_year = m5["period"].split(" to ")[1][:4]
    md = f"""# signalaudit results
Python {env['python']} ; OSAP release {m1['release']} ; machine {env['machine']} ; date {env['date']}
## M1 Data
signals {m1['signals_kept']} of {m1['signals_in_release']} ; months {m1['months']} ({m1['first_month']} to {m1['last_month']}) ; signals with >=5 post-pub years {m1['signals_5y_post']}
## M2 Multiple testing (in-sample discoveries ; share positive post-publication)
t>1.96 {mt['naive_1.96']['discovered']} ; {pct(mt['naive_1.96']['share_post_positive'])}%   |  t>3.0 {mt['hlz_3.0']['discovered']} ; {pct(mt['hlz_3.0']['share_post_positive'])}%   |  Holm 5% {mt['holm_5pct']['discovered']} ; {pct(mt['holm_5pct']['share_post_positive'])}%   |  BY 5% {mt['by_5pct']['discovered']} ; {pct(mt['by_5pct']['share_post_positive'])}%
## M3 Decay (pooled, month-clustered SEs)
in-sample mean {m3['is_mean'] * 100:.3f} %/mo ; beta_OOS {m3['beta_oos'] * 100:.3f} (t {m3['t_oos']:.2f}) ; beta_Post {m3['beta_post'] * 100:.3f} (t {m3['t_post']:.2f}) ; decay {m3['decay_post_pct']:.0f}%
## M4 Shrinkage (cross-section: post-pub mean on in-sample mean)
raw slope {m4['raw']['slope']:.3f} R2 {m4['raw']['r2']:.3f} ; shrunk slope {m4['shrunk']['slope']:.3f} R2 {m4['shrunk']['r2']:.3f}
## M5 Walk-forward portfolios, 1991-{end_year}, 10% vol
Sharpe: EW all {s['ew_all']['sharpe_ann']:.2f} ; EW t>3 {s['ew_t3']['sharpe_ann']:.2f} ; top-10 in-sample {s['top10_sharpe']['sharpe_ann']:.2f} ; KNS SDF {s['kns_cv']['sharpe_ann']:.2f} ; KNS max DD {s['kns_cv']['max_drawdown'] * 100:.1f}% ; KNS alpha t {s['kns_cv']['alpha_t']:.2f}
## M6 Deflated Sharpe
trials {m6['n_trials']} ; DSR {m6['dsr']:.3f} ; PSR {m6['psr_vs_0']:.3f}
## M7
pytest {M['M7']['pytest_passed']} passing

---
### Notes and supporting numbers (all from results/metrics.json)
{notes(M)}
"""
    (ROOT / "RESULTS.md").write_text(md)
    section = RES / "learning" / "section.md"
    if section.exists():
        from signalaudit.learning import splice_results

        splice_results(ROOT / "RESULTS.md", section.read_text())


def notes(M: dict) -> str:
    m1, m3, m4, m5, m6 = M["M1"], M["M3"], M["M4"], M["M5"], M["M6"]
    mt = {r["rule"]: r for r in M["M2"]}
    by3 = M["M3_by_discoveries"]
    s = m5["strategies"]
    lines = [
        f"- Runtime {M['env']['runtime_sec']}s; pandas {M['env']['pandas']}, numpy {M['env']['numpy']}.",
        f"- M1: periods per signal from SignalDoc: in-sample = Jan(SampleStartYear)..Dec(SampleEndYear); "
        f"out-of-sample = after that through Dec(publication year); post-publication = after Dec(publication year). "
        f"{m1['signals_dropped_missing_dates']} signals dropped for missing dates.",
        f"- M2: t-stats are Newey-West (6 lags) on in-sample monthly long-short returns; p-values two-sided normal; "
        f"a discovery also needs t > 0 (OSAP signs every signal so long-short is expected positive). "
        f"Shares are over discoveries with >= {M['M2_extra']['min_post_months_for_share']} post-publication months "
        f"(t>1.96: {mt['naive_1.96']['with_post_data']}, t>3: {mt['hlz_3.0']['with_post_data']}, Holm: {mt['holm_5pct']['with_post_data']}, BY: {mt['by_5pct']['with_post_data']}). "
        f"Headline rule: BY 5% (FDR control valid under dependence). "
        f"Signals BY does not discover: {mt['not_by_5pct']['discovered']}, of which {pct1(mt['not_by_5pct']['share_post_positive'])}% have positive post-pub mean. "
        f"FF5+momentum alpha t > 3 in-sample: {M['M2_extra']['alpha_t_gt_3']} signals; > 1.96: {M['M2_extra']['alpha_t_gt_1.96']}.",
        f"- M2 average monthly returns (%): BY discoveries in-sample {mt['by_5pct']['mean_is_return'] * 100:.3f} vs post-pub {mt['by_5pct']['mean_post_return'] * 100:.3f}.",
        f"- M3: {m3['n_obs']:,} signal-months, {m3['n_signals']} signals, {m3['n_months']} month clusters (pre-sample months excluded). "
        f"In-sample mean is the average of per-signal in-sample means. Out-of-sample decay {m3['decay_oos_pct']:.0f}%. "
        f"Restricted to the {by3['n_signals']} BY discoveries: in-sample mean {by3['is_mean'] * 100:.3f}%/mo, "
        f"beta_Post {by3['beta_post'] * 100:.3f} (t {by3['t_post']:.2f}), decay {by3['decay_post_pct']:.0f}%.",
        f"- M4: prior mean {m4['prior_mean'] * 100:.3f}%/mo, prior sd {m4['prior_sd'] * 100:.3f}%/mo (ML), "
        f"average weight on own estimate {m4['avg_shrink_factor']:.2f}; n = {m4['raw']['n']} signals with >= 60 post-pub months. "
        f"Forecast MSE of post-pub mean: raw {m4['raw']['mse'] * 1e4:.3f}, shrunk {m4['shrunk']['mse'] * 1e4:.3f} (x1e-4); "
        f"reduction {m4['mse_reduction_pct']:.0f}%.",
        f"- M5: {m5['n_rebalances']} annual rebalances (Dec {FIRST_REBALANCE_YEAR}..), out-of-sample {m5['period']}; "
        f"training window starts 1963-07; a signal is eligible at year-end Y if published in year <= Y and has >= 60 months of history "
        f"({m5['signals_first_fold']} signals in the first fold, {m5['signals_last_fold']} in the last). "
        f"KNS CV picked median K = {m5['kns_median_K']:.0f}, median gamma = {m5['kns_median_gamma']:.3g}. "
        f"Robustness variant choosing (K, gamma) by fold Sharpe instead of KNS R^2: Sharpe {m5['kns_cv_sharpe']['sharpe_ann']:.2f}, "
        f"max DD {m5['kns_cv_sharpe']['max_drawdown'] * 100:.1f}%, alpha t {m5['kns_cv_sharpe']['alpha_t']:.2f}, median K = {m5['kns_sharpe_crit_median_K']:.0f} "
        f"(added after seeing the headline result; counted as a trial in M6, not used as the headline). "
        f"Best fixed grid point in hindsight: {m5['best_fixed_grid']} (Sharpe {m5['best_fixed_grid_sharpe']:.2f}; picking it would be look-ahead, shown only as context for the DSR).",
        "- M5 table (annualized; 10% vol target):",
        "",
        "| strategy | Sharpe | mean | vol | max DD | FF5+Mom alpha | alpha t |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, label in [("ew_all", "(a) EW all"), ("ew_t3", "(b) EW t>3"), ("top10_sharpe", "(c) top-10 Sharpe"), ("kns_cv", "(d) KNS SDF")]:
        r = s[name]
        lines.append(
            f"| {label} | {r['sharpe_ann']:.2f} | {r['ann_mean'] * 100:.1f}% | {r['ann_vol'] * 100:.1f}% | "
            f"{r['max_drawdown'] * 100:.1f}% | {r['alpha_ann'] * 100:.1f}% | {r['alpha_t']:.2f} |"
        )
    tb = m6["trials_breakdown"]
    lines += [
        "",
        f"- M6: trials = {tb['kns_grid_points']} fixed KNS (K, gamma) grid points + {tb['kns_cv_variants']} CV-selected KNS variants + {tb['baselines']} baselines"
        f" + {tb['dev_variants']} development variants. Each trial is a full walk-forward series. "
        f"KNS monthly SR {m6['sr_monthly']:.3f} (annual {m6['sr_annual']:.2f}), T = {m6['n_obs']}, skew {m6['skew']:.2f}, kurtosis {m6['kurtosis']:.2f}; "
        f"variance of trial SRs (monthly) {m6['var_trial_sr_monthly']:.5f}; expected max SR under the null "
        f"{m6['expected_max_sr_monthly']:.3f} monthly ({m6['expected_max_sr_annual']:.2f} annual).",
    ]
    return "\n".join(lines)


def pct1(x: float) -> str:
    return f"{x * 100:.0f}"


if __name__ == "__main__":
    main()
