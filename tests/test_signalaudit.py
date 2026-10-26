import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from signalaudit import backtest, decay, dsr, load, sdf, shrink
from signalaudit import tests as st


# --- single-signal tests and multiple testing -------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_newey_west_matches_statsmodels(seed):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=600)
    x = 0.003 + 0.02 * (e + 0.5 * np.r_[0, e[:-1]])  # MA(1) so the HAC correction matters
    mu, se, t = st.nw_mean(x, lags=6)
    res = sm.OLS(x, np.ones_like(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    assert mu == pytest.approx(res.params[0], rel=1e-12)
    assert se == pytest.approx(res.bse[0], rel=1e-10)
    assert t == pytest.approx(res.tvalues[0], rel=1e-10)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_by_matches_statsmodels(seed):
    rng = np.random.default_rng(seed)
    p = np.concatenate([rng.uniform(0, 1, 150), rng.uniform(0, 1e-4, 50)])
    rng.shuffle(p)
    ours = st.benjamini_yekutieli(p, 0.05)
    ref = multipletests(p, alpha=0.05, method="fdr_by")[0]
    assert ours.any()
    np.testing.assert_array_equal(ours, ref)


def test_holm_and_discovery_rules_nested():
    rng = np.random.default_rng(4)
    t = pd.Series(np.r_[rng.normal(0, 1, 100), rng.normal(4, 1, 100)])
    d = st.discoveries(t)
    # Holm (FWER) is at least as strict as BY (FDR), which is stricter than naive 1.96.
    assert (d["holm_5pct"] <= d["naive_1.96"]).all()
    assert (d["by_5pct"] <= d["naive_1.96"]).all()
    assert d["holm_5pct"].sum() <= d["by_5pct"].sum() + 5
    assert (d["hlz_3.0"] == (t > 3.0)).all()


# --- periods ----------------------------------------------------------------------------------

def test_period_labels(synthetic):
    panel, doc = synthetic
    lab = load.period_labels(panel, doc)
    s = doc.index[1]
    end, pub = doc.loc[s, "sample_end"], doc.loc[s, "pub_year"]
    assert lab.loc[pd.Period("1962-12", "M"), s] == "PRE"
    assert lab.loc[pd.Period("1963-01", "M"), s] == "IS"
    assert lab.loc[pd.Period(f"{end}-12", "M"), s] == "IS"
    assert lab.loc[pd.Period(f"{end + 1}-01", "M"), s] == "OOS"
    assert lab.loc[pd.Period(f"{pub}-12", "M"), s] == "OOS"
    assert lab.loc[pd.Period(f"{pub + 1}-01", "M"), s] == "POST"
    assert lab.isna().equals(panel.isna())


# --- decay ------------------------------------------------------------------------------------

def test_decay_matches_dummy_regression(synthetic):
    panel, doc = synthetic
    panel = panel.copy()
    lab = load.period_labels(panel, doc)
    panel = panel - 0.002 * (lab == "OOS") - 0.003 * (lab == "POST")
    long = load.to_long(panel, doc)
    ours = decay.decay_regression(long)

    df = long[long["period"] != "PRE"].reset_index(drop=True)
    X = pd.get_dummies(df["signal"], dtype=float)
    X["OOS"] = (df["period"] == "OOS").astype(float)
    X["Post"] = (df["period"] == "POST").astype(float)
    groups = pd.factorize(df["month"])[0]
    ref = sm.OLS(df["ret"], X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    assert ours["beta_oos"] == pytest.approx(ref.params["OOS"], rel=1e-8)
    assert ours["beta_post"] == pytest.approx(ref.params["Post"], rel=1e-8)
    assert ours["t_oos"] == pytest.approx(ref.tvalues["OOS"], rel=1e-6)
    assert ours["t_post"] == pytest.approx(ref.tvalues["Post"], rel=1e-6)
    assert ours["beta_post"] == pytest.approx(-0.003, abs=0.0015)


# --- shrinkage --------------------------------------------------------------------------------

def test_shrinkage_reduces_to_raw_when_prior_variance_infinite():
    rng = np.random.default_rng(5)
    m = pd.Series(rng.normal(0.005, 0.004, 200))
    se = pd.Series(rng.uniform(0.001, 0.003, 200))
    raw, _, _ = shrink.eb_shrink(m, se, prior_mean=0.0, prior_var=np.inf)
    np.testing.assert_allclose(raw, m)
    for big in [1e2, 1e6, 1e10]:
        out, _, _ = shrink.eb_shrink(m, se, prior_mean=0.0, prior_var=big)
        np.testing.assert_allclose(out, m, atol=0.01 / big)


def test_shrinkage_estimates_prior_and_pulls_toward_mean():
    rng = np.random.default_rng(6)
    true = rng.normal(0.006, 0.003, 2000)
    se = rng.uniform(0.001, 0.004, 2000)
    obs = true + rng.normal(0, se)
    shrunk, m0, tau2 = shrink.eb_shrink(obs, se)
    assert m0 == pytest.approx(0.006, abs=3e-4)
    assert np.sqrt(tau2) == pytest.approx(0.003, rel=0.1)
    assert np.mean((shrunk - true) ** 2) < np.mean((obs - true) ** 2)
    assert np.all(np.abs(shrunk - m0) <= np.abs(obs - m0) + 1e-15)


# --- SDF --------------------------------------------------------------------------------------

def test_kns_full_rank_no_penalty_is_mean_variance():
    rng = np.random.default_rng(7)
    a = rng.normal(size=(5, 5))
    cov = a @ a.T + np.eye(5)
    mu = rng.normal(size=5)
    pcs = sdf.PCs(cov)
    np.testing.assert_allclose(pcs.weights(mu, 5, 0.0), np.linalg.solve(cov, mu), rtol=1e-8)
    np.testing.assert_allclose(
        pcs.weights(mu, 5, 2.0), np.linalg.solve(cov + 2.0 * np.eye(5), mu), rtol=1e-8
    )


# --- walk-forward look-ahead ------------------------------------------------------------------

def test_walk_forward_never_uses_future_returns(synthetic):
    panel, doc = synthetic
    seen = []

    def spy(train):
        seen.append((train.index.max(), list(train.columns)))
        return backtest.equal_weight(train)

    strategies = {
        "spy": spy,
        "ew_t3": backtest.equal_weight_t3,
        "top10": backtest.top_sharpe,
        "kns": lambda tr: sdf.kns_family(tr),
    }
    rets, folds = backtest.walk_forward(panel, doc, strategies, first_year=1990, last_year=2010)
    assert len(folds) == len(seen) == 21
    for fold, (last, cols) in zip(folds, seen):
        assert last <= fold.rebalance, f"fold {fold.year} saw {last}"
        assert fold.train_last <= fold.rebalance
        assert fold.test_first == fold.rebalance + 1
        assert fold.test_last == fold.rebalance + 12
        assert (doc.loc[cols, "pub_year"] <= fold.year).all()
        assert fold.max_pub_year <= fold.year
    assert rets.index.min() == pd.Period("1991-01", "M")
    assert rets.index.max() == pd.Period("2011-12", "M")


def test_walk_forward_weights_unchanged_by_future_data(synthetic):
    """Scrambling every return after a fold's rebalance date must not change that fold's weights."""
    panel, doc = synthetic
    strategies = {
        "ew": backtest.equal_weight,
        "ew_t3": backtest.equal_weight_t3,
        "top10": backtest.top_sharpe,
        "kns": lambda tr: sdf.kns_family(tr),
    }
    _, base = backtest.walk_forward(panel, doc, strategies, first_year=1990, last_year=2010)
    rng = np.random.default_rng(8)
    for fold in base:
        future = panel.index > fold.rebalance
        scrambled = panel.copy()
        scrambled.loc[future] = rng.normal(0.05, 0.5, size=(future.sum(), panel.shape[1]))
        _, alt = backtest.walk_forward(
            scrambled, doc, strategies, first_year=fold.year, last_year=fold.year
        )
        for name, w in fold.weights.items():
            pd.testing.assert_series_equal(alt[0].weights[name], w, check_exact=False, rtol=1e-12)


@pytest.mark.skipif(not (load.DATA / "PredictorPortsFull.csv").exists(), reason="OSAP data not downloaded")
def test_walk_forward_real_data_respects_publication_dates():
    panel, doc, _ = load.load_osap()
    seen = []

    def spy(train):
        seen.append((train.index.max(), list(train.columns)))
        return backtest.equal_weight(train)

    _, folds = backtest.walk_forward(panel, doc, {"spy": spy}, first_year=1990)
    assert folds[-1].test_last == panel.index.max()
    for fold, (last, cols) in zip(folds, seen):
        assert last <= fold.rebalance
        assert (doc.loc[cols, "pub_year"] <= fold.year).all()


# --- deflated Sharpe ratio --------------------------------------------------------------------

def test_dsr_matches_paper_example():
    """Bailey & Lopez de Prado (2014), numerical example: annualized SR 2.5 on 1,250 daily
    observations, 100 trials with annualized SR variance 0.5, skew -3, kurtosis 10.
    The paper reports E[max SR] ~ 0.1132 (daily) and DSR ~ 0.9004."""
    var_sr = 0.5 / 250
    assert dsr.expected_max_sr(var_sr, 100) == pytest.approx(0.1132, abs=1e-4)
    value = dsr.dsr(2.5 / np.sqrt(250), var_sr, 100, 1250, -3.0, 10.0)
    assert value == pytest.approx(0.9004, abs=1e-3)


def test_psr_basic_properties():
    assert dsr.psr(0.0, 0.0, 100, 0.0, 3.0) == pytest.approx(0.5)
    assert dsr.psr(0.2, 0.0, 400, 0.0, 3.0) > dsr.psr(0.2, 0.0, 100, 0.0, 3.0)
    # fat tails and negative skew lower confidence
    assert dsr.psr(0.2, 0.0, 400, -2.0, 10.0) < dsr.psr(0.2, 0.0, 400, 0.0, 3.0)
