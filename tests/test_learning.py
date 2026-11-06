"""Synthetic checks for event-time decay, trait interactions, and the publication-day model."""
import numpy as np
import pandas as pd
import pytest

from signalaudit import decay, load
from signalaudit import learning as L


def _panel(months, names, values, sample_start, sample_end, pub_year):
    panel = pd.DataFrame(values, index=months, columns=names)
    doc = pd.DataFrame(
        {"sample_start": sample_start, "sample_end": sample_end, "pub_year": pub_year},
        index=pd.Index(names, name="signal"),
    )
    return load.to_long(panel, doc), doc


def test_half_life_recovers_known_path():
    rng = np.random.default_rng(0)
    months = pd.period_range("1990-01", "2024-12", freq="M")
    n = 50
    names = [f"s{i:03d}" for i in range(n)]
    h_true, r_inf, mu = 3.0, 0.4, 0.01
    pub_ord = load.month_ordinal(2000, 12)
    m_ord = load.month_ordinal(months.year, months.month)
    elapsed = (m_ord - pub_ord) / 12.0
    post = m_ord > pub_ord
    noise = rng.normal(0, 0.004, size=(len(months), n))
    values = np.full((len(months), n), mu) + noise
    path = r_inf + (1 - r_inf) * np.exp(-np.log(2) * elapsed / h_true)
    values[post] = mu * path[post, None] + noise[post]
    long, doc = _panel(months, names, values, 1990, 1999, 2000)
    decorated = L.add_event_dummies(long, doc)
    columns = L.event_columns()
    pandas_fit = decay.decay_regression(decorated, columns=columns)
    numpy_fit = L.fit_decay_numpy(decorated, columns)
    for col in columns:
        assert numpy_fit["beta"][col] == pytest.approx(pandas_fit["beta"][col], rel=1e-6, abs=1e-12)
        assert numpy_fit["t"][col] == pytest.approx(pandas_fit["t"][col], rel=1e-4, abs=1e-6)

    table = L.event_time_table(decorated)
    fitted = L.fit_half_life(table["buckets"])
    assert fitted["h"] == pytest.approx(h_true, rel=0.2)
    assert fitted["r_inf"] == pytest.approx(r_inf, abs=0.1)


def _two_group(seed, gap, n_per=24, noise=0.02, shock=0.008):
    """Group B's post-publication retention is `gap` below group A's (0.80)."""
    rng = np.random.default_rng(seed)
    months = pd.period_range("1998-01", "2016-12", freq="M")
    n = n_per * 2
    names = [f"s{i:03d}" for i in range(n)]
    group = pd.Series(["A"] * n_per + ["B"] * n_per, index=names)
    mu = 0.01
    means = np.array([mu * 0.80] * n_per + [mu * (0.80 - gap)] * n_per)
    shock_t = rng.normal(0, shock, len(months))
    eps = rng.normal(0, noise, size=(len(months), n))
    values = mu + shock_t[:, None] + eps
    # sample ends 2007, published 2008: 2008 is out of sample, 2009-2016 is post-publication.
    post = months.year >= 2009
    values[post] = means + shock_t[post, None] + eps[post]
    long, _doc = _panel(months, names, values, 1998, 2007, 2008)
    return long, group


def test_extra_decay_interaction_is_detected():
    long, group = _two_group(seed=1, gap=0.30, n_per=40, noise=0.012, shock=0.005)
    # Group B keeps 30 percentage points less. The interaction is Post x B, so the t-stat is negative.
    tstat = L.interaction_tstat(long, group == "B")
    assert -tstat > 3


def test_equal_decay_interaction_is_null():
    inside = 0
    for seed in range(100):
        long, group = _two_group(seed=1000 + seed, gap=0.0)
        tstat = L.interaction_tstat(long, group == "B")
        inside += abs(tstat) < 2
    assert inside >= 90


def test_journal_proxy_absorbed_by_data_type():
    rng = np.random.default_rng(2)
    months = pd.period_range("1998-01", "2016-12", freq="M")
    n_per = 30
    n = n_per * 2
    names = [f"s{i:03d}" for i in range(n)]
    # Journal is a pure relabeling of data type: accounting data is published in
    # accounting journals, price data in finance journals. Only data type decays.
    data_type = pd.Series(["accounting"] * n_per + ["price"] * n_per, index=names)
    journal = pd.Series(["accounting"] * n_per + ["finance"] * n_per, index=names)
    mu = 0.01
    means = np.array([mu * 0.85] * n_per + [mu * 0.40] * n_per)
    shock_t = rng.normal(0, 0.006, len(months))
    eps = rng.normal(0, 0.015, size=(len(months), n))
    values = mu + shock_t[:, None] + eps
    post = months.year >= 2009
    values[post] = means + shock_t[post, None] + eps[post]
    long, _doc = _panel(months, names, values, 1998, 2007, 2008)
    traits = pd.DataFrame({"journal_group": journal, "data_type": data_type})
    is_mean = L.per_signal_is_mean(long)
    journal_spec = {"name": "journal", "column": "journal_group", "ref": "finance", "levels": ("accounting",)}
    data_spec = {"name": "data", "column": "data_type", "ref": "accounting", "levels": ("price",)}
    alone = L.estimate_from_specs(long, traits, [journal_spec], is_mean)
    joint = L.estimate_from_specs(long, traits, [data_spec, journal_spec], is_mean)
    alone_t = alone["by_trait"]["journal"]["groups"]["accounting"]["t"]
    joint_t = joint["by_trait"]["journal"]["groups"]["accounting"]["t"]
    # Accounting data keeps more of its return, and in this panel that is the accounting journal.
    assert alone_t > 3
    assert abs(joint_t) < 1.0


def test_prediction_without_signal_does_not_beat_baseline():
    rng = np.random.default_rng(3)
    n = 180
    frame = pd.DataFrame({col: rng.normal(size=n) for col in L.FEATURE_COLS})
    # Nothing predicts the outcome. A wide in-sample standard error makes the
    # shrinkage baseline a constant at the cross-sectional mean, which is the
    # best forecast available; noise features should not beat it.
    frame["is_mean"] = rng.normal(0.004, 0.0004, n)
    frame["is_se"] = np.full(n, 0.02)
    frame["is_t"] = frame["is_mean"] / frame["is_se"]
    frame["is_years"] = rng.uniform(8, 30, n)
    frame["pub_year"] = rng.integers(1990, 2014, n)
    frame["y"] = rng.normal(0.004, 0.003, n)
    cv = L.cross_validate_models(frame, n_splits=5, n_repeats=6, seed=3)
    assert cv["ridge"]["r2"] <= cv["baseline"]["r2"] + 0.02
    assert cv["trees"]["r2"] <= cv["baseline"]["r2"] + 0.02


def test_default_decay_keys_stay_the_same(synthetic):
    panel, doc = synthetic
    long = load.to_long(panel, doc)
    default = decay.decay_regression(long)
    explicit = decay.decay_regression(long, columns=["OOS", "Post"])
    assert "cov" not in default
    assert "beta" not in default
    assert explicit["beta_post"] == pytest.approx(default["beta_post"])
    assert explicit["t_post"] == pytest.approx(default["t_post"])
    assert set(explicit["beta"]) == {"OOS", "Post"}


@pytest.mark.skipif(not (load.DATA / "PredictorPortsFull.csv").exists(), reason="OSAP data not downloaded")
def test_columns_argument_reproduces_m3():
    panel, doc, _info = load.load_osap()
    long = load.to_long(panel, doc)
    fit = decay.decay_regression(long, columns=["OOS", "Post"])
    plain = decay.decay_regression(long)
    assert fit["beta_post"] == pytest.approx(plain["beta_post"])
    assert fit["t_post"] == pytest.approx(plain["t_post"])
    assert fit["beta_post"] == pytest.approx(-0.0036946640538308524, abs=5e-6)
    assert fit["t_post"] == pytest.approx(-6.486652678599986, abs=5e-3)


def test_linear_baseline_learns_the_haircut():
    """When the outcome is a pure haircut of in-sample strength, the strength-only line wins
    and the trait models must not count as winners."""
    rng = np.random.default_rng(5)
    n = 180
    frame = pd.DataFrame({col: rng.normal(size=n) for col in L.FEATURE_COLS})
    frame["is_mean"] = rng.uniform(0.002, 0.012, n)
    frame["is_se"] = np.full(n, 0.0015)
    frame["is_t"] = frame["is_mean"] / frame["is_se"]
    frame["is_years"] = rng.uniform(8, 30, n)
    frame["pub_year"] = rng.integers(1985, 2016, n)
    frame["y"] = 0.5 * frame["is_mean"] + rng.normal(0, 0.0005, n)
    cv = L.cross_validate_models(frame, n_splits=5, n_repeats=4, seed=5)
    assert cv["baseline"]["r2"] < 0  # no haircut: overpredicts
    assert cv["linear"]["r2"] > 0.8
    ev = L.evaluate_prediction(frame, n_splits=5, n_repeats=4, seed=5)
    assert ev["winner"] is None


def _era_panel(seed, early_pre, early_post, late=0.4, n_per=30):
    rng = np.random.default_rng(seed)
    months = pd.period_range("1975-01", "2024-12", freq="M")
    names = [f"s{i:03d}" for i in range(2 * n_per)]
    pub = np.array([1985] * n_per + [2005] * n_per)
    start, end = pub - 15, pub - 1
    mu = 0.01
    m_ord = load.month_ordinal(months.year, months.month)
    values = rng.normal(0, 0.01, size=(len(months), len(names))) + mu
    for j, p in enumerate(pub):
        after = m_ord - load.month_ordinal(p, 12)
        early_ret = early_pre if j < n_per else early_post
        values[(after > 0) & (after <= 60), j] += mu * (early_ret - 1)
        values[after > 60, j] += mu * (late - 1)
    panel = pd.DataFrame(values, index=months, columns=names)
    doc = pd.DataFrame({"sample_start": start, "sample_end": end, "pub_year": pub}, index=pd.Index(names, name="signal"))
    long = load.to_long(panel, doc)
    tr = pd.DataFrame({"pub_year": pub}, index=pd.Index(names, name="signal"))
    return L.add_event_dummies(long, doc), tr


def test_era_speed_recovers_a_known_gap():
    dec, tr = _era_panel(0, early_pre=0.9, early_post=0.4)
    out = L.era_speed(dec, tr, n_boot=200, seed=0)
    assert out["point"]["early_pre2000"] == pytest.approx(0.9, abs=0.12)
    assert out["point"]["early_post2000"] == pytest.approx(0.4, abs=0.12)
    assert out["ci"]["early_diff"][1] < 0


def test_era_speed_no_gap_is_not_significant():
    hits = 0
    for seed in range(10):
        dec, tr = _era_panel(seed, early_pre=0.6, early_post=0.6)
        out = L.era_speed(dec, tr, n_boot=100, seed=seed)
        lo, hi = out["ci"]["early_diff"]
        hits += int(lo > 0 or hi < 0)
    assert hits <= 2
