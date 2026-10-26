import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def synthetic():
    """30 signals, 1960-01..2012-12, staggered sample/publication years, a few with late starts."""
    rng = np.random.default_rng(0)
    months = pd.period_range("1960-01", "2012-12", freq="M")
    n = 30
    names = [f"s{i:02d}" for i in range(n)]
    common = rng.normal(0, 0.02, size=(len(months), 1))
    panel = pd.DataFrame(
        0.004 + 0.5 * common + rng.normal(0, 0.03, size=(len(months), n)),
        index=months, columns=names,
    )
    for i in range(0, n, 5):
        panel.iloc[: 12 * (5 + i), i] = np.nan
    pub = rng.integers(1985, 2006, size=n)
    doc = pd.DataFrame(
        {
            "sample_start": 1963,
            "sample_end": pub - rng.integers(2, 6, size=n),
            "pub_year": pub,
        },
        index=pd.Index(names, name="signal"),
    )
    return panel, doc
