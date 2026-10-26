"""Build the months x signals return panel and per-signal period dates.

All returns leave this module as decimals per month (OSAP and Ken French files are in percent).
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]


def release_id(data_dir: Path = DATA) -> str:
    return json.loads((data_dir / "osap_release.json").read_text())["release"]


def load_doc(data_dir: Path = DATA) -> pd.DataFrame:
    doc = pd.read_csv(data_dir / "SignalDoc.csv")
    doc = doc[doc["Cat.Signal"] == "Predictor"].set_index("Acronym")
    out = pd.DataFrame(
        {
            "sample_start": pd.to_numeric(doc["SampleStartYear"], errors="coerce"),
            "sample_end": pd.to_numeric(doc["SampleEndYear"], errors="coerce"),
            "pub_year": pd.to_numeric(doc["Year"], errors="coerce"),
            "authors": doc["Authors"],
            "journal": doc["Journal"],
            "category": doc["Cat.Economic"],
            "description": doc["LongDescription"],
        }
    )
    out.index.name = "signal"
    return out


def load_osap(data_dir: Path = DATA) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (panel, doc, info).

    panel: PeriodIndex (monthly) x signal, long-short 'op' portfolio returns in decimals.
    doc:   per kept signal: sample_start, sample_end, pub_year (+ descriptive columns).
    info:  counts for M1.
    """
    raw = pd.read_csv(
        data_dir / "PredictorPortsFull.csv",
        usecols=["signalname", "port", "date", "ret"],
        dtype={"port": str},
    )
    ls = raw[raw["port"] == "LS"].copy()
    ls["month"] = pd.to_datetime(ls["date"]).dt.to_period("M")
    panel = ls.pivot_table(index="month", columns="signalname", values="ret", aggfunc="first")
    panel = panel.sort_index() / 100.0
    panel.columns.name = "signal"

    doc = load_doc(data_dir)
    n_ports = panel.shape[1]
    has_dates = doc[["sample_end", "pub_year", "sample_start"]].notna().all(axis=1)
    keep = sorted(set(panel.columns) & set(doc.index[has_dates]))
    panel = panel[keep].dropna(how="all")
    doc = doc.loc[keep].astype({"sample_start": int, "sample_end": int, "pub_year": int})

    post = post_mask(panel, doc)
    post_months = (post & panel.notna()).sum()
    info = {
        "release": release_id(data_dir),
        "signals_in_release": int(n_ports),
        "signals_kept": len(keep),
        "signals_dropped_missing_dates": int(n_ports - len(keep)),
        "months": int(len(panel)),
        "first_month": str(panel.index.min()),
        "last_month": str(panel.index.max()),
        "signals_5y_post": int((post_months >= 60).sum()),
        "signals_any_post": int((post_months > 0).sum()),
    }
    return panel, doc, info


def month_ordinal(year, month) -> np.ndarray:
    """Months since 1970-01, the same integer scale as PeriodIndex.asi8 for freq 'M'."""
    return (np.asarray(year, dtype=np.int64) - 1970) * 12 + (np.asarray(month, dtype=np.int64) - 1)


def period_labels(panel: pd.DataFrame, doc: pd.DataFrame) -> pd.DataFrame:
    """Same shape as panel: 'IS' (original sample), 'OOS' (after sample end, through the
    publication year), 'POST' (after the publication year), 'PRE' (before the original
    sample) or None where the return is missing."""
    doc = doc.loc[panel.columns]
    start = month_ordinal(doc["sample_start"], 1)[None, :]
    end = month_ordinal(doc["sample_end"], 12)[None, :]
    pub = month_ordinal(doc["pub_year"], 12)[None, :]
    m = panel.index.asi8[:, None]
    lab = np.full(panel.shape, None, dtype=object)
    lab[m < start] = "PRE"
    lab[(m >= start) & (m <= end)] = "IS"
    lab[(m > end) & (m <= pub)] = "OOS"
    lab[m > np.maximum(end, pub)] = "POST"
    lab[panel.isna().values] = None
    return pd.DataFrame(lab, index=panel.index, columns=panel.columns)


def post_mask(panel: pd.DataFrame, doc: pd.DataFrame) -> pd.DataFrame:
    return period_labels(panel, doc) == "POST"


def to_long(panel: pd.DataFrame, doc: pd.DataFrame) -> pd.DataFrame:
    lab = period_labels(panel, doc)
    long = pd.DataFrame(
        {
            "ret": panel.stack(future_stack=True),
            "period": lab.stack(future_stack=True),
        }
    ).dropna()
    long.index.names = ["month", "signal"]
    return long.reset_index()


def _read_french_csv(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        text = zf.read(zf.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    header_idx = next(i for i, l in enumerate(lines) if l.startswith(","))
    cols = [c.strip() for c in lines[header_idx].split(",")[1:]]
    rows = []
    for line in lines[header_idx + 1 :]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts[0]) != 6 or not parts[0].isdigit():
            break  # monthly block ends where the annual block begins
        rows.append([parts[0]] + [float(p) for p in parts[1:]])
    df = pd.DataFrame(rows, columns=["yyyymm"] + cols)
    df.index = pd.PeriodIndex([pd.Period(f"{s[:4]}-{s[4:]}", "M") for s in df.pop("yyyymm")])
    return df.replace([-99.99, -999.0], np.nan) / 100.0


def load_factors(data_dir: Path = DATA) -> pd.DataFrame:
    ff5 = _read_french_csv(data_dir / "F-F_Research_Data_5_Factors_2x3_CSV.zip")
    mom = _read_french_csv(data_dir / "F-F_Momentum_Factor_CSV.zip")
    mom.columns = [c.strip() for c in mom.columns]
    out = ff5.join(mom[["Mom"]], how="inner")
    out.index.name = "month"
    return out
