"""Download raw inputs into data/ (run once; run_all.py reads only these files).

- Open Source Asset Pricing (Chen & Zimmermann), latest release via `openassetpricing`:
  PredictorPortsFull.csv (original-paper portfolios) and SignalDoc.csv.
- Ken French Data Library: FF5 (2x3) monthly factors and the momentum factor.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parents[1] / "data"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = ["F-F_Research_Data_5_Factors_2x3_CSV.zip", "F-F_Momentum_Factor_CSV.zip"]


def _get(url: str) -> bytes:
    sess = requests.Session()
    resp = sess.get(url, timeout=300)
    resp.raise_for_status()
    # Large Google Drive files return an HTML "can't scan for viruses" page first.
    if b"<html" in resp.content[:2000].lower():
        from openassetpricing.gdrive_parse import _get_url_from_gdrive_confirmation

        resp = sess.get(_get_url_from_gdrive_confirmation(resp.text), timeout=600)
        resp.raise_for_status()
    return resp.content


def download_osap() -> None:
    from openassetpricing import urls
    from openassetpricing.gdrive_parse import _get_name_id_map

    releases = sorted(
        (re.findall(r"release(\d+)_url", n)[0] for n in dir(urls) if n.startswith("release")),
        key=lambda r: r if len(r) == 6 else r + "13",  # 2022 -> 202213 sorts after 202203 etc.
    )
    release = releases[-1]
    name_map, _ = _get_name_id_map(getattr(urls, f"release{release}_url"))
    rows = {r["download_name"]: r for r in name_map.iter_rows(named=True)}
    for key, fname in [("signal_doc", "SignalDoc.csv"), ("op", "PredictorPortsFull.csv")]:
        out = DATA / fname
        if out.exists():
            print(f"have {fname}")
            continue
        print(f"downloading {fname} ...", flush=True)
        out.write_bytes(_get(rows[key]["file_id"]))
    (DATA / "osap_release.json").write_text(
        json.dumps({"release": release, "downloaded": date.today().isoformat()}, indent=2)
    )
    print(f"OSAP release {release}")


def download_french() -> None:
    for fname in FRENCH_FILES:
        out = DATA / fname
        if out.exists():
            print(f"have {fname}")
            continue
        print(f"downloading {fname} ...", flush=True)
        out.write_bytes(_get(FRENCH + fname))


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    download_french()
    download_osap()
    sys.exit(0)
