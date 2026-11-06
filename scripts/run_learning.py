"""Event-time decay, trait regressions, and the publication-day forecast.

    python scripts/run_learning.py

Reads data/ only. Writes results/learning/, figures/, and the M8-M11 block in RESULTS.md.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from signalaudit import decay, load  # noqa: E402
from signalaudit import learning as L  # noqa: E402

RES = ROOT / "results" / "learning"
FIG = ROOT / "figures"
N_BOOT = 1000


def _pytest() -> int:
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    text = out.stdout + "\n" + out.stderr
    (ROOT / "results" / "pytest.txt").write_text(text)
    print(out.stdout)
    if out.returncode != 0:
        print(out.stderr)
        raise SystemExit("pytest failures")
    import re

    match = re.search(r"(\d+) passed", out.stdout)
    return int(match.group(1)) if match else 0


def _interaction(records, trait, level):
    return next(r for r in records if r["trait"] == trait and r["level"] == level)


def main() -> None:
    t0 = time.time()
    RES.mkdir(parents=True, exist_ok=True)
    panel, doc, info = load.load_osap()
    labels = load.period_labels(panel, doc)
    long = load.to_long(panel, doc)
    tr = L.traits(signals=doc.index)
    if len(tr) != 212 or not tr.index.equals(doc.index):
        raise SystemExit(f"trait table has {len(tr)} rows, expected the 212 kept signals")
    missing = tr[["journal_group", "data_type", "cost_group"]].isna().any()
    if missing.any():
        raise SystemExit(f"trait table has missing codes: {missing[missing].index.tolist()}")

    mapping = L.journal_mapping(tr)
    print("journal mapping")
    print(mapping.to_string(index=False))
    print("group counts")
    for col in ("journal_group", "data_type", "cost_group", "form", "era"):
        print(col)
        print(tr[col].value_counts().to_string())
    other = mapping[mapping["journal_group"] == "other"]
    mapping_text = (
        "Journal mapping (code, name, n). Finance: "
        + "; ".join(
            f"{r.journal} ({r.journal_name}, {r.n})"
            for r in mapping[mapping.journal_group == "finance"].itertuples()
        )
        + ". Accounting: "
        + "; ".join(
            f"{r.journal} ({r.journal_name}, {r.n})"
            for r in mapping[mapping.journal_group == "accounting"].itertuples()
        )
        + ". Other: "
        + "; ".join(
            f"{r.journal} ({r.journal_name}, {r.n})" for r in other.itertuples()
        )
        + "."
    )
    print(mapping_text)

    strength = L.signal_strength(panel, labels)
    base = L.shrink_baseline(strength)
    print(
        "M4 check raw MSE",
        f"{base['raw']['mse']:.6e}",
        "shrunk MSE",
        f"{base['shrunk']['mse']:.6e}",
    )
    m3 = decay.decay_regression(long)
    print("M3 check beta_post", f"{m3['beta_post']:.6f}", "t", f"{m3['t_post']:.2f}")

    print("event-time regression", flush=True)
    decorated = L.add_event_dummies(long, doc)
    event = L.event_time_table(decorated)
    half = L.fit_half_life(event["buckets"])
    print("half-life", half, flush=True)
    print(f"block bootstrap, {N_BOOT} draws", flush=True)
    boot = L.bootstrap_half_life(decorated, event["buckets"], n_boot=N_BOOT, seed=0)
    print(f"bootstrap kept {boot['n_boot_ok']} draws; h CI {boot['h_ci']}; r_inf CI {boot['r_inf_ci']}", flush=True)
    eras = L.era_half_lives(decorated, tr)
    for name, fit in eras.items():
        print(f"era {name}: h {fit['h']:.3f} r_inf {fit['r_inf']:.3f} buckets {fit['buckets_used']}", flush=True)

    print(f"era speed, {N_BOOT} block-bootstrap draws", flush=True)
    era_sp = L.era_speed(decorated, tr, n_boot=N_BOOT, seed=0)
    print(L._era_speed_line(era_sp), flush=True)
    era_sp["draws"].to_csv(RES / "bootstrap_era_speed.csv", index=False)
    era_sp_json = {k: v for k, v in era_sp.items() if k != "draws"}

    is_mean = strength["is_mean"]
    print("trait regressions", flush=True)
    single_records = []
    by_trait = {}
    for spec in L.TRAIT_SPECS:
        fit = L.estimate_from_specs(decorated, tr, [spec], is_mean)
        by_trait[spec["name"]] = fit["by_trait"][spec["name"]]
        single_records.extend(fit["interactions"])
        groups = fit["by_trait"][spec["name"]]["groups"]
        printable = ", ".join(
            f"{level} n={rec['n']} is_mean={rec['is_mean'] * 100:.3f}%/mo retention={rec['retention']:.2f}"
            for level, rec in groups.items()
        )
        print(f"  {spec['name']}: {printable}")
    L.apply_holm(single_records)
    single = {"by_trait": by_trait, "interactions": single_records}

    joint = L.fit_joint_retention(decorated, tr, is_mean)
    j_acct = _interaction(joint["interactions"], "journal", "accounting")
    print(f"joint journal accounting t {j_acct['t']:.2f} Holm {j_acct['holm_p']:.3g} dropped {joint['dropped']}")

    scaled_long, scaled_mean = L.scale_returns(decorated, strength)
    print(f"scaled sample n {scaled_mean.size}, min in-sample mean {strength.loc[scaled_mean.index, 'is_mean'].min():.6f}")
    scaled_records = []
    scaled_traits = {}
    for spec in L.TRAIT_SPECS:
        fit = L.estimate_from_specs(scaled_long, tr.loc[scaled_mean.index], [spec], scaled_mean)
        scaled_traits[spec["name"]] = fit["by_trait"][spec["name"]]
        scaled_records.extend(fit["interactions"])
    scaled = {"by_trait": scaled_traits, "interactions": scaled_records, "n": int(len(scaled_mean))}

    attention = L.attention_splits(decorated, tr, is_mean)
    for group, rec in attention.items():
        if rec.get("skipped"):
            print(f"attention {group}: skipped")
        else:
            print(
                f"attention {group}: low {_fmt(rec['low'])} (n={rec['n_low']}) "
                f"high {_fmt(rec['high'])} (n={rec['n_high']})"
            )

    print("prediction model", flush=True)
    frame = L.prediction_frame(tr, strength)
    pred = L.evaluate_prediction(frame, n_splits=10, n_repeats=20, seed=0)
    print(
        "CV R2",
        {k: round(pred["cv"][k]["r2"], 3) for k in ("baseline", "linear", "ridge", "trees")},
        "time-split R2",
        {k: round(pred["time_split"][k]["r2"], 3) for k in ("baseline", "linear", "ridge", "trees")},
        "winner",
        pred["winner"],
    )

    oos_ret = 1 + m3["beta_oos"] / m3["is_mean"]
    post_ret = 1 + m3["beta_post"] / m3["is_mean"]
    first = event["buckets"][0]["retention"]
    sanity = min(oos_ret, post_ret) <= first <= max(oos_ret, post_ret)
    print(f"first-year retention {first:.3f}; OOS {oos_ret:.3f}; post {post_ret:.3f}; between={sanity}")

    half_life = {
        **half,
        "h_ci": boot["h_ci"],
        "r_inf_ci": boot["r_inf_ci"],
        "n_boot": boot["n_boot"],
        "n_boot_ok": boot["n_boot_ok"],
        "block": boot["block"],
        "seed": boot["seed"],
    }
    m8 = {
        "buckets": event["buckets"],
        "is_mean": event["is_mean"],
        "half_life": half_life,
        "eras": eras,
        "era_speed": era_sp_json,
        "oos_retention": oos_ret,
        "post_retention": post_ret,
        "decay_post_pct": m3["decay_post_pct"],
        "sanity_first_year_between": bool(sanity),
    }
    m9 = {"single": single, "joint": joint, "scaled": scaled, "scaled_n": scaled["n"], "attention": attention}
    m10 = {
        **pred,
        "n": int(len(frame)),
        "full_sample_raw_mse": base["raw"]["mse"],
        "full_sample_shrunk_mse": base["shrunk"]["mse"],
        "m4_shrunk_mse": base["shrunk"]["mse"],
        "m4_raw_mse": base["raw"]["mse"],
    }
    metrics = {
        "release": info["release"],
        "traits_counts": {col: tr[col].value_counts().to_dict() for col in ("journal_group", "data_type", "cost_group", "form", "era")},
        "journal_mapping_text": mapping_text,
        "M8": m8,
        "M9": m9,
        "M10": m10,
        "M11": {"pytest_passed": None, "runtime_sec": None},
    }

    _write_tables(tr, strength, mapping, event, half_life, boot, eras, single, joint, scaled, attention, pred, frame)
    L.save_figures({"buckets": event["buckets"], "half_life": half_life}, single, joint, FIG)

    print("pytest", flush=True)
    passed = _pytest()
    metrics["M11"] = {"pytest_passed": passed, "runtime_sec": round(time.time() - t0, 1)}
    section = L.render_section(metrics)
    (RES / "section.md").write_text(section)
    L.splice_results(ROOT / "RESULTS.md", section)
    # Draws stay in the csv; the json keeps the summary.
    L.dump_json(RES / "metrics.json", metrics)
    print(section)
    print(f"done in {time.time() - t0:.0f}s")


def _fmt(rec) -> str:
    return f"{rec['retention']:.2f}" if np.isfinite(rec.get("retention", np.nan)) else "na"


def _flat_groups(by_trait, model: str) -> list[dict]:
    rows = []
    for trait, block in by_trait.items():
        for level, rec in block["groups"].items():
            rows.append(
                {
                    "model": model,
                    "trait": trait,
                    "level": level,
                    "reference": rec.get("reference", False),
                    "n": rec["n"],
                    "is_mean": rec["is_mean"],
                    "retention": rec["retention"],
                    "ci_low": rec["ci_low"],
                    "ci_high": rec["ci_high"],
                    "t": rec.get("t", np.nan),
                    "p": rec.get("p", np.nan),
                    "holm_p": rec.get("holm_p", np.nan),
                }
            )
    return rows


def _write_tables(tr, strength, mapping, event, half_life, boot, eras, single, joint, scaled, attention, pred, frame):
    tr.join(strength).to_csv(RES / "traits.csv")
    mapping.to_csv(RES / "journal_mapping.csv", index=False)
    pd.DataFrame(event["buckets"]).to_csv(RES / "event_time.csv", index=False)
    era_rows = [{"era": "all", **{k: half_life[k] for k in ("h", "r_inf", "n_buckets")}}]
    for name, fit in eras.items():
        era_rows.append({"era": name, "h": fit["h"], "r_inf": fit["r_inf"], "n_buckets": fit["n_buckets"], "n_signals": fit["n_signals"]})
    pd.DataFrame(era_rows).to_csv(RES / "half_life.csv", index=False)
    pd.DataFrame({"h": boot["h_draws"], "r_inf": boot["r_inf_draws"]}).to_csv(RES / "bootstrap_half_life.csv", index=False)
    groups = _flat_groups(single["by_trait"], "single")
    groups += [
        {
            "model": "joint_at_mean_covariates",
            "trait": "journal",
            "level": level,
            "reference": level == "finance",
            "n": rec["n"],
            "is_mean": rec["is_mean"],
            "retention": rec["retention"],
            "ci_low": rec["ci_low"],
            "ci_high": rec["ci_high"],
            "t": np.nan,
            "p": np.nan,
            "holm_p": np.nan,
        }
        for level, rec in joint["groups"].items()
    ]
    groups += _flat_groups(scaled["by_trait"], "scaled_t_above_1.96")
    pd.DataFrame(groups).to_csv(RES / "trait_groups.csv", index=False)
    interactions = [{**r, "model": "single"} for r in single["interactions"]]
    interactions += [{**r, "model": "joint"} for r in joint["interactions"]]
    interactions += [{**r, "model": "scaled"} for r in scaled["interactions"]]
    pd.DataFrame(interactions).to_csv(RES / "interactions.csv", index=False)
    att_rows = []
    for group, rec in attention.items():
        if rec.get("skipped"):
            att_rows.append({"journal_group": group, "skipped": True})
            continue
        for side in ("low", "high"):
            row = rec[side]
            att_rows.append(
                {
                    "journal_group": group,
                    "side": side,
                    "n": row["n"],
                    "retention": row["retention"],
                    "ci_low": row["ci_low"],
                    "ci_high": row["ci_high"],
                    "t": row.get("t", np.nan),
                    "median_log_cites_per_year": rec["median_log_cites_per_year"],
                }
            )
    pd.DataFrame(att_rows).to_csv(RES / "attention.csv", index=False)
    cv_rows = [{"model": k, **pred["cv"][k]} for k in ("baseline", "linear", "ridge", "trees")]
    pd.DataFrame(cv_rows).to_csv(RES / "prediction_cv.csv", index=False)
    split_rows = [{"model": k, **pred["time_split"][k]} for k in ("baseline", "linear", "ridge", "trees")]
    pd.DataFrame(split_rows).to_csv(RES / "prediction_time.csv", index=False)
    pd.DataFrame(pred["top_features"]).to_csv(RES / "prediction_features.csv", index=False)
    frame[L.FEATURE_COLS + ["y", "is_se", "post_months"]].to_csv(RES / "prediction_frame.csv")


if __name__ == "__main__":
    main()
