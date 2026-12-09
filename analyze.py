"""Run paired worlds and build simultaneous seed-level intervals."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import t

from model import PENALTIES, SCENARIOS, run

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
MARGINS = (0., .005, .01, .02, .03, .05, .10)


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def world(task):
    scenario, seed = task
    config = SCENARIOS["reference" if scenario == "reference replication" else scenario]
    options = [("learned", p) for p in (0., *PENALTIES)] + [("popularity", 0.)]
    return [
        dict(scenario=scenario, seed=seed, policy=policy, penalty=penalty, **row)
        for policy, penalty in options
        for row in run(seed, config, penalty, policy, trace=False)
    ]


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("scenario", "period", "policy", "penalty"))
        groups.setdefault(key, []).append(row)
    primary = {"engagement", "exposure_gini"}
    # Reference period 40 family covers all tested penalties and both decision endpoints.
    # A separate family covers every sensitivity cell, including the shorter horizon.
    def family_name(scenario, period):
        if period == 40 and scenario in ("reference", "reference replication"):
            return scenario
        return "sensitivity"

    counts = {name: 0 for name in ("reference", "reference replication", "sensitivity")}
    for scenario, period, policy, penalty in groups:
        if policy == "learned" and penalty:
            counts[family_name(scenario, period)] += 2
    summary = []
    for (scenario, period, policy, penalty), group in groups.items():
        baseline = {row["seed"]: row for row in groups[scenario, period, "learned", 0.]}
        if len(group) != len(baseline) or {row["seed"] for row in group} != set(baseline):
            raise ValueError("Unpaired or duplicate seeds")
        n = len(group)
        row = dict(scenario=scenario, period=period, policy=policy, penalty=penalty, n=n)
        family = counts[family_name(scenario, period)]
        for metric in ("engagement", "exposure_gini", "click_gini", "entrant_share", "coverage",
                       "retention", "p10_engagement", "fill"):
            values = np.array([item[metric] for item in group])
            delta = values - np.array([baseline[item["seed"]][metric] for item in group])
            comparisons = family if metric in primary and policy == "learned" and penalty else 1
            width = t.ppf(1 - .025 / comparisons, n - 1) * delta.std(ddof=1) / n**.5
            row.update({metric: values.mean(), metric + "_delta": delta.mean(),
                        metric + "_lo": delta.mean() - width, metric + "_hi": delta.mean() + width})
        summary.append(row)
    return summary


def decisions(summary):
    rows = []
    for row in summary:
        if row["policy"] != "learned" or not row["penalty"]:
            continue
        for margin in MARGINS:
            rows.append({k: row[k] for k in ("scenario", "period", "penalty")} | {
                "max_loss_clicks_per_visit": margin,
                "qualifies": row["engagement_lo"] >= -margin and row["exposure_gini_hi"] < 0,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.seeds < 2:
        parser.error("at least two seeds are required for intervals")
    OUT.mkdir(exist_ok=True)
    tasks = [(scenario, 12000 + seed) for scenario in SCENARIOS for seed in range(args.seeds)]
    tasks.extend(("reference replication", 38500 + seed) for seed in range(args.seeds))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for batch in pool.map(world, tasks, chunksize=2) for row in batch]
    summary = summarize(rows)
    write_csv(OUT / "worlds.csv", rows)
    write_csv(OUT / "simulation.csv", summary)
    write_csv(OUT / "tolerances.csv", decisions(summary))
    (OUT / "simulation.json").write_text(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
