#!/usr/bin/env python3
"""Compare exact future entity matches across separate runs of the same issues."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from count_future_entity_steps import MODES, ROOT, build_step_records, write_csv


ARMS = {"P-Only": "prompt", "N-Anthropic": "native"}
OUTPUT = ROOT / "experiments/separate_future_entity_steps63"


def load_cohorts(horizon):
    cohorts, inputs = {}, {}
    for arm, channel in ARMS.items():
        path = ROOT / "data/common63/normalized/by_corpus" / f"{arm}.jsonl"
        data = path.read_bytes()
        inputs[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
        rows = [json.loads(line) for line in data.splitlines()]
        groups = defaultdict(list)
        for row in build_step_records(rows, channels=(channel,)):
            if row["remaining_steps"] >= horizon:
                groups[row["instance_id"]].append(row["channels"][channel])
        cohorts[arm] = groups
    return cohorts, inputs


def compute_rates(cohorts, issues, horizon):
    details, summary = [], []
    for mode in MODES:
        for lag in range(1, horizon + 1):
            by_arm = {}
            for arm in ARMS:
                issue_rows = []
                for issue in issues:
                    steps = cohorts[arm][issue]
                    hits = sum(lag in step["matching_entities_by_lag"][mode] for step in steps)
                    issue_rows.append({
                        "entity_scope": mode, "lag": lag, "arm": arm, "issue": issue,
                        "eligible_steps": len(steps), "matching_steps": hits,
                        "step_fraction": hits / len(steps),
                    })
                by_arm[arm] = issue_rows
                details.extend(issue_rows)
            p, n = (by_arm[arm] for arm in ARMS)
            diffs = [b["step_fraction"] - a["step_fraction"] for a, b in zip(p, n)]
            rng = random.Random(20261110)
            bootstrap = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
            row = {"entity_scope": mode, "lag": lag, "common_issues": len(issues)}
            for label, arm_rows in (("p_only", p), ("n_anthropic", n)):
                eligible = sum(r["eligible_steps"] for r in arm_rows)
                hits = sum(r["matching_steps"] for r in arm_rows)
                row.update({
                    f"{label}_eligible_steps": eligible,
                    f"{label}_matching_steps": hits,
                    f"{label}_pooled_fraction": hits / eligible,
                    f"{label}_equal_issue_fraction": mean(r["step_fraction"] for r in arm_rows),
                })
            row.update(native_minus_prompt=mean(diffs), bootstrap_low=bootstrap[50],
                       bootstrap_high=bootstrap[1949])
            summary.append(row)
    return details, summary


def plot(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    rows = [row for row in summary if row["entity_scope"] == "any_entity"]
    lags = [row["lag"] for row in rows]
    prompt = [100 * row["p_only_equal_issue_fraction"] for row in rows]
    native = [100 * row["n_anthropic_equal_issue_fraction"] for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(left=.12, right=.96, bottom=.23, top=.77)
    fig.text(.12, .91, "Entity matches at exact future steps", fontsize=18, weight="bold")
    fig.text(.12, .85, f"P-Only vs N-Anthropic · {rows[0]['common_issues']} shared issues",
             fontsize=11, color="#475569")
    ax.fill_between(lags, prompt, native, color="#5b42b4", alpha=.10)
    ax.plot(lags, native, "o-", color="#5137a6", lw=2.5, label="N-Anthropic")
    ax.plot(lags, prompt, "s--", color="#526879", lw=2.2, label="P-Only")
    ax.set(xticks=lags, xticklabels=[f"t+{lag}" for lag in lags],
           ylim=(0, max(prompt + native) * 1.28),
           ylabel="Steps with ≥1 match", xlabel="Future response")
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="y", alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False)
    fig.text(.12, .075, "Each issue has equal weight. Within each run, the same source steps are used at every lag.",
             fontsize=8.5, color="#475569")
    fig.text(.12, .04, "A match is an entity mention in recorded command text.", fontsize=8.5, color="#475569")
    fig.savefig(output / "exact_lag.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be positive")
    cohorts, inputs = load_cohorts(args.horizon)
    issues = sorted(set.intersection(*(set(group) for group in cohorts.values())))
    if not issues:
        parser.error("No shared issues have complete windows at this horizon")
    details, summary = compute_rates(cohorts, issues, args.horizon)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "issue_rates.csv", details)
    plot(summary, args.output)
    metadata = {
        "horizon": args.horizon, "common_issues": issues, "source_sha256": inputs,
        "arm_channels": ARMS, "matching": "Existing heuristic entities and literal command matches",
        "eligibility": "At least horizon subsequent responses, fixed across all plotted lags",
        "bootstrap": "2000 paired issue resamples, seed 20261110; descriptive exploratory intervals",
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
