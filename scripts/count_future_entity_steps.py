#!/usr/bin/env python3
"""Count paired P+N reasoning steps with any entity match at future lags."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from compare_lagged_hit_rates import entities
from reasoning_entities_in_actions import present


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/common63/normalized/by_corpus/P+N.jsonl"
OUTPUT = ROOT / "experiments/pn_future_entity_steps63"
CHANNELS = ("prompt", "native")
MODES = ("any_entity", "absent_from_current_command")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_step_records(rows, channels=CHANNELS):
    runs = defaultdict(list)
    for row in rows:
        runs[row["instance_id"]].append(row)
    records = []
    for issue, run in sorted(runs.items()):
        run.sort(key=lambda row: row["step_index"])
        if [row["step_index"] for row in run] != list(range(len(run))):
            raise ValueError(f"Nonconsecutive step indices in {issue}")
        commands = [
            "\n".join(action["command"] or "" for action in row["actions"])
            for row in run
        ]
        for t, row in enumerate(run):
            channel_records = {}
            for channel in channels:
                mentioned = entities(row[f"{channel}_reasoning"] or "")
                current = {entity for entity in mentioned if present(entity, commands[t])}
                hits = {mode: {} for mode in MODES}
                for lag, command in enumerate(commands[t + 1:], 1):
                    found = {entity for entity in mentioned if present(entity, command)}
                    if found:
                        hits["any_entity"][lag] = sorted(found)
                    if found - current:
                        hits["absent_from_current_command"][lag] = sorted(found - current)
                channel_records[channel] = {
                    "reasoning_entities": sorted(mentioned),
                    "entities_in_current_command": sorted(current),
                    "matching_entities_by_lag": hits,
                }
            records.append({
                "step_id": row["step_id"],
                "instance_id": issue,
                "step_index": t,
                "remaining_steps": len(run) - t - 1,
                "channels": channel_records,
            })
    return records


def summarize(records, fixed_horizon):
    summary = []
    maximum = max(row["remaining_steps"] for row in records)
    for cohort, horizon_limit in (
        ("available_at_lag", maximum),
        ("fixed_window", fixed_horizon),
        ("equal_nonzero_entity_count", maximum),
    ):
        for lag in range(1, horizon_limit + 1):
            required = fixed_horizon if cohort == "fixed_window" else lag
            eligible = [row for row in records if row["remaining_steps"] >= required]
            if cohort == "equal_nonzero_entity_count":
                eligible = [
                    row for row in eligible
                    if len(row["channels"]["prompt"]["reasoning_entities"])
                    == len(row["channels"]["native"]["reasoning_entities"]) > 0
                ]
            if not eligible:
                continue
            for mode in MODES:
                flags = {"at_lag": [], "within_horizon": [], "first_at_lag": []}
                for row in eligible:
                    matched = [
                        row["channels"][ch]["matching_entities_by_lag"][mode]
                        for ch in CHANNELS
                    ]
                    flags["at_lag"].append(tuple(lag in hits for hits in matched))
                    flags["within_horizon"].append(
                        tuple(min(hits, default=maximum + 1) <= lag for hits in matched)
                    )
                    flags["first_at_lag"].append(
                        tuple(min(hits, default=maximum + 1) == lag for hits in matched)
                    )
                for metric, pairs in flags.items():
                    prompt = sum(p for p, _ in pairs)
                    native = sum(n for _, n in pairs)
                    summary.append({
                        "cohort": cohort,
                        "entity_scope": mode,
                        "metric": metric,
                        "lag": lag,
                        "eligible_steps": len(pairs),
                        "issues": len({row["instance_id"] for row in eligible}),
                        "prompt_steps": prompt,
                        "native_steps": native,
                        "prompt_fraction": prompt / len(pairs),
                        "native_fraction": native / len(pairs),
                        "native_only_steps": sum(n and not p for p, n in pairs),
                        "prompt_only_steps": sum(p and not n for p, n in pairs),
                        "both_steps": sum(p and n for p, n in pairs),
                        "neither_steps": sum(not p and not n for p, n in pairs),
                    })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-horizon", type=int, default=5)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    data = SOURCE.read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    records = build_step_records(rows)
    maximum = max(row["remaining_steps"] for row in records)
    if not 1 <= args.fixed_horizon <= maximum:
        parser.error(f"--fixed-horizon must be between 1 and {maximum}")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "summary.csv", summarize(records, args.fixed_horizon))
    with (args.output / "step_matches.jsonl").open("w") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "steps": len(records),
        "issues": len({row["instance_id"] for row in records}),
        "maximum_observed_lag": maximum,
        "fixed_horizon": args.fixed_horizon,
        "counting_unit": "One source response step per channel and metric",
        "matching": "Existing heuristic entity extraction and literal command matching",
        "target": "Recorded command text, including mentions in scripts and comments",
        "cohorts": {
            "available_at_lag": "Source steps with at least lag subsequent responses",
            "fixed_window": "Same source steps with at least fixed_horizon subsequent responses",
            "equal_nonzero_entity_count": "Available steps with equal positive entity counts across channels",
        },
        "empty_reasoning": "Retained with an empty entity set",
        "actionless_response": "Retained at its original index with no matching command",
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
