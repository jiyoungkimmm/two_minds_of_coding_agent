#!/usr/bin/env python3
"""Compute heuristic unique code entities per 100 reasoning words, common 63 issues.

Run: python3 scripts/analyze_entity_word_density.py
Standard library only. Does not modify existing analyses or manuscript files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRACTOR_PATH = ROOT / "scripts/compare_lagged_hit_rates.py"
spec = importlib.util.spec_from_file_location("density_entity_v2", EXTRACTOR_PATH)
extractor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extractor)
ARMS = [("P+N", "prompt"), ("P+N", "native"),
        ("P-Only", "prompt"), ("N-Anthropic", "native")]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt_reasoning(text):
    """Use the existing P-Only definition: omit shell action fences/THOUGHT label."""
    text = re.sub(r"```(?:bash|sh|shell)\s*\n.*?```", "", text, flags=re.S | re.I)
    return re.sub(r"^\s*THOUGHT\s*:\s*", "", text, flags=re.I).strip()


def measure(text):
    words = len(text.split())
    entities = sorted(extractor.entities(text))
    return dict(word_count=words, entity_count=len(entities), entities=entities,
                entities_per_100_words=100 * len(entities) / words if words else None)


def load_rows():
    """Read the released data/common63 snapshot.

    Inputs are byte-identical copies of the files used for the paper
    (verified against data/common63/manifest.csv release_sha256;
    only the api_key field was redacted, which the analysis never reads).
    """
    data = ROOT / "data/common63"
    metadata_path = data / "instance_ids.json"
    audit_path = data / "manifest.csv"
    ids = sorted(json.loads(metadata_path.read_text()))
    if len(ids) != 63 or len(set(ids)) != 63:
        raise ValueError("Expected the audited 63 unique issue IDs")
    audited = {r["snapshot_path"]: r["release_sha256"] for r in csv.DictReader(audit_path.open())}
    manifest = {}

    def read(path):
        rel = str(path.relative_to(data))
        digest = sha(path)
        if rel in audited and audited[rel] != digest:
            raise ValueError(f"Input changed since export: {rel}")
        manifest[str(path.relative_to(ROOT))] = digest
        return path.read_text()

    rows = []

    def add(corpus, iid, index, texts, source):
        paired_nonempty = all(text.strip() for text in texts.values())
        for channel, text in texts.items():
            metrics = measure(text)
            eligible = paired_nonempty if corpus == "P+N" else bool(metrics["word_count"])
            rows.append(dict(corpus=corpus, channel=channel, instance_id=iid,
                             step_index=index, source=source, **metrics,
                             eligible=eligible,
                             exclusion_reason="" if eligible else "empty_reasoning_in_channel_or_PN_pair"))

    parsed = data / "normalized/by_corpus/P+N.jsonl"
    for line in read(parsed).splitlines():
        r = json.loads(line)
        if r["instance_id"] in ids:
            add("P+N", r["instance_id"], r["step_index"],
                {"prompt": r["prompt_reasoning"] or "",
                 "native": r["native_reasoning"] or ""}, str(parsed.relative_to(ROOT)))
    for iid in ids:
        for corpus, path in [("P-Only", data / "instances" / iid / "P-Only.json"),
                             ("N-Anthropic", data / "instances" / iid / "N-Anthropic.traj.json")]:
            data_json = json.loads(read(path))
            messages = data_json["messages"]
            if isinstance(messages, str):
                messages = json.loads(messages)
            index = 0
            for message in messages:
                if message.get("role") != "assistant":
                    continue
                content = message.get("content")
                if corpus == "P-Only":
                    if content is not None and not isinstance(content, str):
                        raise ValueError(f"Unexpected P-Only content in {path}")
                    texts = {"prompt": prompt_reasoning(content or "")}
                else:
                    if not isinstance(content, list):
                        raise ValueError(f"Unexpected native content in {path}")
                    texts = {"native": "\n".join(b.get("thinking", "") for b in content
                                                if b.get("type") == "thinking").strip()}
                add(corpus, iid, index, texts, str(path.relative_to(ROOT)))
                index += 1
    identities = [(r["corpus"], r["channel"], r["instance_id"], r["step_index"]) for r in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate reasoning identities")
    manifest[str(metadata_path.relative_to(ROOT))] = sha(metadata_path)
    manifest[str(audit_path.relative_to(ROOT))] = sha(audit_path)
    return ids, rows, manifest


def aggregate(rows):
    return dict(steps=len(rows), mean_entities=statistics.mean(r["entity_count"] for r in rows),
                mean_words=statistics.mean(r["word_count"] for r in rows),
                mean_density=statistics.mean(r["entities_per_100_words"] for r in rows))


def summarize(rows):
    issue_groups = defaultdict(list)
    for r in rows:
        if r["eligible"]:
            issue_groups[(r["corpus"], r["channel"], r["instance_id"])].append(r)
    issues = [dict(corpus=c, channel=ch, instance_id=iid, **aggregate(rs))
              for (c, ch, iid), rs in sorted(issue_groups.items())]
    summary = []
    for corpus, channel in ARMS:
        all_rows = [r for r in rows if (r["corpus"], r["channel"]) == (corpus, channel)]
        kept = [r for r in all_rows if r["eligible"]]
        by_issue = [r for r in issues if (r["corpus"], r["channel"]) == (corpus, channel)]
        summary.append(dict(corpus=corpus, channel=channel, starting_steps=len(all_rows),
                            excluded_steps=len(all_rows)-len(kept), issues=len(by_issue),
                            **aggregate(kept),
                            zero_entity_steps=sum(r["entity_count"] == 0 for r in kept),
                            issue_mean_density=statistics.mean(r["mean_density"] for r in by_issue),
                            issue_mean_entities=statistics.mean(r["mean_entities"] for r in by_issue),
                            issue_mean_words=statistics.mean(r["mean_words"] for r in by_issue),
                            pooled_density=100 * sum(r["entity_count"] for r in kept) / sum(r["word_count"] for r in kept)))
    return issues, summary


def compare(issues, replicates, seed):
    differences, details = [], []
    for name, left, right in [
        ("PN_native_minus_prompt", ("P+N", "native"), ("P+N", "prompt")),
        ("cross_native_minus_ponly", ("N-Anthropic", "native"), ("P-Only", "prompt")),
    ]:
        lm = {r["instance_id"]: r["mean_density"] for r in issues if (r["corpus"], r["channel"]) == left}
        rm = {r["instance_id"]: r["mean_density"] for r in issues if (r["corpus"], r["channel"]) == right}
        common = sorted(lm.keys() & rm.keys())
        if not common:
            raise ValueError(f"No shared contributing issues for {name}")
        ds = [lm[iid] - rm[iid] for iid in common]
        rng = random.Random(seed)
        boots = [statistics.mean(rng.choices(ds, k=len(ds))) for _ in range(replicates)]
        differences.append(dict(comparison=name, issues=len(common),
                                excluded_left_only_issues=len(lm.keys()-rm.keys()),
                                excluded_right_only_issues=len(rm.keys()-lm.keys()),
                                issue_mean_difference=statistics.mean(ds),
                                bootstrap_low=extractor.percentile(boots, .025),
                                bootstrap_high=extractor.percentile(boots, .975)))
        details.extend(dict(comparison=name, instance_id=iid, left_density=lm[iid],
                            right_density=rm[iid], difference=lm[iid]-rm[iid]) for iid in common)
    return differences, details


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/entity_word_density63")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261110)
    args = parser.parse_args()
    if args.bootstrap_replicates < 1:
        parser.error("--bootstrap-replicates must be positive")
    ids, rows, manifest = load_rows()
    issues, summary = summarize(rows)
    differences, details = compare(issues, args.bootstrap_replicates, args.seed)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("summary.csv", summary), ("issue_metrics.csv", issues),
                       ("comparisons.csv", differences), ("issue_differences.csv", details)]:
        write_csv(out / name, data)
    with (out / "step_metrics.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    metadata = dict(instance_ids=ids, input_sha256=manifest, script_sha256=sha(Path(__file__)),
                    extractor_sha256=sha(EXTRACTOR_PATH), extractor_version="v2_conservative_heuristic",
                    word_definition="len(reasoning.split()): whitespace-separated nonempty items",
                    density_definition="100 * unique heuristic entity count / reasoning word count",
                    primary_weighting="Mean step density within issue, then equal mean across issues",
                    eligibility="Nonempty reasoning; BOTH channels required in P+N; zero entities retained; no action/future/success filtering added",
                    bootstrap=dict(unit="issue", replicates=args.bootstrap_replicates, seed=args.seed),
                    limitations=["Entities are heuristic, not manually validated; v2 lowercases identifiers and does not resolve aliases.",
                                 "Copied code/output inside reasoning remains in both numerator and denominator.",
                                 "Common 63 issue universe is selected partly by Anthropic Submitted status.",
                                 "Cross-run comparison is issue-paired only; stage and lengths are not matched.",
                                 "Density measures mention concentration, not exploration/planning or causality."],
                    source_processing="PN parsed reasoning fields; P-Only assistant text minus shell action fences and leading THOUGHT; Anthropic thinking blocks only")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    lines = ["# Reasoning entity word density (common 63 issues)", "",
             "Run: `python3 scripts/analyze_entity_word_density.py`", "",
             "Words = whitespace-separated nonempty items. Density = 100 × unique heuristic entities / words.",
             "Primary: mean step density within each issue, then equal weight across issues. Ratio of totals is supplementary.",
             "Empty P+N channels exclude the whole response pair; empty separate-run reasoning is excluded. Zero entities stay as zero.", "",
             "| Corpus/channel | Steps | Issues | Entities/step | Words/step | Density (issue mean) | Density (step mean) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['corpus']}/{r['channel']} | {r['steps']} | {r['issues']} | {r['mean_entities']:.3f} | {r['mean_words']:.2f} | {r['issue_mean_density']:.3f} | {r['mean_density']:.3f} |")
    lines.extend(["", "Differences are native minus prompt/P-Only, in entities per 100 words; percentile 95% issue bootstrap intervals.", ""])
    for r in differences:
        lines.append(f"- {r['comparison']}: {r['issue_mean_difference']:.3f} [{r['bootstrap_low']:.3f}, {r['bootstrap_high']:.3f}], {r['issues']} issues.")
    lines.extend(["", *[f"- {s}" for s in metadata["limitations"]], "",
                  "Outputs: step_metrics.jsonl (including exclusions), issue_metrics.csv, summary.csv, comparisons.csv, issue_differences.csv, metadata.json."])
    report = "\n".join(lines) + "\n"
    (out / "README.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
