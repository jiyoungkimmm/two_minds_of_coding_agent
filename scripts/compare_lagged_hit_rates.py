#!/usr/bin/env python3
"""Compare fixed reasoning R_t with separate A_t, A_(t+1), A_(t+2)."""
from __future__ import annotations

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
OUT = ROOT / "experiments/lagged_hit_rates63"
spec = importlib.util.spec_from_file_location("sampler", ROOT / "scripts/sample_separate_reasoning50.py")
sampler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sampler)

# v2: preserve absolute paths (including dotted directory names); remove broad
# prose-before-parenthesis matches; exclude known non-code GitHub brand match.
FILE = re.compile(r"(?<![\w/.-])/?(?:[\w.-]+/)*[\w.-]+\.(?:py|txt|json|yaml|yml|toml|cfg|md|rst|csv)\b")
IDENTIFIERS = [
    re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)`"),
    re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\("),
    re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b"),
    re.compile(r"\b[A-Z][A-Za-z0-9]*[a-z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*\b"),
    re.compile(r"\b\w*(?:Error|Exception|Warning)\b"),
]
STOP = set("the and for with this that from into will can not are has have been would should could then when where what which also more some def class import return self true false none print open read write list dict str int len get set add run make use try check find look see now just way step line code file test pass fail error issue fix need want let one two first next last like show call type value name path args arg cmd var obj bash github complete_task_and_submit_final_output".split())


def entities(text):
    found = set()
    for match in FILE.finditer(text):
        token = match.group(0).lower()
        token = re.sub(r"^/testbed/", "", token)
        token = re.sub(r"^\./", "", token)
        found.add(token)
    # Avoid extracting partial identifier fragments from filenames/paths.
    remainder = FILE.sub(" ", text)
    for pattern in IDENTIFIERS:
        for match in pattern.finditer(remainder):
            token = (match.group(1) if match.lastindex else match.group(0)).lower()
            if len(token) >= 3 and token not in STOP:
                found.add(token)
    return found


def basename_hit(left, right):
    """Sensitivity only: alias bare filename to a full path with same basename."""
    return left == right or ("/" not in left and "." in left and right.endswith("/" + left)) or ("/" not in right and "." in right and left.endswith("/" + right))


def hit(es, action, alias=False):
    hits = {e for e in es if any(basename_hit(e, a) if alias else e == a for a in action)}
    return len(hits) / len(es), sorted(hits)


def percentile(values, q):
    v = sorted(values)
    pos = (len(v)-1)*q
    lo = int(pos)
    hi = min(lo+1, len(v)-1)
    return v[lo] + (v[hi]-v[lo])*(pos-lo)


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ids = json.loads((ROOT / "experiments/common63_metrics/metadata.json").read_text())["instance_ids"]
    assert len(ids) == 63
    audited = {r["path"]: r["sha256"] for r in csv.DictReader((ROOT / "experiments/paper_sample_audit/input_sha256.csv").open())}
    manifest = {}

    def load(path):
        rel = str(path.relative_to(ROOT))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == audited[rel], f"Changed audit input: {rel}"
        manifest[rel] = digest
        return json.loads(path.read_text())

    groups = defaultdict(list)
    parsed = ROOT / "output/openrouter_toolcall_flatten_verified_98_with_steps/parsed/steps.jsonl"
    rel = str(parsed.relative_to(ROOT))
    assert hashlib.sha256(parsed.read_bytes()).hexdigest() == audited[rel]
    manifest[rel] = audited[rel]
    for line in parsed.open():
        r = json.loads(line)
        if r["instance_id"] in ids:
            groups[("P+N", r["instance_id"])].append(dict(
                step_index=r["step_index"], texts={"prompt": r["prompt_induced_thought"] or "", "native": r["llm_native_thought"] or ""},
                command=(r["command"] or "") if int(r["n_actions"]) > 0 else ""))
    for iid in ids:
        official = list((ROOT / "output/docent_exports/run_a_no_thinking" / iid).glob("*.json"))
        assert len(official) == 1
        for corpus, path in [("P-Only", official[0]), ("N-Anthropic", ROOT / f"output/claude_native_verified_100/{iid}/{iid}.traj.json")]:
            data = load(path)
            if corpus == "N-Anthropic":
                assert data["info"]["exit_status"] == "Submitted"
            messages = data["messages"]
            if isinstance(messages, str):
                messages = json.loads(messages)
            trajectory = groups[(corpus, iid)]
            for m in messages:
                if m.get("role") != "assistant":
                    continue
                if corpus == "P-Only":
                    text = m.get("content") or ""
                    assert isinstance(text, str)
                    cmds = sampler.commands_official(m)
                    if not cmds:
                        cmds = re.findall(r"```(?:bash|sh|shell)\s*\n(.*?)```", text, re.S | re.I)
                    text = re.sub(r"```(?:bash|sh|shell)\s*\n.*?```", "", text, flags=re.S | re.I)
                    text = re.sub(r"^\s*THOUGHT\s*:\s*", "", text, flags=re.I).strip()
                else:
                    text = "\n".join(b.get("thinking", "") for b in m["content"] if b.get("type") == "thinking").strip()
                    cmds = [b["input"]["command"] for b in m["content"] if b.get("type") == "tool_use" and isinstance(b.get("input"), dict) and isinstance(b["input"].get("command"), str)]
                trajectory.append(dict(step_index=len(trajectory), texts={"prompt" if corpus == "P-Only" else "native": text}, command="\n".join(cmds)))
    detail, exclusions, horizon_rows = [], [], []
    for (corpus, iid), trajectory in sorted(groups.items()):
        trajectory.sort(key=lambda r:r["step_index"])
        assert len({s["step_index"] for s in trajectory}) == len(trajectory)
        for index, step in enumerate(trajectory):
            text_sets = {ch: entities(text) for ch, text in step["texts"].items()}
            why = None
            if any(not t.strip() for t in step["texts"].values()):
                why = "empty_reasoning_in_channel_or_PN_pair"
            elif any(not es for es in text_sets.values()):
                why = "empty_entity_set_in_channel_or_PN_pair"
            elif index + 2 >= len(trajectory):
                why = "fewer_than_two_later_assistant_steps"
            elif any(trajectory[index+k]["step_index"] != step["step_index"]+k for k in range(3)):
                why = "nonconsecutive_step_indices"
            elif any(not trajectory[index+k]["command"].strip() for k in range(3)):
                why = "missing_command_at_one_or_more_of_t_t1_t2"
            exclusions.append(dict(corpus=corpus, instance_id=iid, step_index=step["step_index"], reason=why or "eligible"))
            for ch, es in text_sets.items():
                # Per-lag sensitivity retains every valid source entity set and
                # target command, without requiring other horizons/channels.
                for k in range(3):
                    if step["texts"][ch].strip() and es and index+k < len(trajectory) and trajectory[index+k]["step_index"] == step["step_index"]+k and trajectory[index+k]["command"].strip():
                        value, _ = hit(es, entities(trajectory[index+k]["command"]))
                        horizon_rows.append(dict(corpus=corpus, channel=ch, instance_id=iid, lag=k, rate=value))
                if why:
                    continue
                for k in range(3):
                    target = trajectory[index+k]
                    action = entities(target["command"])
                    value, matches = hit(es, action)
                    alias, _ = hit(es, action, alias=True)
                    detail.append(dict(corpus=corpus, channel=ch, instance_id=iid, source_step=step["step_index"],
                                       target_step=target["step_index"], lag=k, rate=value, basename_alias_rate=alias,
                                       reasoning_chars=len(step["texts"][ch]), reasoning_entities=sorted(es),
                                       action_entities=sorted(action), matched_entities=matches, command=target["command"]))
    # Cross-run primary comparison uses identical contributing issue IDs, not
    # artificial step pairing. PN naturally has identical pairs already.
    eligible_issues = {c: {r["instance_id"] for r in detail if r["corpus"] == c} for c in ["P+N", "P-Only", "N-Anthropic"]}
    cross_ids = eligible_issues["P-Only"] & eligible_issues["N-Anthropic"]
    primary = [r for r in detail if r["corpus"] == "P+N" or r["instance_id"] in cross_ids]
    grouped = defaultdict(list)
    for r in primary:
        grouped[(r["corpus"], r["channel"], r["lag"])].append(r)
    summary = []
    for (corpus, channel, lag), rs in sorted(grouped.items()):
        by_issue = defaultdict(list)
        for r in rs:
            by_issue[r["instance_id"]].append(r["rate"])
        summary.append(dict(corpus=corpus, channel=channel, lag=lag, source_steps=len(rs), issues=len(by_issue),
                            step_mean=statistics.mean(r["rate"] for r in rs),
                            issue_mean=statistics.mean(statistics.mean(v) for v in by_issue.values()),
                            basename_alias_step_mean=statistics.mean(r["basename_alias_rate"] for r in rs),
                            mean_reasoning_chars=statistics.mean(r["reasoning_chars"] for r in rs)))
    differences = []
    for name, left, right in [("PN_native_minus_prompt", ("P+N", "native"), ("P+N", "prompt")),
                               ("cross_native_minus_ponly", ("N-Anthropic", "native"), ("P-Only", "prompt"))]:
        for k in range(3):
            def issue_means(key):
                result = defaultdict(list)
                for r in grouped[(*key, k)]:
                    result[r["instance_id"]].append(r["rate"])
                return {iid: statistics.mean(v) for iid,v in result.items()}
            lm, rm = issue_means(left), issue_means(right)
            assert lm.keys() == rm.keys()
            ds = [lm[iid]-rm[iid] for iid in sorted(lm)]
            rng = random.Random(20261110+k)
            boots = [statistics.mean(rng.choices(ds, k=len(ds))) for _ in range(2000)]
            differences.append(dict(comparison=name, lag=k, issues=len(ds),
                                    issue_mean_difference=statistics.mean(ds),
                                    bootstrap_low=percentile(boots,.025), bootstrap_high=percentile(boots,.975)))
    counts = defaultdict(lambda: defaultdict(int))
    for r in exclusions:
        counts[r["corpus"]][r["reason"]] += 1
    exclusion_summary = [dict(corpus=c, reason=reason, steps=n) for c, rs in sorted(counts.items()) for reason,n in sorted(rs.items())]
    sensitivity = []
    for corpus, channel, lag in sorted({(r['corpus'],r['channel'],r['lag']) for r in horizon_rows}):
        rs=[r for r in horizon_rows if (r['corpus'],r['channel'],r['lag'])==(corpus,channel,lag)]
        sensitivity.append(dict(corpus=corpus,channel=channel,lag=lag,steps=len(rs),issues=len({r['instance_id'] for r in rs}),step_mean=statistics.mean(r['rate'] for r in rs)))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [("summary.csv",summary),("issue_differences.csv",differences),("exclusions.csv",exclusion_summary),("step_eligibility.csv",exclusions),("per_horizon_sensitivity.csv",sensitivity)]:
        write_csv(name, rows)
    with (OUT / "step_metrics.jsonl").open("w") as f:
        for r in primary:
            f.write(json.dumps(r)+"\n")
    metadata = dict(common_instance_ids=ids, cross_run_contributing_ids=sorted(cross_ids), input_sha256=manifest,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), extractor_version="v2_conservative",
                    file_pattern=FILE.pattern,identifier_patterns=[p.pattern for p in IDENTIFIERS],stopwords=sorted(STOP),
                    bootstrap=dict(unit="issue",replicates=2000,seed="20261110+lag"),
                    lag_definition="Assistant step offset, no skipped empty/actionless turns; independent targets, not cumulative")
    (OUT / "metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    print('EXCLUSIONS',dict(counts));print('DIFFERENCES',differences)


if __name__ == "__main__":
    main()
