#!/usr/bin/env python3
"""Freeze independent 50-trace samples for P-Only and N-Anthropic review."""
import csv
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/ponly_native_manual50"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def commands_official(message):
    commands = []
    for tc in message.get("tool_calls") or []:
        function = tc.get("function")
        args = tc.get("arguments", {})
        if isinstance(function, dict):
            args = function.get("arguments", args)
        if isinstance(args, str):
            args = json.loads(args)
        if isinstance(args, dict) and isinstance(args.get("command"), str):
            commands.append(args["command"])
    return commands


def main():
    ids = json.loads((ROOT / "experiments/common63_metrics/metadata.json").read_text())["instance_ids"]
    hashes = {r["path"]: r["sha256"] for r in csv.DictReader((ROOT / "experiments/paper_sample_audit/input_sha256.csv").open())}
    pools = {"P-Only": [], "N-Anthropic": []}
    manifests = []
    counts = {}
    for source in pools:
        total = empty = 0
        for iid in ids:
            paths = list((ROOT / "output/docent_exports/run_a_no_thinking" / iid).glob("*.json")) if source == "P-Only" else [ROOT / f"output/claude_native_verified_100/{iid}/{iid}.traj.json"]
            assert len(paths) == 1, (iid, paths)
            path = paths[0]
            assert sha(path) == hashes[str(path.relative_to(ROOT))], path
            manifests.append(dict(source=source, instance_id=iid, path=str(path.relative_to(ROOT)), sha256=sha(path)))
            data = json.loads(path.read_text())
            messages = data["messages"]
            if isinstance(messages, str):
                messages = json.loads(messages)
            trajectory = []
            for mi, message in enumerate(messages):
                if message.get("role") != "assistant":
                    continue
                if source == "P-Only":
                    original = message.get("content") or ""
                    assert isinstance(original, str)
                    cmds = commands_official(message)
                    fenced = re.findall(r"```(?:bash|sh|shell)\s*\n(.*?)```", original, re.S | re.I)
                    if not cmds:
                        cmds = fenced
                    # Remove shell action blocks and only a leading THOUGHT label.
                    text = re.sub(r"```(?:bash|sh|shell)\s*\n.*?```", "", original, flags=re.S | re.I)
                    text = re.sub(r"^\s*THOUGHT\s*:\s*", "", text, flags=re.I).strip()
                else:
                    blocks = message["content"]
                    text = "\n".join(b.get("thinking", "") for b in blocks if b.get("type") == "thinking").strip()
                    cmds = [b["input"]["command"] for b in blocks if b.get("type") == "tool_use" and isinstance(b.get("input"), dict) and isinstance(b["input"].get("command"), str)]
                total += 1
                empty += not bool(text)
                trajectory.append(dict(instance_id=iid, step_index=len(trajectory), message_index=mi, text=text,
                                       command="\n".join(cmds), command_count=len(cmds), source=source,
                                       source_path=str(path.relative_to(ROOT))))
            for i, item in enumerate(trajectory):
                item["next_steps"] = [{k: x[k] for k in ["step_index", "command", "command_count"]} for x in trajectory[i+1:i+4]]
                if item["text"]:
                    pools[source].append(item)
        pools[source].sort(key=lambda r: (r["instance_id"], r["step_index"]))
        counts[source] = dict(instances=63, assistant_steps=total, empty_reasoning_excluded=empty, eligible_nonempty_steps=len(pools[source]))
    selected = {source: random.Random(seed).sample(pools[source], 50) for source, seed in [("P-Only", 20261111), ("N-Anthropic", 20261112)]}
    packet, keys = [], []
    rng = random.Random(20261113)
    for i in range(50):
        sources = ["P-Only", "N-Anthropic"]
        rng.shuffle(sources)
        item = {"sample_id": i+1}
        for slot, source in zip(["A", "B"], sources):
            item[slot] = {k: v for k, v in selected[source][i].items() if k not in ["source", "source_path"]}
            keys.append(dict(sample_id=i+1, slot=slot, source=source, source_path=selected[source][i]["source_path"]))
        packet.append(item)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in [("packet.json", packet), ("channel_key.json", keys), ("input_manifest.json", manifests),
                          ("selection.json", dict(counts=counts, common_instance_ids=ids,
                           seeds={"P-Only":20261111, "N-Anthropic":20261112, "slot_assignment":20261113},
                           selected_instances={s:len({r['instance_id'] for r in rs}) for s,rs in selected.items()},
                           note="Independent step-weighted random samples without replacement. A/B rows are arbitrary display pairs, not matched issue/step pairs."))]:
        (OUT / name).write_text(json.dumps(content, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(counts, indent=2))
    print('Selected instances', {s:len({r['instance_id'] for r in rs}) for s,rs in selected.items()})


if __name__ == "__main__":
    main()
