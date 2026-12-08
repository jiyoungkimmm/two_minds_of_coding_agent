#!/usr/bin/env python3
"""Locate each frozen reasoning entity directly in each lag's command text."""
import csv
import hashlib
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/lagged_hit_rates63/step_metrics.jsonl"
OUT = ROOT / "experiments/reasoning_entity_action_presence63"


def present(entity, command):
    # Same lowercase entity representation as the frozen reasoning extractor.
    # Normalize repository root, but DO NOT extract entities from the action.
    command = command.lower().replace("/testbed/", "").replace("./", "")
    pattern = r"(?<![A-Za-z0-9_])" + re.escape(entity) + r"(?![A-Za-z0-9_])"
    return bool(re.search(pattern, command))


def csv_write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    rows = [json.loads(line) for line in SOURCE.open()]
    detail, entity_rows = [], []
    for r in rows:
        entities = r["reasoning_entities"]
        hits = [entity for entity in entities if present(entity, r["command"])]
        detail.append(dict(corpus=r["corpus"], channel=r["channel"], instance_id=r["instance_id"],
                           source_step=r["source_step"], target_step=r["target_step"], lag=r["lag"],
                           n_reasoning_entities=len(entities), n_entities_present=len(hits),
                           hit_rate=len(hits)/len(entities), reasoning_entities=entities,
                           present_entities=hits, absent_entities=sorted(set(entities)-set(hits)), command=r["command"]))
        for entity in entities:
            entity_rows.append(dict(corpus=r["corpus"], channel=r["channel"], instance_id=r["instance_id"],
                                    source_step=r["source_step"], entity=entity, lag=r["lag"],
                                    target_step=r["target_step"], present=int(entity in hits)))
    grouped = defaultdict(list)
    for r in detail:
        grouped[(r["corpus"],r["channel"],r["lag"])].append(r)
    summary=[]
    for (corpus,channel,lag),rs in sorted(grouped.items()):
        by_issue=defaultdict(list)
        for r in rs:by_issue[r["instance_id"]].append(r["hit_rate"])
        summary.append(dict(corpus=corpus,channel=channel,lag=lag,source_steps=len(rs),issues=len(by_issue),
                            mean_hit_rate=statistics.mean(r['hit_rate'] for r in rs),
                            issue_mean=statistics.mean(statistics.mean(v) for v in by_issue.values()),
                            total_reasoning_entities=sum(r['n_reasoning_entities'] for r in rs),
                            total_entities_present=sum(r['n_entities_present'] for r in rs)))
    wide=defaultdict(dict)
    for r in entity_rows:
        key=(r['corpus'],r['channel'],r['instance_id'],r['source_step'],r['entity'])
        wide[key][r['lag']]=r['present']
    wide_rows=[]
    for (corpus,channel,iid,t,entity),values in sorted(wide.items()):
        assert set(values)=={0,1,2}
        wide_rows.append(dict(corpus=corpus,channel=channel,instance_id=iid,source_step=t,
                              entity=entity,in_action_t=values[0],in_action_t1=values[1],in_action_t2=values[2]))
    OUT.mkdir(parents=True,exist_ok=True)
    csv_write('summary.csv',summary)
    csv_write('entity_presence.csv',wide_rows)
    with (OUT/'step_metrics.jsonl').open('w') as f:
        for r in detail:f.write(json.dumps(r)+'\n')
    table=['| Corpus/channel | Steps | Issues | A(t) | A(t+1) | A(t+2) |','|---|---:|---:|---:|---:|---:|']
    for corpus,channel in [('P+N','prompt'),('P+N','native'),('P-Only','prompt'),('N-Anthropic','native')]:
        rs=sorted([r for r in summary if r['corpus']==corpus and r['channel']==channel],key=lambda r:r['lag'])
        table.append(f"| {corpus}/{channel} | {rs[0]['source_steps']} | {rs[0]['issues']} | "+' | '.join(f"{r['mean_hit_rate']:.4f}" for r in rs)+' |')
    report='''# Reasoning entities directly located in action command text

For each source step t, extract E(R_t) ONCE and freeze it. For k=0,1,2, locate each entity directly in the raw command string A_(t+k). The numerator is the number of unique reasoning entities present at least once in that command; the denominator is |E(R_t)|. No entities are extracted from actions. This is neither Jaccard similarity nor action coverage. Commands/targets are separate, not cumulative.

Matching uses case-insensitive escaped literal strings with identifier boundaries (not adjacent to letters/digits/underscore). It normalizes /testbed/ and ./ in command text to match the canonical reasoning paths. A bare filename can occur inside a longer action path. Thus this measures explicit textual mentions, not semantic execution or behavioral causality. A mention inside grep, a comment or a test script counts. Repeated occurrences count once per entity. The whole compound command is the action bundle.

Reasoning extraction and eligible windows are frozen from lagged_hit_rates63, using v2. No sampling or source-step filters changed: P+N uses identical 297 source steps from 61 contributing issues; P-Only and native use independent 1,186/1,216 source steps in 63 issues. All three target commands must exist, and no actionless assistant turn is skipped. No future-only novelty filter is applied; an entity can be present at all three lags. The 63-issue universe remains completion-selected in the native run. See the source report for all sequential exclusions and cross-run confounds.

## Step-mean results

'''+ '\n'.join(table)+'''

summary.csv also gives equal-issue means and total entity denominators/hits. The main table is the arithmetic average of per-step hit rates; it is NOT the ratio of total hits to total entities.

entity_presence.csv is the requested per-entity audit: one row per source reasoning entity with in_action_t, in_action_t1, in_action_t2 (0/1). step_metrics.jsonl contains hit/absent entity lists and each actual command. metadata.json hashes the frozen source and script. No original outputs/manuscript are overwritten.

The previous lagged_hit_rates63 table intersected extracted entity sets on both sides. These new values use direct command-text lookup and replace that operational definition for this comparison. Neither textual overlap measure establishes whether reasoning drives actions or whether a channel has a planning role. No confidence intervals are recomputed in this report; prior intervals do not apply to these changed values.

Reproduce: python3 scripts/reasoning_entities_in_actions.py
'''
    (OUT/'README.md').write_text(report)
    (OUT/'metadata.json').write_text(json.dumps(dict(source=str(SOURCE.relative_to(ROOT)),
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    print('\n'.join(table))
    print('Per-entity rows:',len(wide_rows))


if __name__=='__main__':main()
