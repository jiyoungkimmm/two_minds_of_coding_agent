#!/usr/bin/env python3
"""Normalize only the frozen common63 snapshot into one assistant-step schema."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CORPORA=['P-Only','N-Silent','P+N','N-Anthropic']
SCHEMA_VERSION='common63-step-v2'


def text(content):
    if content is None:return ''
    if isinstance(content,str):return content
    if isinstance(content,list):
        return '\n'.join(b.get('text','') for b in content if isinstance(b,dict) and b.get('type')=='text')
    raise TypeError(f'Unexpected visible-content type: {type(content).__name__}')


def strip_prompt(content):
    content=re.sub(r'```(?:bash|sh|shell)\s*\n.*?```','',content,flags=re.S|re.I)
    return re.sub(r'^\s*THOUGHT\s*:\s*','',content,flags=re.I).strip()


def return_code(content):
    m=re.search(r'(?:<returncode>|Exit code:\s*)(-?\d+)',content)
    return int(m.group(1)) if m else None


def action(call_id,name,args,raw_args=None):
    error=None
    if isinstance(args,str):
        raw_args=args
        try:args=json.loads(args)
        except json.JSONDecodeError as exc:
            error=str(exc);args=None
    return dict(tool_call_id=call_id,name=name,arguments=args,arguments_raw=raw_args,
                arguments_parse_error=error,command=args.get('command') if isinstance(args,dict) else None,
                observations=[],observation_status='not_recorded',observation_mapping=None)


def official_actions(message):
    result=[]
    for tc in message.get('tool_calls') or []:
        function=tc.get('function')
        if isinstance(function,dict):name=function.get('name');args=function.get('arguments',tc.get('arguments'))
        else:name=function;args=tc.get('arguments')
        result.append(action(tc.get('id'),name,args))
    return result


def bind_observations(actions,observations):
    remaining=[]
    for obs in observations:
        matches=[a for a in actions if a['tool_call_id'] is not None and a['tool_call_id']==obs['tool_call_id']]
        basis='tool_call_id'
        if not matches and len(actions)==len(observations)==1 and (actions[0]['tool_call_id'] is None or obs['tool_call_id'] is None):
            matches=actions;basis='single_call_single_result_without_full_ids'
        if len(matches)==1:
            matches[0]['observations'].append(obs);matches[0]['observation_status']='recorded'
            matches[0]['observation_mapping']=basis
        else:remaining.append(obs)
    return remaining


def make_row(corpus,iid,index,source_index,message_index,prompt,native,visible,actions,observations,source,extraction,candidates=None,usage=None,finish=None):
    unmatched=bind_observations(actions,observations)
    visible_reasoning=prompt if corpus!='N-Silent' else None
    unattributed_reasoning=prompt if corpus=='N-Silent' else None
    prompt_induced=prompt if corpus in ['P-Only','P+N'] else None
    return dict(schema_version=SCHEMA_VERSION,step_id=f'{corpus}::{iid}::{index:04d}',corpus=corpus,instance_id=iid,
                step_index=index,source_step_index=source_index,message_index=message_index,
                prompt_reasoning=prompt_induced,native_reasoning=native,visible_reasoning=visible_reasoning,
                unattributed_reasoning=unattributed_reasoning,assistant_text=visible,
                channel_status=dict(prompt='not_attributed' if prompt_induced is None else 'observed_nonempty' if prompt_induced.strip() else 'observed_empty',
                                    native='not_recorded' if native is None else 'observed_nonempty' if native.strip() else 'observed_empty'),
                actions=actions,action_count=len(actions),
                action_text_candidates=candidates or [],unmatched_tool_results=unmatched,
                finish_reason=finish,usage=usage,source=source,extraction=extraction)


def normalize_messages(corpus,iid,path,root):
    data=json.loads(path.read_text());messages=data['messages']
    if isinstance(messages,str):messages=json.loads(messages)
    rows=[]
    for mi,m in enumerate(messages):
        if m.get('role')!='assistant':continue
        observations=[]
        for oi,following in enumerate(messages[mi+1:],mi+1):
            if following.get('role')=='assistant':break
            if following.get('role')=='tool':
                value=text(following.get('content'))
                observations.append(dict(tool_call_id=following.get('tool_call_id'),return_code=return_code(value),
                                         content=value,source_pointer=f'/messages/{oi}'))
        visible=text(m.get('content'));candidates=[]
        if corpus=='N-Anthropic':
            blocks=m['content'];assert isinstance(blocks,list)
            native='\n'.join(b.get('thinking','') for b in blocks if b.get('type')=='thinking')
            prompt=visible.strip()
            acts=[action(b.get('id'),b.get('name'),b.get('input')) for b in blocks if b.get('type')=='tool_use']
            extraction=dict(prompt='not attributed as prompt-induced',visible='visible text blocks, whitespace trim only',native='thinking blocks; newline concatenation',actions='content tool_use blocks')
            response=(m.get('extra') or {}).get('response') or {}
            usage=response.get('usage');finish=response.get('stop_reason')
        else:
            native=None;prompt=strip_prompt(visible);acts=official_actions(m)
            # A shell block is retained as a candidate, never assumed executed.
            candidates=[dict(kind='shell_fence',command=c) for c in re.findall(r'```(?:bash|sh|shell)\s*\n(.*?)```',visible,re.S|re.I)]
            extraction=dict(prompt='remove leading THOUGHT label and shell fences; trim',native='not recorded by official export',actions='structured tool_calls; no promotion of textual shell candidates')
            if corpus=='N-Silent':
                extraction['prompt']='not attributed as prompt-induced'
                extraction['unattributed']='recorded assistant content, leading THOUGHT label/shell fences removed; channel unknown'
            usage=None;finish=None
        rows.append(make_row(corpus,iid,len(rows),len(rows),mi,prompt,native,visible,acts,observations,
                    dict(trajectory=str(path.relative_to(root)),assistant_pointer=f'/messages/{mi}'),extraction,candidates,usage,finish))
    return rows


def normalize_pn(iid,root,step_paths):
    path=root/f'instances/{iid}/P+N/trajectory.parsed.json';parsed=json.loads(path.read_text());rows=[]
    for si,s in enumerate(parsed['steps']):
        links=step_paths[(iid,s['index'])];raw_path=root/links['snapshot_response'];raw=json.loads(raw_path.read_text())
        choices=raw.get('choices') or [];assert choices,(iid,s['index'])
        msg=choices[0]['message'];visible=text(msg.get('content'));native=msg.get('reasoning')
        assert native is None or isinstance(native,str),(iid,s['index'])
        acts=[]
        for tc in msg.get('tool_calls') or []:
            fn=tc.get('function') or {}
            acts.append(action(tc.get('id'),fn.get('name'),fn.get('arguments'),fn.get('arguments') if isinstance(fn.get('arguments'),str) else None))
        obs=s.get('next_observation') or {};observations=[]
        if obs.get('kind')=='tool_result':
            observations.append(dict(tool_call_id=obs.get('tool_call_id'),return_code=obs.get('return_code'),
                content=obs.get('raw_content') or obs.get('output') or '',source_pointer=f'/steps/{si}/next_observation'))
        candidates=[dict(kind='parsed_visible_xml',command=a.get('command'),raw=a) for a in s.get('prompt_xml_actions') or []]
        rows.append(make_row('P+N',iid,len(rows),s['index'],s.get('message_index'),s['thought'].get('prompt_induced') or '',
            native,visible,acts,observations,
            dict(trajectory=str(path.relative_to(root)),assistant_pointer=f'/steps/{si}',
                 raw_response=links['snapshot_response'],raw_request=links['snapshot_request'],raw_assistant_pointer='/choices/0/message'),
            dict(prompt='existing parsed thought.prompt_induced; source extraction preserved, not reinterpreted',
                 native='raw response message.reasoning',actions='ALL raw response message.tool_calls',
                 observations='existing parsed next_observation; may be incomplete for multiple tool calls'),
            candidates,raw.get('usage'),choices[0].get('finish_reason')))
    return rows


def main():
    import csv
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,default=ROOT/'data/common63')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--refresh-generated',action='store_true',help='Refresh files in an existing output generated by this normalizer; never modifies source snapshots.')
    args=parser.parse_args();root=args.input.resolve();out=args.output.resolve() if args.output else root/'normalized'
    if out.exists():
        assert args.refresh_generated and (out/'summary.json').exists(),f'Existing output is preserved; choose a new --output: {out}'
        assert json.loads((out/'summary.json').read_text()).get('schema_version','').startswith('common63-step-')
    ids=json.loads((root/'instance_ids.json').read_text());assert len(ids)==len(set(ids))==63
    manifest=list(csv.DictReader((root/'manifest.csv').open()))
    for r in manifest:
        assert hashlib.sha256((root/r['snapshot_path']).read_bytes()).hexdigest()==r['sha256'],r['snapshot_path']
    step_paths={(r['instance_id'],int(r['step_index'])):r for r in csv.DictReader((root/'PN_step_index.csv').open())}
    all_rows=[];counts=defaultdict(Counter);per_issue=[]
    for corpus in CORPORA:
        for iid in sorted(ids):
            if corpus=='P+N':rows=normalize_pn(iid,root,step_paths)
            else:
                name='N-Anthropic.traj.json' if corpus=='N-Anthropic' else corpus+'.json'
                rows=normalize_messages(corpus,iid,root/'instances'/iid/name,root)
            assert [r['step_index'] for r in rows]==list(range(len(rows)))
            all_rows.extend(rows)
            per_issue.append(dict(corpus=corpus,instance_id=iid,assistant_steps=len(rows),actions=sum(r['action_count'] for r in rows)))
            for r in rows:
                counts[corpus].update(assistant_steps=1,actions=r['action_count'],actionless_steps=int(not r['actions']),
                    multi_action_steps=int(r['action_count']>1),empty_prompt_steps=int(r['prompt_reasoning'] is not None and not r['prompt_reasoning'].strip()),
                    prompt_not_attributed_steps=int(r['prompt_reasoning'] is None),
                    unattributed_text_steps=int(bool(r['unattributed_reasoning'])),
                    native_not_recorded_steps=int(r['native_reasoning'] is None),
                    native_nonempty_steps=int(bool(r['native_reasoning'] and r['native_reasoning'].strip())),
                    actions_without_observation=sum(a['observation_status']=='not_recorded' for a in r['actions']),
                    argument_parse_errors=sum(a['arguments_parse_error'] is not None for a in r['actions']))
    expected={'P-Only':3038,'N-Silent':2673,'P+N':1364,'N-Anthropic':2794}
    assert {c:v['assistant_steps'] for c,v in counts.items()}==expected
    assert len({r['step_id'] for r in all_rows})==len(all_rows)==9869
    out.mkdir(parents=True,exist_ok=True)
    def write(path,rows):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w') as f:
            for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    write(out/'steps.jsonl',all_rows)
    for corpus in CORPORA:write(out/'by_corpus'/f'{corpus}.jsonl',[r for r in all_rows if r['corpus']==corpus])
    grouped=defaultdict(list)
    for r in all_rows:grouped[(r['instance_id'],r['corpus'])].append(r)
    for (iid,corpus),rows in grouped.items():write(out/'by_issue'/iid/f'{corpus}.jsonl',rows)
    metadata=dict(schema_version=SCHEMA_VERSION,total_assistant_steps=len(all_rows),issues=63,
        counts={c:dict(v) for c,v in counts.items()},per_issue=per_issue,
        snapshot_manifest_sha256=hashlib.sha256((root/'manifest.csv').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(metadata,indent=2)+'\n')
    example=[]
    for corpus in CORPORA:example.append(next(r for r in all_rows if r['corpus']==corpus))
    (out/'examples.json').write_text(json.dumps(example,indent=2,ensure_ascii=False)+'\n')
    lines=['# Common 63: uniform reasoning/action steps','',
      'One JSONL row = one assistant step. All 9,869 assistant steps are retained, including empty reasoning, actionless responses, errors and terminal responses. No entity/plan/outcome filter. Indices are zero-based within each corpus/issue, not aligned across separate runs. Source snapshots remain byte-identical.','',
      '## Files','', '- steps.jsonl: all four corpora in one schema.','- by_corpus/<corpus>.jsonl: one file per corpus.','- by_issue/<issue>/<corpus>.jsonl: four files for each of the 63 issues.','- examples.json: first normalized row from each corpus, full fields.','- summary.json: corpus and issue counts, missingness and input/script hashes.','',
      '## Fields','',
      '| Field | Meaning |','|---|---|',
      '| step_id / corpus / instance_id | Stable unique key and run/issue identity |',
      '| step_index | Zero-based assistant-call sequence in this run/issue |',
      '| source_step_index / message_index | Original parsed step and/or source message index |',
      '| prompt_reasoning | Prompt-induced text in P-Only/P+N; null where attribution is not established |',
      '| native_reasoning | Captured model-native reasoning; null when unavailable, empty string when captured empty |',
      '| visible_reasoning | Cleaned visible text when visibility is established; not automatically prompt-induced |',
      '| unattributed_reasoning | N-Silent assistant text whose native/visible channel attribution cannot be established from this export |',
      '| assistant_text | Original recorded assistant content text, before cleanup; for N-Silent this does not certify user-facing visibility |',
      '| channel_status | Observed nonempty/empty versus not recorded |',
      '| actions | ALL structured tool calls in this step, in recorded order |',
      '| action_text_candidates | Textual shell/XML commands, NOT assumed executed |',
      '| unmatched_tool_results | Tool observations not safely associated with one action |',
      '| source / extraction | Paths relative to data/common63 and exact extraction provenance |','',
      'Each action contains tool_call_id, name, parsed arguments, arguments_raw where available, command, argument parse error, observations, observation status and mapping basis. Observations contain return_code (null if unavailable), original tool content and source pointer. A recorded tool call or missing result is NOT proof of execution success.','',
      '## Channel extraction','',
      '- P-Only: official assistant content with only leading THOUGHT label and shell fences removed supplies prompt_reasoning. Original content remains in assistant_text.','- N-Silent: nonempty official assistant text exists, but the export has no independent thinking/native field or channel metadata. Preserve it as unattributed_reasoning and assistant_text; do not silently relabel it prompt-induced/native or claim reasoning absence. Both prompt_reasoning and native_reasoning are null for attribution purposes.','- N-Anthropic: thinking blocks form native_reasoning; text blocks form visible_reasoning. prompt_reasoning is null because visible text is not automatically evidence of a prompt-induced THOUGHT instruction. Tool_use content blocks supply actions.','- P+N: prompt_reasoning uses the existing cleaned parsed thought.prompt_induced, with this fact explicitly marked. Native reasoning and ALL tool calls come directly from copied raw responses. Raw request/response paths and parsed-step pointers allow reparsing. assistant_text retains the full visible text, including material removed by the earlier parser.','',
      'Structured calls are never deduplicated to one command. Shell fences/XML without a structured call remain candidates only. Tool results map by call ID; single-call/single-result fallback is allowed only when IDs are incomplete and documented. P+N parsed next_observation often captures only one result for a multi-call step, so other calls remain not_recorded rather than inheriting that result. Terminal submissions may have no shell result.','',
      '## Counts','', '| Corpus | Issues | Steps | Tool calls | Multi-call steps | Actionless steps |','|---|---:|---:|---:|---:|---:|']
    for corpus in CORPORA:
        c=counts[corpus];lines.append(f"| {corpus} | 63 | {c['assistant_steps']} | {c['actions']} | {c['multi_action_steps']} | {c['actionless_steps']} |")
    lines+=['', 'Recreate: python3 scripts/normalize_common63_steps.py --output /absolute/new/output. Refresh this normalizer\'s generated output explicitly with --refresh-generated. Only the independent data/common63 snapshot is read, not earlier analysis/annotation artifacts. All 2,980 snapshot input hashes are verified before normalization. This is normalization, not validation of reasoning truth or parser semantics.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(output=str(out),total_steps=len(all_rows),counts=metadata['counts']),indent=2))


if __name__=='__main__':main()
