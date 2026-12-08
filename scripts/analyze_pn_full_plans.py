#!/usr/bin/env python3
"""Full P+N census with frozen intent screening and separately reviewed links.

prepare sees reasoning/current commands only. link opens the two future responses.
summarize requires explicit reviewer decisions; screening counts are not gold plans.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import bashlex

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/common63/normalized/by_corpus/P+N.jsonl'
OUT = ROOT / 'experiments/pn_full_plan_census63'
INTENT = re.compile(r"\b(?:let me|let us|let's|I(?:'ll| will| need to| should| want to| must)|we(?:'ll| will| need to| should| must)|next|then|after that|finally)\b", re.I)
ACTION = {
    'read': re.compile(r'\b(?:read|look(?:ing)? at|inspect|examine|review|understand|check|compare)\b', re.I),
    'search': re.compile(r'\b(?:search|find|locate|look for|grep)\b', re.I),
    'modify': re.compile(r'\b(?:implement|fix|modify|change|update|replace|add|remove|edit|apply)\b', re.I),
    'test_run': re.compile(r'\b(?:run|execute|test|verify|validate|reproduce)\b', re.I),
    'create': re.compile(r'\b(?:create|write|build)\b', re.I),
    'patch': re.compile(r'\b(?:create|generate|write)\b.*\bpatch\b', re.I),
    'submit': re.compile(r'\bsubmit\b', re.I),
}
TOKEN = re.compile(r'(?<![\w/])(?:/?[\w.-]+/)*[\w.-]+\.py\b|`([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)`|\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b|\b[A-Za-z_]\w*_\w+\b|\b[A-Z][a-zA-Z]*[A-Z][a-zA-Z]*\b')
STOP = set('None True False NotImplemented ValueError TypeError AttributeError ImportError RuntimeError Exception Error EOF THOUGHT'.split())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows():
    return [json.loads(s) for s in SOURCE.read_text().splitlines()]


def dump(out, name, value):
    (out/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def csvwrite(out, name, rows):
    if not rows:
        return
    with (out/name).open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def normalize(token):
    return token.removeprefix('/testbed/').removeprefix('./')


def targets(text):
    found=[]
    for m in TOKEN.finditer(text):
        token=m.group(1) or m.group()
        token=normalize(token)
        if token in STOP or len(token)<3 or token.startswith(('self.', 'np.', 'os.', 'sys.')):
            continue
        if token not in found:
            found.append(token)
    return found


def mentions(token, text):
    text=text.replace('/testbed/', '').replace('./','')
    return bool(re.search(r'(?<![\w])'+re.escape(token)+r'(?![\w])',text))


def output_mentions(token, text):
    # Screening only: class and method may be printed on separate definition
    # lines. A reviewer must check they belong to the same implementation.
    return mentions(token,text) or ('.' in token and not token.endswith('.py')
        and '/' not in token and all(mentions(part,text) for part in token.split('.')))


def outer_commands(command):
    result=[]
    if not command.strip(): return result
    # bashlex does not dequote heredoc delimiters. Substitute equal-length spaces
    # around simple quoted delimiters for parsing only; never execute commands.
    parsed_command=re.sub(r"(<<-?\s*)(['\"])([A-Za-z_]\w*)\2",
                          lambda m:m[1]+' '+m[3]+' ',command)
    try:
        roots=bashlex.parse(parsed_command)
    except (bashlex.errors.ParsingError, NotImplementedError, AttributeError):
        return []
    def walk(n):
        if n.kind=='command':
            words=[p.word for p in n.parts if p.kind=='word']
            if words:
                result.append((words,command[n.pos[0]:n.pos[1]],n))
        elif n.kind in {'list','pipeline'}:
            for p in n.parts: walk(p)
    for n in roots: walk(n)
    return result


def operations(command):
    """Broad screening only. A reviewer must certify target and actual operation."""
    ops=[]
    for words,raw,node in outer_commands(command):
        program=Path(words[0]).name
        kind=None
        if program in {'cat','head','tail','nl','sed'}:
            if program=='sed' and any(w=='-i' or w.startswith('--in-place') for w in words[1:]):
                kind='modify'
            elif any(p.kind=='redirect' and p.type in {'>','>>'} for p in node.parts):
                kind='create'
            else: kind='read'
        elif program in {'grep','rg','find','ls'}: kind='search'
        elif program=='git' and len(words)>1 and words[1]=='diff':
            kind='patch' if any(p.kind=='redirect' for p in node.parts) else 'read'
        elif program in {'python','python3','pytest','py.test'} or 'runtests' in program:
            kind='test_run'
            # Python in a recorded outer command may execute a write script.
            # This is only a candidate: no heredoc string is accepted as proof.
            if re.search(r'\.write\(|write_text\(|write_bytes\(',command):
                ops.append(dict(kind='modify', raw=raw, target_text=command,
                                note='runtime write candidate; requires source review'))
        elif program=='complete_task_and_submit_final_output': kind='submit'
        if kind:
            ops.append(dict(kind=kind,raw=raw,target_text=raw,note='outer command screen'))
    return ops


def prepare(out):
    rows=load_rows(); plans=[]; coverage=[]
    for row in rows:
        current='\n'.join(a['command'] or '' for a in row['actions'])
        current_ops=operations(current)
        for ch in ['prompt','native']:
            text=row[ch+'_reasoning'] or ''
            # Mask fenced code without moving source offsets. This is not a copy detector.
            prose=re.sub(r'```.*?```',lambda m: ' '*len(m.group()),text,flags=re.S)
            clauses=[]
            for match in re.finditer(r'[^\n]+',prose):
                line=match.group().strip()
                if not line: continue
                # Split prose sentences; keep source location and surrounding context.
                sentences=([re.match(r'.+',line)] if re.match(r'^\d+[.)]\s',line)
                           else re.finditer(r'.+?(?:[.!?](?=\s+[A-Z])|$)',line))
                for sent in sentences:
                    clause=sent.group().strip()
                    offset=match.start()+match.group().find(line)+sent.start()
                    before=prose[max(0,offset-500):offset]
                    numbered=bool(re.match(r'^\d+[.)]\s',clause))
                    intent=bool(INTENT.search(clause)) or (numbered and bool(INTENT.search(before)))
                    if not intent: continue
                    # Direct targets first; contextual targets are labelled, never silently exact.
                    direct=targets(clause)
                    context=text[max(0,offset-600):min(len(text),offset+len(clause)+250)]
                    inherited=targets(context)
                    tt=direct or inherited
                    for kind,pattern in ACTION.items():
                        if not pattern.search(clause): continue
                        if kind=='submit': tt_kind=['@task_submission']
                        elif kind=='patch': tt_kind=['@task_patch']
                        else: tt_kind=tt
                        if not tt_kind: continue
                        # Same clause can contain a roadmap of multiple action classes.
                        for target in tt_kind:
                            current_hit=any(op['kind']==kind and mentions(target,op['target_text'])
                                            for op in current_ops)
                            clauses.append(dict(
                                plan_id=f"{row['step_id']}::{ch}::{offset}::{kind}::{target}",
                                step_id=row['step_id'],instance_id=row['instance_id'],
                                step_index=row['step_index'],channel=ch,kind=kind,target=target,
                                target_basis='direct_clause' if target in direct else 'local_context',
                                quote=clause,offset=offset,context=context,
                                in_current_action=current_hit))
            plans.extend(clauses)
            coverage.append(dict(step_id=row['step_id'],instance_id=row['instance_id'],
                step_index=row['step_index'],channel=ch,words=len(text.split()),
                empty=not text.strip(),screened_intent_atoms=len(clauses)))
    # Persist a reasoning-only screen before any future-linking phase.
    dump(out,'intent_candidates.json',plans)
    csvwrite(out,'coverage.csv',coverage)
    protocol=dict(
        corpus='P+N',source=str(SOURCE.relative_to(ROOT)),source_sha256=digest(SOURCE),
        steps=len(rows),issues=len({r['instance_id'] for r in rows}),channels=2,
        horizon=[1,2],retain_empty_prompt=True,retain_actionless_steps=True,
        end_of_run='Require two later assistant responses for primary rate; retain censored rows separately',
        extraction='Deterministic high-recall intent/action/target screening, not semantic plan gold',
        target_resolution='Lexical identifiers/paths in clause or nearby source text; reviewer must resolve meaning',
        current_exclusion='Automatic screen suppresses same action+target in current command; reviewer handles remaining timing',
        primary_unit='Response pair with at least one reviewer-confirmed native-only specific future action',
        exact_algorithm_fidelity='Not claimed; action and target only',
        review='Retrospective single Codex reviewer; future visible in link adjudication; no independent blinding',
        counts_are_lower_bounds='Reviewed positives establish observed cases, not complete semantic prevalence or recall',
        action_patterns={k:v.pattern for k,v in ACTION.items()},intent_pattern=INTENT.pattern,
        inherited_50='Prior sample labels not used in extraction or ownership; compared after whole-corpus review',
        script_sha256=digest(Path(__file__)))
    dump(out,'protocol.json',protocol)
    print(json.dumps(dict(stage='prepare',steps=len(rows),intent_atoms=len(plans),
                         by_channel=dict(Counter(p['channel'] for p in plans))),indent=2))


def link(out):
    protocol=json.loads((out/'protocol.json').read_text())
    assert digest(SOURCE)==protocol['source_sha256']
    rows=load_rows(); index={(r['instance_id'],r['step_index']):r for r in rows}
    plans=json.loads((out/'intent_candidates.json').read_text())
    links=[]; seen=set()
    for p in plans:
        iid,t=p['instance_id'],p['step_index']
        if (iid,t+2) not in index or p['in_current_action']: continue
        for lag in [1,2]:
            future=index[iid,t+lag]
            for ai,action in enumerate(future['actions']):
                command=action['command'] or ''
                obs=action['observations']
                output='\n'.join(o['content'] for o in obs)
                for op in operations(command):
                    if p['kind']!=op['kind']: continue
                    # A read's output may expose a planned symbol. Only a reviewer
                    # can decide whether that symbol was actually investigated.
                    match_text=op['target_text']+ ('\n'+output if p['kind']=='read' else '')
                    if not p['target'].startswith('@task_') and not (
                            mentions(p['target'],op['target_text']) or
                            (p['kind']=='read' and output_mentions(p['target'],output))):
                        continue
                    key=(p['plan_id'],lag,ai)
                    if key in seen: continue
                    seen.add(key)
                    links.append(dict(**p,lag=lag,action_index=ai,
                        future_step_id=future['step_id'],tool_call_id=action['tool_call_id'],
                        command=command,observations=obs,operation_note=op['note'],
                        paired_prompt=index[iid,t]['prompt_reasoning'] or '',
                        native=index[iid,t]['native_reasoning'] or '',
                        current_commands=[a['command'] for a in index[iid,t]['actions']]))
    dump(out,'linked_candidates.json',links)
    # One review packet per source response, not per duplicated lexical target.
    groups=defaultdict(list)
    for r in links: groups[r['step_id']].append(r)
    packets=[]
    for sid,rr in sorted(groups.items()):
        first=rr[0];iid,t=first['instance_id'],first['step_index']
        packets.append(dict(step_id=sid,instance_id=iid,step_index=t,
            prompt=first['paired_prompt'],native=first['native'],current=index[iid,t],
            future=[index[iid,t+1],index[iid,t+2]],
            candidate_plan_ids=sorted({r['plan_id'] for r in rr}),
            candidate_clauses=[dict(channel=p['channel'],kind=p['kind'],target=p['target'],
                                    quote=p['quote'],lag=p['lag'],action_index=p['action_index'])
                               for p in rr]))
    dump(out,'linked_review_packets.json',packets)
    dump(out,'link_metadata.json',dict(
        intent_candidates_sha256=digest(out/'intent_candidates.json'),
        source_sha256=digest(SOURCE),linked_atoms=len(links),linked_response_pairs=len(packets),
        full_window_responses=sum((r['instance_id'],r['step_index']+2) in index for r in rows),
        censored_responses=sum((r['instance_id'],r['step_index']+2) not in index for r in rows)))
    print(json.dumps(dict(stage='link',linked_atoms=len(links),linked_pairs=len(packets),
                         by_channel=dict(Counter(p['channel'] for p in links))),indent=2))


def summarize(out):
    rows=load_rows();index={(r['instance_id'],r['step_index']):r for r in rows}
    annotations=json.loads((out/'review_annotations.json').read_text())
    packets=json.loads((out/'linked_review_packets.json').read_text())
    assert {r['step_id'] for r in packets}=={
        r['step_id'] for r in annotations['reviewed_packets']}
    assert len({r['step_id'] for r in annotations['reviewed_packets']})==len(packets)
    events=annotations['events'];evidence=[];issue_cache={};input_hashes={}
    def read_snapshot(relative):
        path=ROOT/'data/common63'/relative
        input_hashes['data/common63/'+relative]=digest(path)
        return json.loads(path.read_text())
    # Every normalized response is checked, including terminal/empty/actionless ones.
    trajectories={}
    for r in rows:
        iid=r['instance_id']
        if iid not in trajectories:
            trajectories[iid]=read_snapshot(r['source']['trajectory'])
        parsed=trajectories[iid]['steps'][r['source_step_index']]
        msg=read_snapshot(r['source']['raw_response'])['choices'][0]['message']
        assert r['native_reasoning']==msg.get('reasoning')
        assert r['prompt_reasoning']==(parsed['thought'].get('prompt_induced') or '')
        calls=msg.get('tool_calls') or []
        assert len(calls)==len(r['actions'])
        for a,c in zip(r['actions'],calls):
            arguments=c['function']['arguments']
            arguments=json.loads(arguments) if isinstance(arguments,str) else arguments
            assert a['tool_call_id']==c['id'] and a['command']==arguments.get('command')
            for observation in a['observations']:
                original=parsed['next_observation']
                assert observation['tool_call_id']==original.get('tool_call_id')
                assert observation['return_code']==original.get('return_code')
                assert observation['content']==(original.get('raw_content') or original.get('output') or '')
        if r['step_index']==0:
            request=read_snapshot(r['source']['raw_request'])
            user=next(m['content'] for m in request['messages'] if m['role']=='user')
            text=user if isinstance(user,str) else '\n'.join(b.get('text','') for b in user)
            found=re.search(r'<pr_description>(.*?)</pr_description>',text,re.S)
            assert found,iid
            issue_cache[iid]=found[1]
    manifest_path=ROOT/'data/common63/manifest.csv'
    manifest={ 'data/common63/'+r['snapshot_path']:r['sha256']
               for r in csv.DictReader(manifest_path.open()) }
    assert all(manifest[path]==sha for path,sha in input_hashes.items())
    for number,e in enumerate(events,1):
        iid,t=e['instance_id'],e['step_index'];r=index[iid,t]
        assert r['step_id']==e['step_id']
        assert e['lag'] in [1,2] and (iid,t+2) in index
        quotes={}
        for ch in ['native','prompt']:
            quote=e[ch+'_quote'];text=r[ch+'_reasoning'] or ''
            if quote:
                assert quote in text,(iid,t,ch,quote)
                start=text.index(quote)
                quotes[ch]=dict(quote=quote,offset=start,
                    context=text[max(0,start-350):min(len(text),start+len(quote)+350)])
        expected='both' if len(quotes)==2 else next(iter(quotes))+'_only'
        assert expected==e['ownership']
        f=index[iid,t+e['lag']];action=f['actions'][e['action_index']]
        assert any(o['return_code']==0 for o in action['observations'])
        command=action['command'];output='\n'.join(o['content'] for o in action['observations'])
        assert any(mentions(alias,command+'\n'+output) for alias in e['aliases']),e
        ops=operations(command)
        assert (any(op['kind']==e['category'] for op in ops) or
                (e['category']=='modify' and '.writelines(' in command)),(e['target'],ops)
        if e['category']=='modify':
            # Receipts certify the write operation, not semantic edit correctness.
            assert re.search(r'sed\s+-i\b|\.write\(|\.writelines\(|write_text\(',command)
            assert ('sed -i' in command or re.search(r'\npython\d*\s',command)),e['target']
        if e['category']=='patch':
            assert re.search(r'git\s+diff[^\n]*>\s*(?:/\S*/)?patch\.txt',command)
        # Archival provenance is reported as literal surface evidence only.
        sources=[('issue',-1,issue_cache[iid],None)]
        for pt in range(t):
            prior=index[iid,pt]
            for a in prior['actions']:
                for obs in a['observations']:
                    sources.append(('prior_tool_output',pt,obs['content'],a['tool_call_id']))
        provenance=[]
        for origin,pt,text,callid in sources:
            hit=next((re.search(r'(?<!\w)'+re.escape(alias)+r'(?!\w)',text)
                      for alias in e['aliases'] if mentions(alias,text)),None)
            if hit:
                provenance.append(dict(origin=origin,step_index=pt,tool_call_id=callid,
                    excerpt=text[max(0,hit.start()-100):hit.end()+180]))
        evidence.append(dict(**e,event_id=f'full-plan-{number:03d}',
            quotes=quotes,prompt=r['prompt_reasoning'],native=r['native_reasoning'],
            current_actions=r['actions'],future_step_id=f['step_id'],
            future_tool_call_id=action['tool_call_id'],future_command=command,
            observations=action['observations'],source=r['source'],future_source=f['source'],
            provenance=provenance,
            issue_or_prior_tool_surface_match=bool(provenance)))
    full=[r for r in rows if (r['instance_id'],r['step_index']+2) in index]
    paired=[r for r in full if (r['prompt_reasoning'] or '').strip()
            and (r['native_reasoning'] or '').strip()]
    def count_outcomes(scope,eligible):
        ids={r['step_id'] for r in eligible}
        ee=[e for e in evidence if e['step_id'] in ids and
            (scope=='all' or e['scope']==scope)]
        result={}
        for ownership in ['native_only','prompt_only','both']:
            rr=[e for e in ee if e['ownership']==ownership]
            responses={e['step_id'] for e in rr}
            result[ownership]=dict(confirmed_links=len(rr),response_pairs=len(responses),
                observed_lower_bound_fraction=len(responses)/len(ids),
                unique_tool_calls=len({e['future_tool_call_id'] for e in rr}),
                issues=len({e['instance_id'] for e in rr}),
                categories=dict(Counter(e['category'] for e in rr)),
                with_issue_or_prior_tool_surface_match=sum(e['issue_or_prior_tool_surface_match'] for e in rr))
        return dict(denominator=len(ids),ownership=result,
                    union_confirmed_response_pairs=len({e['step_id'] for e in ee}),
                    unique_tool_calls=len({e['future_tool_call_id'] for e in ee}))
    old=json.loads((ROOT/'experiments/unseen_exploration_review50/reasoning_packet.json').read_text())
    old_ids={(r['instance_id'],r['step_index']) for r in old if r['source_group']=='P+N'}
    summary=dict(
        analysis='Full P+N candidate census plus retrospective semantic link audit; confirmed-case lower bounds',
        corpus=dict(issues=len(trajectories),response_pairs=len(rows),reasoning_slots=2*len(rows),
                    empty_prompt_responses=sum(not (r['prompt_reasoning'] or '').strip() for r in rows),
                    actionless_responses=sum(not r['actions'] for r in rows),
                    full_two_response_windows=len(full),censored_response_pairs=len(rows)-len(full),
                    paired_nonempty_full_windows=len(paired)),
        source_verification=dict(raw_response_steps_checked=len(rows),snapshot_hashes_checked=len(input_hashes),mismatches=0),
        screening=dict(candidate_response_pairs=len(packets),
            all_candidates_reviewed=True,semantic_extraction_recall='unknown',
            candidates_are_not_plan_counts=True),
        primary_code_actions=count_outcomes('code_action',full),
        paired_nonempty_code_actions=count_outcomes('code_action',paired),
        supplementary_patch_creation=count_outcomes('artifact',full),
        combined_actions=count_outcomes('all',full),
        beyond_previous_50_code_actions=count_outcomes('code_action',[
            r for r in full if (r['instance_id'],r['step_index']) not in old_ids]),
        lengths=dict(prompt_mean_words=sum(len((r['prompt_reasoning'] or '').split()) for r in full)/len(full),
                     native_mean_words=sum(len((r['native_reasoning'] or '').split()) for r in full)/len(full)),
        limits=[
            'All 1,364 responses were screened; not every full reasoning received independent manual semantic annotation.',
            'Reported fractions are conservative confirmed-case lower bounds under one reviewer, not prevalence estimates.',
            'Unlinked/uncertain/censored cases are not negative gold labels; full plan realization rates are unavailable.',
            'Native-only requires no explicit semantically equivalent action-target plan in prompt; shared/generic goals may overlap.',
            'Candidate identifiers and nearby-context inheritance have unknown recall; candidate atom counts are not meaningful entity/plan counts.',
            'Review is retrospective and source/channel visible. No independent human validation or prospective holdout.',
            'Regex candidate logic was corrected during development for quoted heredocs, numbered roadmaps and qualified symbol output.',
            'Counts are not adjusted for reasoning length, number of plans, prior actions, or issue-stage selection.',
            'No superiority in prediction, causal exploration effect, mental-process faithfulness, or semantic elaboration effect is established.',
            'Several windows may anticipate the same tool action; unique tool-call counts separately expose overlap.',
            'Literal archival provenance indicates observed spellings, not knowledge novelty or proof of investigation.',
            'Patch-file generation is separate from source-code exploration and actual submission.',
            'A write receipt supports execution of the edit operation; exact proposed implementation and correctness are not claimed.'
        ])
    csv_rows=[]
    for r in rows:
        ee=[e for e in evidence if e['step_id']==r['step_id']]
        csv_rows.append(dict(step_id=r['step_id'],instance_id=r['instance_id'],step_index=r['step_index'],
            full_future_window=(r['instance_id'],r['step_index']+2) in index,
            prompt_empty=not bool((r['prompt_reasoning'] or '').strip()),
            actionless=not bool(r['actions']),in_previous_50=(r['instance_id'],r['step_index']) in old_ids,
            prompt_words=len((r['prompt_reasoning'] or '').split()),
            native_words=len((r['native_reasoning'] or '').split()),
            linked_candidate=r['step_id'] in {p['step_id'] for p in packets},
            confirmed_native_only_code=sum(e['ownership']=='native_only' and e['scope']=='code_action' for e in ee),
            confirmed_prompt_only_code=sum(e['ownership']=='prompt_only' and e['scope']=='code_action' for e in ee),
            confirmed_shared_code=sum(e['ownership']=='both' and e['scope']=='code_action' for e in ee),
            confirmed_native_only_patch=sum(e['ownership']=='native_only' and e['scope']=='artifact' for e in ee),
            remaining_status='not_a_negative_gold_label'))
    dump(out,'summary.json',summary);dump(out,'confirmed_evidence.json',evidence)
    csvwrite(out,'all_response_metrics.csv',csv_rows)
    csvwrite(out,'confirmed_evidence.csv',[{k:json.dumps(v,ensure_ascii=False)
        if isinstance(v,(dict,list)) else v for k,v in e.items()} for e in evidence])
    dump(out,'audit_metadata.json',dict(
        source_sha256=digest(SOURCE),script_sha256=digest(Path(__file__)),
        input_sha256={name:digest(out/name) for name in ['protocol.json','intent_candidates.json',
            'linked_candidates.json','linked_review_packets.json','review_annotations.json',
            'review_basis_packets.json','review_delta_packets.json']},
        snapshot_input_sha256=input_hashes,manifest_sha256=digest(manifest_path),
        review_criteria=annotations['criteria'],review_limitations=annotations['limitations']))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','link','summarize'])
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    globals()[args.stage](args.output)


if __name__=='__main__': main()
