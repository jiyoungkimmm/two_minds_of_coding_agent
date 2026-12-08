#!/usr/bin/env python3
"""Copy the fixed common-63 source corpus into an independent local directory."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'data/common63')
    args=parser.parse_args();out=args.output.resolve()
    assert not out.exists(),f'Destination already exists; choose a new --output to preserve the snapshot: {out}'
    audit=ROOT/'experiments/paper_sample_audit/sample_counts.json'
    ids=json.loads(audit.read_text())['overlap_instance_ids']
    assert len(ids)==len(set(ids))==63
    ids=sorted(ids)
    out.mkdir(parents=True)
    manifest=[];index=[];pn_steps=[]

    def copy(source,relative,corpus,iid,kind):
        destination=out/relative;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,destination)
        source_hash=digest(source);assert digest(destination)==source_hash
        manifest.append(dict(instance_id=iid,corpus=corpus,kind=kind,source_path=str(source.relative_to(ROOT)),
                             snapshot_path=str(relative),bytes=destination.stat().st_size,sha256=source_hash))
        return destination

    for iid in ids:
        base=Path('instances')/iid
        row={'instance_id':iid}
        for corpus,folder in [('P-Only','run_a_no_thinking'),('N-Silent','run_b_extended_thinking')]:
            files=list((ROOT/'output/docent_exports'/folder/iid).glob('*.json'));assert len(files)==1
            data=json.loads(files[0].read_text());messages=data['messages']
            if isinstance(messages,str):messages=json.loads(messages)
            copy(files[0],base/(corpus+'.json'),corpus,iid,'official_export')
            row[corpus+'_assistant_steps']=sum(m.get('role')=='assistant' for m in messages)
            row[corpus+'_exit_status']=data.get('exit_status')
            row[corpus+'_resolved']=data.get('resolved')
        source=ROOT/f'output/claude_native_verified_100/{iid}/{iid}.traj.json'
        data=json.loads(source.read_text());assert data['info']['exit_status']=='Submitted'
        copy(source,base/'N-Anthropic.traj.json','N-Anthropic',iid,'native_trajectory')
        row['N-Anthropic_assistant_steps']=sum(m.get('role')=='assistant' for m in data['messages'])
        row['N-Anthropic_exit_status']=data['info']['exit_status']
        source=ROOT/f'output/openrouter_toolcall_flatten_verified_full/{iid}/{iid}.traj.parsed.json'
        data=json.loads(source.read_text())
        copy(source,base/'P+N'/'trajectory.parsed.json','P+N',iid,'parsed_trajectory')
        row['P+N_assistant_steps']=len(data['steps'])
        for s in data['steps']:
            paths={}
            for key,folder in [('raw_request_path','raw_requests'),('raw_response_path','raw_responses')]:
                raw=Path(s[key]);raw=raw if raw.is_absolute() else ROOT/raw
                relative=base/'P+N'/folder/raw.name
                copy(raw,relative,'P+N',iid,folder)
                paths[key]=str(relative)
            pn_steps.append(dict(instance_id=iid,step_index=s['index'],
                                 snapshot_request=paths['raw_request_path'],snapshot_response=paths['raw_response_path'],
                                 captured_actions=len(s.get('actions') or [])))
        index.append(row)
    (out/'instance_ids.json').write_text(json.dumps(ids,indent=2)+'\n')
    (out/'instance_ids.txt').write_text('\n'.join(ids)+'\n')
    for filename,rows in [('manifest.csv',manifest),('instance_index.csv',index),('PN_step_index.csv',pn_steps)]:
        with (out/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    totals={c:sum(int(r[c+'_assistant_steps']) for r in index) for c in ['P-Only','N-Silent','P+N','N-Anthropic']}
    selection=dict(issue_count=63,instance_ids=ids,
        selection='Existing frozen overlap: OpenRouter 98 instances with steps intersected with N-Anthropic Submitted 88 instances. Official exports joined by these same IDs.',
        audit_source=str(audit.relative_to(ROOT)),audit_sha256=digest(audit),
        assistant_steps=totals,copied_files=len(manifest),copied_bytes=sum(r['bytes'] for r in manifest),
        script_sha256=digest(Path(__file__)))
    (out/'dataset_info.json').write_text(json.dumps(selection,indent=2)+'\n')
    lines=['# Common 63-issue source dataset','',
        'A byte-preserving local snapshot of the fixed common 63 issues. No entity, planning, hit-rate, length or manual-review filters are applied. Prior analysis outputs and reviewer labels are not included. Original source files remain unchanged.','',
        '## Selection','',selection['selection'],'',
        'Submitted means agent submission/termination, NOT benchmark success. The selected native completion status induces selection bias. Official P-Only and N-Silent have different system prompts/settings; these are not an isolated thinking ON/OFF intervention. Same issue IDs do not imply paired step indices or identical execution histories.','',
        '## Contents','',
        'Each instances/<issue_id>/ directory contains:','',
        '- P-Only.json: official Docent export, including metadata and actual messages.','- N-Silent.json: official Docent export for the same issue.','- N-Anthropic.traj.json: full author-collected native trajectory, including thinking/text/tool messages and configuration. Native auxiliary raw-request/response directories are not copied; the captured complete trajectory is retained.','- P+N/trajectory.parsed.json: existing parsed trajectory; this is a DERIVED representation, not the raw API response.','- P+N/raw_requests/ and raw_responses/: all original API request/response JSON files referenced by the copied parsed steps, enabling reparsing.','',
        'The copied JSON is intentionally not rewritten. Embedded old source paths remain historical metadata. Use manifest.csv and PN_step_index.csv to resolve the new local paths. P+N parsed next_observation may capture only one result for a multi-tool-call step; missing per-command execution evidence must not be assumed successful. The full recorded requests/responses are preserved for further inspection.','',
        '## Inventory','', '| Corpus | Issues | Assistant steps |','|---|---:|---:|']
    for c,n in totals.items():lines.append(f'| {c} | 63 | {n:,} |')
    lines+=['',
        '- instance_ids.json / instance_ids.txt: exact fixed issue list.','- instance_index.csv: one row per issue, source step counts and available termination/resolution metadata.','- PN_step_index.csv: direct snapshot request/response paths for each P+N assistant step; all tool calls remain in source response.','- manifest.csv: one row per copied file, original source, snapshot path, byte size and SHA-256; every copy was verified.','- dataset_info.json: selection rule, totals and audit/script hashes.','',
        'This is a local working dataset, not an anonymized public release: raw prompts, trajectories and configurations are retained. No sharing/publishing or analysis was performed during export.','',
        'Recreate into a NEW directory: python3 scripts/export_common63_dataset.py --output /absolute/new/path. Existing snapshots are never overwritten.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    assert len(index)==63 and len(pn_steps)==1364
    assert totals['P-Only']==3038 and totals['N-Anthropic']==2794
    print(json.dumps(dict(output=str(out),issues=63,assistant_steps=totals,files=len(manifest),MB=round(selection['copied_bytes']/1e6,1)),indent=2))


if __name__=='__main__':main()
