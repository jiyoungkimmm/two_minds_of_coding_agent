#!/usr/bin/env python3
"""Index tracked Python files/definitions in existing, offline SWE-bench images."""
import argparse
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/code_entity_index63'
# git grep reads the committed tree, not files modified by a benchmark run.
INDEX_CODE = r'''
import json, re, subprocess, sys
def git(*args):
    return subprocess.check_output(['git','-C','/testbed',*args], text=True)
commit=git('rev-parse',sys.argv[1]).strip()
files=git('ls-tree','-r','--name-only',commit).splitlines()
proc=subprocess.run(['git','-C','/testbed','grep','-n','-E',
                     r'^[[:space:]]*(async[[:space:]]+def|def|class)[[:space:]]+[A-Za-z_]',
                     commit,'--','*.py'],capture_output=True,text=True)
if proc.returncode not in (0,1): raise RuntimeError(proc.stderr)
definitions=[]; stacks={}
for line in proc.stdout.splitlines():
    _,path,number,source=line.split(':',3)
    m=re.match(r'^(\s*)(?:(?:async\s+)?def|class)\s+([A-Za-z_]\w*)',source)
    if not m: continue
    indent=len(m[1].expandtabs(8)); stack=stacks.setdefault(path,[])
    while stack and stack[-1][0]>=indent: stack.pop()
    name=m[2]; qual='.'.join([s[1] for s in stack]+[name])
    definitions.append(dict(path=path,line=int(number),name=name,qualified=qual,
                            kind='class' if source.lstrip().startswith('class ') else 'function',
                            source=source.strip()))
    stack.append((indent,name))
print(json.dumps(dict(commit=commit,files=files,definitions=definitions)))
'''


def build(iid, out, base_commit):
    path = out / f'{iid}.json'
    image = 'swebench/sweb.eval.x86_64.' + iid.replace('__', '_1776_') + ':latest'
    proc = subprocess.run(['docker', 'run', '--rm', '--network', 'none', '--read-only',
                           '--platform', 'linux/amd64', '--entrypoint', 'python', image,
                           '-c', INDEX_CODE, base_commit], capture_output=True, text=True, timeout=240)
    if proc.returncode:
        raise RuntimeError(f'{iid}: {proc.stderr[-1000:]}')
    data = json.loads(proc.stdout)
    data.update(instance_id=iid, image=image, index_method='benchmark base_commit tracked files and Python definition lines',
                image_id=subprocess.check_output(['docker', 'image', 'inspect', image, '--format', '{{.Id}}'], text=True).strip())
    path.write_text(json.dumps(data, separators=(',', ':')) + '\n')
    return iid, len(data['files']), len(data['definitions']), data['commit']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    ids = json.loads((ROOT/'data/common63/instance_ids.json').read_text())
    from datasets import Dataset
    cached = sorted((Path.home()/'.cache/huggingface/datasets/SWE-bench___swe-bench_verified').glob('**/*-test.arrow'))
    if not cached: raise ValueError('Missing cached benchmark dataset')
    commits = {r['instance_id']: r['base_commit'] for r in Dataset.from_file(str(cached[0]))}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build, iid, args.output_dir, commits[iid]): iid for iid in ids}
        for future in concurrent.futures.as_completed(futures):
            print(*future.result(), flush=True)
    manifest = {iid: hashlib.sha256((args.output_dir/f'{iid}.json').read_bytes()).hexdigest() for iid in ids}
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
