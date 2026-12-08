#!/usr/bin/env python3
"""Audit P+N mentions of reference-fix files and functions before source edits."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import posixpath
import random
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median

import bashlex
from datasets import Dataset
from unidiff import PatchSet
from analyze_pn_full_plans import outer_commands

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/reference_fix_localization63"
STEP_SOURCE = ROOT / "data/common63/normalized/by_corpus/P+N.jsonl"
INDEX_DIR = ROOT / "experiments/code_entity_index63"
CHANNELS = ("prompt", "native")
PATH_TOKEN = re.compile(r"(?<![\w./-])(?:/?[\w.-]+/)*[\w.-]+\.py(?![\w/-]|\.[\w-])")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def load_runs():
    runs = defaultdict(list)
    for row in map(json.loads, STEP_SOURCE.read_text().splitlines()):
        runs[row["instance_id"]].append(row)
    for run in runs.values():
        run.sort(key=lambda row: row["step_index"])
    return runs


def prepare(output):
    runs = load_runs()
    cache = Path.home() / ".cache/huggingface/datasets/SWE-bench___swe-bench_verified"
    datasets = sorted(cache.glob("**/*-test.arrow"))
    if not datasets:
        raise ValueError("Cached SWE-bench Verified data is required")
    variants = []
    for path in datasets:
        variants.append({
            row["instance_id"]: {key: row[key] for key in
                ("instance_id", "base_commit", "patch", "problem_statement")}
            for row in Dataset.from_file(str(path)) if row["instance_id"] in runs
        })
    if any(value != variants[0] for value in variants):
        raise ValueError("Cached benchmark variants disagree")
    references = variants[0]
    if set(references) != set(runs):
        raise ValueError("Reference patches do not cover the selected issues")
    for iid, reference in references.items():
        index = json.loads((INDEX_DIR / f"{iid}.json").read_text())
        if index["commit"] != reference["base_commit"]:
            raise ValueError(f"Code index commit mismatch for {iid}")
        reference["python_files"] = [f.path for f in PatchSet(reference["patch"])
                                      if f.path.endswith(".py")]
        reference["added_files"] = [f.path for f in PatchSet(reference["patch"])
                                    if f.is_added_file]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "references.json", references)
    write_json(output / "protocol.json", {
        "issues": len(runs),
        "source_sha256": sha(STEP_SOURCE),
        "reference_sha256": sha(output / "references.json"),
        "cached_dataset_sha256": {str(path): sha(path) for path in datasets},
        "reference_source": "SWE-bench patch field; test_patch is excluded",
        "file_targets": "All Python files in the reference patch, including added files",
        "function_targets": "Innermost functions/methods intersecting changed lines in base or patched AST",
        "function_scope": "Existing base functions are primary; newly added functions are separate",
        "file_matching": "Case-sensitive full paths or globally unique repository basenames",
        "function_matching": "Repository-unambiguous qualified names or globally unique bare function names",
        "pre_edit_strict": "Source response index strictly less than first source-edit attempt index",
        "pre_edit_inclusive": "Also include reasoning in the first edit response as a sensitivity",
        "first_edit": "First recorded attempt to modify tracked production Python source or a gold added file",
        "file_cutoff": "First edit attempt to that target's host file, as a sensitivity",
        "unmodified": "Runs/files with no detected edit retain their whole recorded prefix",
        "uncertain_edits": "Dynamic writes with plausible source paths conservatively censor those paths",
        "receipt_sensitivity": "Keep only detected cutoffs with a zero return code on a matching first edit command",
        "first_comparison": "Among targets both channels mention, compare response indices; same response is a tie",
        "extra_coverage": "Report one-channel-only mentions separately from earlier mentions",
        "quality_scope": "Reference-location mention coverage/timing; content correctness and knowledge discovery are unmeasured",
    })
    print(f"Prepared {len(references)} reference fixes")


SOURCE_SCRIPT = r"""
import json,subprocess,sys
commit=sys.argv[1]; paths=json.loads(sys.argv[2]); result={}
actual=subprocess.check_output(['git','-C','/testbed','rev-parse',commit],text=True).strip()
for path in paths:
    proc=subprocess.run(['git','-C','/testbed','show',commit+':'+path],capture_output=True)
    result[path]=proc.stdout.decode('utf-8') if proc.returncode==0 else None
print(json.dumps({'commit':actual,'files':result}))
"""


def cache_sources(output, workers):
    references = json.loads((output / "references.json").read_text())
    destination = output / "source_cache"
    destination.mkdir(exist_ok=True)

    def fetch(item):
        iid, reference = item
        path = destination / f"{iid}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["commit"] == reference["base_commit"]:
                return iid, "cached"
        image = "swebench/sweb.eval.x86_64." + iid.replace("__", "_1776_") + ":latest"
        command = ["docker", "run", "--rm", "--network", "none", "--read-only",
                   "--platform", "linux/amd64", "--entrypoint", "python", image,
                   "-c", SOURCE_SCRIPT, reference["base_commit"],
                   json.dumps(reference["python_files"])]
        proc = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if proc.returncode:
            raise RuntimeError(f"{iid}: {proc.stderr[-800:]}")
        value = json.loads(proc.stdout)
        if value["commit"] != reference["base_commit"]:
            raise ValueError(f"Source commit mismatch for {iid}")
        for file, source in value["files"].items():
            if source is None and file not in reference["added_files"]:
                raise ValueError(f"Missing existing source {iid}/{file}")
        write_json(path, value)
        return iid, "read"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for iid, status in pool.map(fetch, sorted(references.items())):
            print(iid, status, flush=True)


def apply_reference_patch(source, patch):
    """Reconstruct fixed text and verify each hunk against the base."""
    old = source.splitlines(keepends=True)
    fixed = []
    cursor = 0
    removed, added = [], []
    for hunk in patch:
        start = hunk.source_start - int(hunk.source_length > 0)
        if start < cursor or start > len(old):
            raise ValueError(f"Invalid hunk offset in {patch.path}")
        fixed.extend(old[cursor:start])
        cursor = start
        for line in hunk:
            if line.is_context or line.is_removed:
                if (cursor >= len(old) or
                        old[cursor].rstrip("\r\n") != line.value.rstrip("\r\n")):
                    raise ValueError(f"Base text differs from patch context in {patch.path}:{cursor+1}")
                if line.is_removed:
                    removed.append(cursor + 1)
                else:
                    fixed.append(old[cursor])
                cursor += 1
            elif line.is_added:
                fixed.append(line.value)
                added.append(len(fixed))
    fixed.extend(old[cursor:])
    return "".join(fixed), removed, added


def function_spans(text):
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = ast.parse(text, feature_version=(3, 6))
    spans = []

    def walk(node, names):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = (*names, node.name)
            if not isinstance(node, ast.ClassDef):
                start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                spans.append((".".join(names), start, node.end_lineno))
        for child in ast.iter_child_nodes(node):
            walk(child, names)

    walk(tree, ())
    return spans


def touched_functions(lines, spans):
    affected = defaultdict(list)
    outside = []
    for line in lines:
        containing = [span for span in spans if span[1] <= line <= span[2]]
        if containing:
            name, _, _ = min(containing, key=lambda span: (span[2] - span[1], -span[1]))
            affected[name].append(line)
        else:
            outside.append(line)
    return affected, outside


def map_targets(reference, sources):
    targets, file_audit = [], []
    for patch in PatchSet(reference["patch"]):
        path = patch.path
        if path not in reference["python_files"]:
            continue
        base = sources["files"][path] or ""
        fixed, removed, added = apply_reference_patch(base, patch)
        old, new = function_spans(base), function_spans(fixed)
        old_hits, old_outside = touched_functions(removed, old)
        new_hits, new_outside = touched_functions(added, new)
        old_names = {name for name, _, _ in old}
        touched = old_hits.keys() | new_hits.keys()
        targets.append(dict(unit="file", path=path, qualified="",
                            removed_lines=removed, added_lines=added))
        for name in sorted(touched):
            targets.append(dict(unit="function" if name in old_names else "added_function",
                                path=path, qualified=name, removed_lines=old_hits.get(name, []),
                                added_lines=new_hits.get(name, [])))
        file_audit.append(dict(path=path, existing_functions_touched=len(touched & old_names),
            new_functions_touched=len(new_hits.keys() - old_names),
            removed_lines_outside_functions=old_outside, added_lines_outside_functions=new_outside))
    return targets, file_audit


def normalize_mention(path):
    return path.removeprefix("/testbed/").removeprefix("./")


def mention_maps(index, targets):
    target_files = {target["path"] for target in targets}
    paths = set(index["files"]) | target_files
    basenames = defaultdict(set)
    for path in paths:
        basenames[posixpath.basename(path)].add(path)
    file_aliases = {path: path for path in target_files}
    for basename, matches in basenames.items():
        if len(matches) == 1 and next(iter(matches)) in target_files:
            file_aliases[basename] = next(iter(matches))

    def aliases(path, name):
        pieces = name.split(".")
        module = path.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        return [*(".".join(pieces[i:]) for i in range(len(pieces))), f"{module}.{name}"]

    target_symbols = {(t["path"], t["qualified"]): t["unit"]
                      for t in targets if t["unit"] != "file"}
    relevant = {alias for path, name in target_symbols for alias in aliases(path, name)}
    identities = defaultdict(set)
    for definition in index["definitions"]:
        path, name = definition["path"], definition["qualified"]
        for alias in aliases(path, name):
            if alias in relevant:
                identities[alias].add((path, name))
    for path, name in target_symbols:
        for alias in aliases(path, name):
            identities[alias].add((path, name))
    symbol_aliases = {}
    for alias, matches in identities.items():
        if len(matches) == 1:
            path, name = next(iter(matches))
            if (path, name) in target_symbols:
                symbol_aliases[alias] = (target_symbols[path, name], path, name)
    return file_aliases, symbol_aliases


SYMBOL_TOKEN = re.compile(
    r"\x60([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\x60"
    r"|(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)(?!\w)"
    r"|(?<![\w.])([A-Za-z_]\w*)(?=\s*\()"
    r"|(?<![\w.])([A-Za-z_]\w*_\w+)(?![\w.])"
    r"|(?<![\w.])([A-Za-z_]\w*)(?=\s+(?:function|method)\b)"
)


def extract_mentions(text, file_aliases, symbol_aliases):
    mentions = {}
    for match in PATH_TOKEN.finditer(text):
        path = file_aliases.get(normalize_mention(match[0]))
        if path:
            mentions.setdefault(("file", path, ""), match[0])
    # File paths do not independently establish a symbol mention.
    for match in SYMBOL_TOKEN.finditer(PATH_TOKEN.sub(" ", text)):
        name = next(group for group in match.groups() if group is not None)
        if name in symbol_aliases:
            mentions.setdefault(symbol_aliases[name], name)
    return mentions


def shell_path(path, cwd):
    return posixpath.normpath(posixpath.join(cwd, path))


def source_path(path, cwd, source_files):
    if not isinstance(path, str):
        return None
    absolute = shell_path(path, cwd)
    if absolute.startswith("/testbed/") and absolute[9:] in source_files:
        return absolute[9:]
    return None


def call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def static_string(node, variables):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return variables.get(node.id)
    if isinstance(node, ast.BinOp):
        left = static_string(node.left, variables)
        right = static_string(node.right, variables)
        if left is not None and right is not None:
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Div):
                return posixpath.join(left, right)
    if isinstance(node, ast.Call):
        name = call_name(node.func)
        args = [static_string(arg, variables) for arg in node.args]
        if args and all(arg is not None for arg in args):
            if name in {"Path", "pathlib.Path", "os.path.join"}:
                return posixpath.join(*args)
    return None


def python_writes(code, cwd, source_files):
    """Find literal destination paths of requested writes in invoked code."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set(), bool(re.search(r"\.write(?:_text|_bytes|lines)?\s*\(|\bopen\s*\(", code))
    variables, targets = {}, set()
    uncertain = False
    nodes = sorted((n for n in ast.walk(tree) if hasattr(n, "lineno")),
                   key=lambda n: (n.lineno, n.col_offset))
    for node in nodes:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            destinations = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in destinations:
                if isinstance(target, ast.Name):
                    variables[target.id] = static_string(node.value, variables)
        if not isinstance(node, ast.Call):
            continue
        name = call_name(node.func)
        argument = lambda index: node.args[index] if len(node.args) > index else None
        path_node = None
        is_write = False
        if name == "os.chdir":
            dest = static_string(argument(0), variables)
            if dest is not None:
                cwd = shell_path(dest, cwd)
        elif name in {"open", "io.open", "builtins.open"} or (
                isinstance(node.func, ast.Attribute) and node.func.attr == "open"):
            is_builtin = name in {"open", "io.open", "builtins.open"}
            mode_node = next((kw.value for kw in node.keywords if kw.arg == "mode"),
                             argument(1 if is_builtin else 0))
            mode = static_string(mode_node, variables) if mode_node is not None else "r"
            if mode is None:
                uncertain = True
            elif any(flag in mode for flag in "wax+"):
                is_write = True
                path_node = argument(0) if is_builtin else node.func.value
                if is_builtin and path_node is None:
                    path_node = next((kw.value for kw in node.keywords if kw.arg == "file"), None)
        elif isinstance(node.func, ast.Attribute) and node.func.attr in {"write_text", "write_bytes"}:
            is_write, path_node = True, node.func.value
        elif name in {"os.remove", "os.unlink"}:
            is_write, path_node = True, argument(0)
        elif name in {"os.rename", "os.replace", "shutil.copy", "shutil.copy2", "shutil.move"}:
            is_write, path_node = True, argument(1)
            if name in {"os.rename", "os.replace", "shutil.move"}:
                original = source_path(static_string(argument(0), variables), cwd, source_files)
                if original:
                    targets.add(original)
        if is_write:
            path = static_string(path_node, variables)
            if path is None:
                uncertain = True
            else:
                target = source_path(path, cwd, source_files)
                if target:
                    targets.add(target)
    return targets, uncertain


def command_writes(command, source_files, saved_payloads):
    """Inspect outer shell operations and only Python bodies that are invoked."""
    found, uncertain = defaultdict(set), []
    cwd = "/testbed"
    for words, raw, node in outer_commands(command):
        program = posixpath.basename(words[0])
        args = words[1:]
        redirects = [part for part in node.parts if part.kind == "redirect"]
        heredocs = [part.heredoc.value.rsplit("\n", 1)[0] for part in redirects
                    if getattr(part, "heredoc", None)]
        payload = heredocs[0] if heredocs else None

        def record(path, kind):
            target = source_path(path, cwd, source_files)
            if target:
                found[target].add(kind)

        if program == "cd" and args:
            cwd = shell_path(args[0], cwd)
        for redirect in redirects:
            if redirect.type in {">", ">>", ">|", "&>"} and hasattr(redirect.output, "word"):
                dest = redirect.output.word
                record(dest, "shell_redirect")
                absolute = shell_path(dest, cwd)
                if program == "cat" and payload is not None:
                    saved_payloads[absolute] = (
                        saved_payloads.get(absolute, "") + "\n" + payload
                        if redirect.type == ">>" else payload
                    )
                else:
                    saved_payloads.pop(absolute, None)
        if program == "sed" and any(arg.startswith(("-i", "--in-place")) for arg in args):
            for arg in args:
                record(arg, "sed_in_place")
        elif program in {"cp", "mv"}:
            operands = [arg for arg in args if not arg.startswith("-")]
            if len(operands) >= 2:
                dest = operands[-1]
                record(dest, program)
                for operand in operands[:-1]:
                    record(posixpath.join(dest, posixpath.basename(operand)), program)
                    if program == "mv":
                        record(operand, program)
        elif program in {"rm", "tee", "touch"}:
            for arg in args:
                record(arg, program)
        elif program == "git" and args[:1] == ["apply"] and not (
                set(args) & {"--check", "--stat", "--numstat", "--summary"}):
            paths = [arg for arg in args[1:] if not arg.startswith("-")]
            patch_bodies = [saved_payloads.get(shell_path(path, cwd)) for path in paths]
            if payload is not None:
                patch_bodies.append(payload)
            if not patch_bodies or any(body is None for body in patch_bodies):
                uncertain.append(("unknown_patch_payload", set()))
            for body in (body for body in patch_bodies if body is not None):
                try:
                    for patch in PatchSet(body):
                        record(patch.path, "git_apply")
                except (ValueError, TypeError):
                    uncertain.append(("unparsed_patch_payload", set()))
        elif re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", program):
            code = payload
            if "-c" in args and args.index("-c") + 1 < len(args):
                code = args[args.index("-c") + 1]
            elif code is None and "-m" not in args:
                script = next((arg for arg in args if not arg.startswith("-")), "")
                code = saved_payloads.get(shell_path(script, cwd))
            if code:
                writes, unknown = python_writes(code, cwd, source_files)
                for target in writes:
                    found[target].add("invoked_python_write")
                if unknown:
                    candidates = {source_path(m[0], cwd, source_files) for m in PATH_TOKEN.finditer(code)}
                    candidates.discard(None)
                    uncertain.append(("dynamic_python_write", candidates - writes))
    return found, uncertain


def find_edits(iid, run, index, targets):
    source_files = {
        path for path in index["files"] if path.endswith(".py")
        and not {"tests", "test"}.intersection(path.split("/")[:-1])
        and not posixpath.basename(path).startswith("test_")
    } | {target["path"] for target in targets}
    first, edits, unresolved = {}, [], []
    saved_payloads = {}
    for row in run:
        t = row["step_index"]
        for action in row["actions"]:
            command = action["command"] or ""
            found, uncertain = command_writes(command, source_files, saved_payloads)
            call = dict(instance_id=iid, step_index=t, tool_call_id=action["tool_call_id"],
                        command=command, statuses=[obs["return_code"] for obs in action["observations"]])
            for reason, paths in uncertain:
                unresolved.append(dict(**call, reason=reason, possible_paths=sorted(paths)))
                for path in paths:
                    found[path].add("possible_" + reason)
            for path, kinds in found.items():
                first.setdefault(path, t)
                edits.append(dict(**call, path=path, operations=sorted(kinds)))
    return first, edits, unresolved


def first_mentions(run, aliases, paired_nonempty=False):
    first = {channel: {} for channel in CHANNELS}
    for row in run:
        texts = {channel: row[f"{channel}_reasoning"] or "" for channel in CHANNELS}
        if paired_nonempty and not all(text.strip() for text in texts.values()):
            continue
        for channel, text in texts.items():
            for target, spelling in extract_mentions(text, *aliases).items():
                first[channel].setdefault(target, (row["step_index"], spelling))
    return first


def describe_outcomes(rows, scope, unit, edit_evidence_filter="all"):
    if not rows:
        return None
    groups = defaultdict(list)
    totals = Counter()
    leads = []
    for row in rows:
        groups[row["instance_id"]].append(row)
        p, n = (row[f"{channel}_first_step"] for channel in CHANNELS)
        if p is not None and n is not None:
            leads.append(p - n)
            outcome = "same_step" if p == n else "native_earlier" if n < p else "prompt_earlier"
        elif p is not None:
            outcome = "prompt_only"
        elif n is not None:
            outcome = "native_only"
        else:
            outcome = "neither"
        totals[outcome] += 1
    cover = {
        channel: [mean(r[f"{channel}_first_step"] is not None for r in issue_rows)
                  for issue_rows in groups.values()]
        for channel in CHANNELS
    }
    diffs = [n - p for p, n in zip(cover["prompt"], cover["native"])]
    rng = random.Random(20261110)
    distribution = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
    return dict(
        window=scope, unit=unit, edit_evidence_filter=edit_evidence_filter,
        issues=len(groups), targets=len(rows), prompt_mentioned=sum(
            row["prompt_first_step"] is not None for row in rows),
        native_mentioned=sum(row["native_first_step"] is not None for row in rows),
        both_mentioned=len(leads), native_earlier=totals["native_earlier"],
        prompt_earlier=totals["prompt_earlier"], same_step=totals["same_step"],
        native_only=totals["native_only"], prompt_only=totals["prompt_only"],
        neither=totals["neither"],
        median_prompt_minus_native_steps_among_both=median(leads) if leads else None,
        prompt_equal_issue_coverage=mean(cover["prompt"]),
        native_equal_issue_coverage=mean(cover["native"]),
        native_minus_prompt_equal_issue_coverage=mean(diffs),
        coverage_gap_ci_low=distribution[50], coverage_gap_ci_high=distribution[1949],
    )


def analyze(output):
    references = json.loads((output / "references.json").read_text())
    protocol = json.loads((output / "protocol.json").read_text())
    if sha(STEP_SOURCE) != protocol["source_sha256"] or sha(output / "references.json") != protocol["reference_sha256"]:
        raise ValueError("Prepared analysis inputs changed")
    timings, patch_targets, file_audit = [], [], []
    edit_events, uncertain_events, cutoffs = [], [], []
    source_hashes, index_hashes = {}, {}
    for iid, run in sorted(load_runs().items()):
        index_path = INDEX_DIR / f"{iid}.json"
        cache_path = output / "source_cache" / f"{iid}.json"
        index = json.loads(index_path.read_text())
        sources = json.loads(cache_path.read_text())
        reference = references[iid]
        if index["commit"] != sources["commit"] or sources["commit"] != reference["base_commit"]:
            raise ValueError(f"Mismatched base commit for {iid}")
        source_hashes[iid], index_hashes[iid] = sha(cache_path), sha(index_path)
        targets, audit = map_targets(reference, sources)
        patch_targets.extend(dict(instance_id=iid, **target) for target in targets)
        file_audit.extend(dict(instance_id=iid, **row) for row in audit)
        first_edit, edits, uncertain = find_edits(iid, run, index, targets)
        edit_events.extend(edits)
        uncertain_events.extend(uncertain)
        run_edit = min(first_edit.values(), default=None)
        successful_first_edits = {
            event["path"] for event in edits
            if first_edit[event["path"]] == event["step_index"]
            and 0 in event["statuses"]
            and any(not kind.startswith("possible_") for kind in event["operations"])
        }
        run_edit_returned_zero = any(first_edit[path] == run_edit for path in successful_first_edits)
        cutoffs.append(dict(instance_id=iid, first_source_edit_step=run_edit,
                            first_edit_paths=[p for p, step in first_edit.items() if step == run_edit],
                            first_source_edit_returned_zero=run_edit_returned_zero,
                            edited_reference_files=sum(path in first_edit for path in reference["python_files"]),
                            steps=len(run)))
        aliases = mention_maps(index, targets)
        first = first_mentions(run, aliases)
        paired_first = first_mentions(run, aliases, paired_nonempty=True)
        for target in targets:
            key = target["unit"], target["path"], target["qualified"]
            file_edit = first_edit.get(target["path"])
            for scope, cutoff, extracted in (
                ("whole_run", None, first),
                ("before_first_source_edit", run_edit, first),
                ("through_first_source_edit_response", run_edit + 1 if run_edit is not None else None, first),
                ("before_target_file_edit", file_edit, first),
                ("before_first_source_edit_paired_nonempty", run_edit, paired_first),
            ):
                row = dict(instance_id=iid, window=scope, unit=key[0], path=key[1],
                           qualified=key[2], first_source_edit_step=run_edit,
                           first_file_edit_step=file_edit, cutoff_exclusive=cutoff,
                           first_source_edit_returned_zero=run_edit_returned_zero,
                           first_file_edit_returned_zero=target["path"] in successful_first_edits,
                           available_responses=sum(cutoff is None or s["step_index"] < cutoff for s in run))
                for channel in CHANNELS:
                    step, spelling = extracted[channel].get(key, (None, None))
                    if step is not None and cutoff is not None and step >= cutoff:
                        step, spelling = None, None
                    row[f"{channel}_first_step"] = step
                    row[f"{channel}_matched_spelling"] = spelling
                timings.append(row)

    summary = []
    for scope in dict.fromkeys(r["window"] for r in timings):
        for unit in ("file", "function", "added_function"):
            rows = [r for r in timings if r["window"] == scope and r["unit"] == unit]
            if rows:
                summary.append(describe_outcomes(rows, scope, unit))
            if scope in {"before_first_source_edit", "before_target_file_edit"}:
                prefix = "first_source_edit" if scope == "before_first_source_edit" else "first_file_edit"
                observed = [r for r in rows if r[prefix + "_step"] is not None]
                returned_zero = [r for r in observed if r[prefix + "_returned_zero"]]
                if observed:
                    summary.append(describe_outcomes(observed, scope, unit, "detected_edit"))
                if returned_zero:
                    summary.append(describe_outcomes(returned_zero, scope, unit, "zero_return_code"))
    write_csv(output / "summary.csv", summary)
    write_csv(output / "mention_timing.csv", timings)
    write_csv(output / "reference_targets.csv", patch_targets)
    write_csv(output / "file_mapping_audit.csv", file_audit)
    write_csv(output / "run_cutoffs.csv", cutoffs)
    write_json(output / "edit_evidence.json", edit_events)
    write_json(output / "uncertain_edits.json", uncertain_events)
    write_json(output / "metadata.json", {
        "source_sha256": sha(STEP_SOURCE), "script_sha256": sha(Path(__file__)),
        "reference_sha256": sha(output / "references.json"),
        "source_cache_sha256": source_hashes, "base_index_sha256": index_hashes,
        "target_counts": dict(Counter(r["unit"] for r in patch_targets)),
        "issues_with_observed_source_edit": sum(r["first_source_edit_step"] is not None for r in cutoffs),
        "issues_with_zero_return_code_at_first_source_edit": sum(
            r["first_source_edit_returned_zero"] for r in cutoffs),
        "edit_events": len(edit_events), "uncertain_edit_records": len(uncertain_events),
        "statistics": "Equal-issue means and 2,000 paired issue bootstrap resamples (seed 20261110)",
    })
    print("Mapped targets:", dict(Counter(r["unit"] for r in patch_targets)))
    print("Edit events:", len(edit_events), "uncertain:", len(uncertain_events))
    for row in summary:
        if row["unit"] != "added_function":
            print(*(row[key] for key in ("window", "unit", "edit_evidence_filter", "targets", "prompt_mentioned",
                 "native_mentioned", "prompt_earlier", "native_earlier", "same_step")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "cache", "analyze"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.output)
    elif args.stage == "cache":
        cache_sources(args.output, args.workers)
    else:
        analyze(args.output)


if __name__ == "__main__":
    main()
