# Common 63-issue source dataset

A byte-preserving local snapshot of the fixed common 63 issues. No entity, planning, hit-rate, length or manual-review filters are applied. Prior analysis outputs and reviewer labels are not included. Original source files remain unchanged.

## Selection

Existing frozen overlap: OpenRouter 98 instances with steps intersected with N-Anthropic Submitted 88 instances. Official exports joined by these same IDs.

Submitted means agent submission/termination, NOT benchmark success. The selected native completion status induces selection bias. Official P-Only and N-Silent have different system prompts/settings; these are not an isolated thinking ON/OFF intervention. Same issue IDs do not imply paired step indices or identical execution histories.

## Contents

Each instances/<issue_id>/ directory contains:

- P-Only.json: official Docent export, including metadata and actual messages.
- N-Silent.json: official Docent export for the same issue.
- N-Anthropic.traj.json: full author-collected native trajectory, including thinking/text/tool messages and configuration. Native auxiliary raw-request/response directories are not copied; the captured complete trajectory is retained.
- P+N/trajectory.parsed.json: existing parsed trajectory; this is a DERIVED representation, not the raw API response.
- P+N/raw_requests/ and raw_responses/: all original API request/response JSON files referenced by the copied parsed steps, enabling reparsing.

The copied JSON is intentionally not rewritten. Embedded old source paths remain historical metadata. Use manifest.csv and PN_step_index.csv to resolve the new local paths. P+N parsed next_observation may capture only one result for a multi-tool-call step; missing per-command execution evidence must not be assumed successful. The full recorded requests/responses are preserved for further inspection.

## Inventory

| Corpus | Issues | Assistant steps |
|---|---:|---:|
| P-Only | 63 | 3,038 |
| N-Silent | 63 | 2,673 |
| P+N | 63 | 1,364 |
| N-Anthropic | 63 | 2,794 |

- instance_ids.json / instance_ids.txt: exact fixed issue list.
- instance_index.csv: one row per issue, source step counts and available termination/resolution metadata.
- PN_step_index.csv: direct snapshot request/response paths for each P+N assistant step; all tool calls remain in source response.
- manifest.csv: one row per copied file, original source, snapshot path, byte size and SHA-256; every copy was verified.
- dataset_info.json: selection rule, totals and audit/script hashes.

This is a local working dataset, not an anonymized public release: raw prompts, trajectories and configurations are retained. No sharing/publishing or analysis was performed during export.

Recreate into a NEW directory: python3 scripts/export_common63_dataset.py --output /absolute/new/path. Existing snapshots are never overwritten.
