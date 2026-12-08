# Common 63: uniform reasoning/action steps

One JSONL row = one assistant step. All 9,869 assistant steps are retained, including empty reasoning, actionless responses, errors and terminal responses. No entity/plan/outcome filter. Indices are zero-based within each corpus/issue, not aligned across separate runs. Source snapshots remain byte-identical.

## Files

- steps.jsonl: all four corpora in one schema.
- by_corpus/<corpus>.jsonl: one file per corpus.
- by_issue/<issue>/<corpus>.jsonl: four files for each of the 63 issues.
- examples.json: first normalized row from each corpus, full fields.
- summary.json: corpus and issue counts, missingness and input/script hashes.

## Fields

| Field | Meaning |
|---|---|
| step_id / corpus / instance_id | Stable unique key and run/issue identity |
| step_index | Zero-based assistant-call sequence in this run/issue |
| source_step_index / message_index | Original parsed step and/or source message index |
| prompt_reasoning | Prompt-induced text in P-Only/P+N; null where attribution is not established |
| native_reasoning | Captured model-native reasoning; null when unavailable, empty string when captured empty |
| visible_reasoning | Cleaned visible text when visibility is established; not automatically prompt-induced |
| unattributed_reasoning | N-Silent assistant text whose native/visible channel attribution cannot be established from this export |
| assistant_text | Original recorded assistant content text, before cleanup; for N-Silent this does not certify user-facing visibility |
| channel_status | Observed nonempty/empty versus not recorded |
| actions | ALL structured tool calls in this step, in recorded order |
| action_text_candidates | Textual shell/XML commands, NOT assumed executed |
| unmatched_tool_results | Tool observations not safely associated with one action |
| source / extraction | Paths relative to data/common63 and exact extraction provenance |

Each action contains tool_call_id, name, parsed arguments, arguments_raw where available, command, argument parse error, observations, observation status and mapping basis. Observations contain return_code (null if unavailable), original tool content and source pointer. A recorded tool call or missing result is NOT proof of execution success.

## Channel extraction

- P-Only: official assistant content with only leading THOUGHT label and shell fences removed supplies prompt_reasoning. Original content remains in assistant_text.
- N-Silent: nonempty official assistant text exists, but the export has no independent thinking/native field or channel metadata. Preserve it as unattributed_reasoning and assistant_text; do not silently relabel it prompt-induced/native or claim reasoning absence. Both prompt_reasoning and native_reasoning are null for attribution purposes.
- N-Anthropic: thinking blocks form native_reasoning; text blocks form visible_reasoning. prompt_reasoning is null because visible text is not automatically evidence of a prompt-induced THOUGHT instruction. Tool_use content blocks supply actions.
- P+N: prompt_reasoning uses the existing cleaned parsed thought.prompt_induced, with this fact explicitly marked. Native reasoning and ALL tool calls come directly from copied raw responses. Raw request/response paths and parsed-step pointers allow reparsing. assistant_text retains the full visible text, including material removed by the earlier parser.

Structured calls are never deduplicated to one command. Shell fences/XML without a structured call remain candidates only. Tool results map by call ID; single-call/single-result fallback is allowed only when IDs are incomplete and documented. P+N parsed next_observation often captures only one result for a multi-call step, so other calls remain not_recorded rather than inheriting that result. Terminal submissions may have no shell result.

## Counts

| Corpus | Issues | Steps | Tool calls | Multi-call steps | Actionless steps |
|---|---:|---:|---:|---:|---:|
| P-Only | 63 | 3038 | 3038 | 0 | 0 |
| N-Silent | 63 | 2673 | 2937 | 258 | 0 |
| P+N | 63 | 1364 | 1205 | 143 | 317 |
| N-Anthropic | 63 | 2794 | 3056 | 252 | 0 |

Recreate: python3 scripts/normalize_common63_steps.py --output /absolute/new/output. Refresh this normalizer's generated output explicitly with --refresh-generated. Only the independent data/common63 snapshot is read, not earlier analysis/annotation artifacts. All 2,980 snapshot input hashes are verified before normalization. This is normalization, not validation of reasoning truth or parser semantics.
