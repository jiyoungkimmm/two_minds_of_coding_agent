# Two Minds of a Coding Agent — Data and Analysis

Data, analysis scripts, and results for the paper
**"Two Minds of a Coding Agent: Comparing Model-Native and Prompt-Induced Reasoning for Issue Resolution."**

The release covers the 63 SWE-bench Verified issues shared by all three collection configurations
(all using Claude Sonnet 4.5):

| Configuration | Recorded reasoning | Assistant responses |
|---|---|---:|
| P-Only | Prompt-induced (`THOUGHT` section) | 3,038 |
| N-Only (`N-Anthropic` in files) | Model-native (Anthropic extended thinking) | 2,794 |
| P+N | Both, from the same response (via OpenRouter) | 1,364 |

## Layout

```
data/common63/
  instance_ids.{json,txt}      the 63 issue IDs
  instances/<issue_id>/        trajectories per configuration
    P-Only.json                  official export with messages
    N-Anthropic.traj.json        full native-thinking trajectory
    P+N/trajectory.parsed.json   parsed P+N trajectory
    P+N/raw_requests|raw_responses/   original API request/response JSON
  normalized/by_corpus/<config>.jsonl  one row per assistant response, both channels + actions
  normalized/summary.json      response/action counts (Table 1)
  manifest.csv                 every file with original and release SHA-256
scripts/                       analysis and figure scripts
experiments/                   frozen outputs used in the paper
figures/                       figure PDFs as they appear in the paper
```

## Paper results ↔ files

| Paper | Result files | Script |
|---|---|---|
| Table I (responses per configuration) | `data/common63/normalized/summary.json` | `normalize_common63_steps.py` |
| Table II (entities, words, density) | `experiments/entity_word_density63/` | `analyze_entity_word_density.py` |
| Fig. entity trajectory | `figures/fig_entity_trajectory.pdf` | `fig_entity_trajectory.py` |
| RQ2, Fig. exact offset (a): N-Only vs P-Only, 62 issues | `experiments/separate_future_entity_steps63/summary.csv` | `compare_separate_future_entity_steps.py` |
| RQ2, Fig. exact offset (b): P+N, 1,049 responses (`cohort=fixed_window`) | `experiments/pn_future_entity_steps63/summary.csv` | `count_future_entity_steps.py` |
| RQ3, Fig. golden patch | `experiments/reference_fix_localization63/` | `analyze_reference_fix_localization.py` |
| Fig. resolved overlap | `figures/fig_resolved_overlap.pdf` (source data to be added) | — |
| Figure rendering (exact offset, golden patch) | `figures/*.pdf` | `plot_paper_figures.py` |

Table II reports means over **all** responses (an empty trace counts as zero), taken from
`experiments/entity_word_density63/step_metrics.jsonl`; mean density is `issue_mean_density`
in `summary.csv`.

## Reproducing

Run every script from the repository root.

```bash
pip install -r requirements.txt

# Table II
python3 scripts/analyze_entity_word_density.py --output-dir /tmp/ewd

# RQ2
python3 scripts/count_future_entity_steps.py --output /tmp/pn_future
python3 scripts/compare_separate_future_entity_steps.py --output /tmp/separate_future

# Figures (written to figures/)
python3 scripts/plot_paper_figures.py
python3 scripts/fig_entity_trajectory.py
```

RQ3 additionally needs:

1. `tar xzf experiments/code_entity_index63.tar.gz -C experiments` (definitions indexed from the
   SWE-bench base revisions; rebuildable with `build_code_entity_index.py` and the SWE-bench Docker images).
2. A local Hugging Face cache of SWE-bench Verified
   (`datasets.load_dataset("SWE-bench/SWE-bench_Verified")`) for the golden patches.
3. Copy `experiments/reference_fix_localization63/source_cache/` into the new output directory to avoid
   re-extracting base-revision sources from Docker.

Then run `python3 scripts/analyze_reference_fix_localization.py --output <dir>`.

### Verification

Rerunning the Table II and RQ2 scripts on this release reproduces the files under `experiments/`
byte for byte (except for input path fields in `step_metrics.jsonl`). Rerendered figures match the
paper's figures except for font rendering.

## Notes

- `export_common63_dataset.py` documents how `data/common63` was assembled from the original run
  outputs; it is included for provenance and cannot run on this release alone.
- `compare_lagged_hit_rates.py`, `reasoning_entities_in_actions.py`, `analyze_pn_full_plans.py`, and
  `sample_separate_reasoning50.py` are imported as helpers (entity extraction, command parsing); their
  own `main()` entry points read original run outputs that are not part of this release.
- The `api_key` value in each `N-Anthropic.traj.json` configuration was replaced with `REDACTED`.
  No analysis reads that field. `manifest.csv` lists both the original `sha256` and the `release_sha256`.
- An additional configuration (N-Silent) collected alongside these runs is not used in the paper and
  is not included.
- Trajectories contain repository content from the benchmark projects (including contributor names
  and e-mail addresses in commit metadata) and local file paths from the collection machines.
