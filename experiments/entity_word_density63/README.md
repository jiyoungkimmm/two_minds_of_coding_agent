# Reasoning entity word density (common 63 issues)

Run: `python3 scripts/analyze_entity_word_density.py`

Words = whitespace-separated nonempty items. Density = 100 × unique heuristic entities / words.
Primary: mean step density within each issue, then equal weight across issues. Ratio of totals is supplementary.
Empty P+N channels exclude the whole response pair; empty separate-run reasoning is excluded. Zero entities stay as zero.

| Corpus/channel | Steps | Issues | Entities/step | Words/step | Density (issue mean) | Density (step mean) |
|---|---:|---:|---:|---:|---:|---:|
| P+N/prompt | 1223 | 63 | 1.734 | 50.91 | 3.187 | 3.017 |
| P+N/native | 1223 | 63 | 3.783 | 118.06 | 2.969 | 2.976 |
| P-Only/prompt | 3009 | 63 | 0.994 | 33.75 | 2.246 | 2.409 |
| N-Anthropic/native | 2794 | 63 | 1.401 | 44.21 | 2.664 | 2.760 |

Differences are native minus prompt/P-Only, in entities per 100 words; percentile 95% issue bootstrap intervals.

- PN_native_minus_prompt: -0.218 [-0.533, 0.096], 63 issues.
- cross_native_minus_ponly: 0.418 [0.203, 0.631], 63 issues.

- Entities are heuristic, not manually validated; v2 lowercases identifiers and does not resolve aliases.
- Copied code/output inside reasoning remains in both numerator and denominator.
- Common 63 issue universe is selected partly by Anthropic Submitted status.
- Cross-run comparison is issue-paired only; stage and lengths are not matched.
- Density measures mention concentration, not exploration/planning or causality.

Outputs: step_metrics.jsonl (including exclusions), issue_metrics.csv, summary.csv, comparisons.csv, issue_differences.csv, metadata.json.
