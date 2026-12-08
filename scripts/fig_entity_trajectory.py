"""
fig_entity_trajectory.py
Generates fig_entity_trajectory.pdf for RQ1.

Data: data/common63/normalized/by_corpus/P+N.jsonl (run from the repository root)
Output: paper-repo/figures/fig_entity_trajectory.pdf

Responses are paired by step. Both traces must be nonempty and non-summary.
Entity extraction uses backtick identifiers, .py filenames, and snake_case tokens.
Issue-weighted mean: per-issue bin means are averaged across issues equally.
Bands: 20th to 80th percentiles of the per-issue bin means.
"""
import json, re, statistics
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'font.size': 9,
    'axes.labelsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'lines.linewidth': 1.6,
    'lines.markersize': 5,
    'pdf.fonttype': 42,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

steps = []
with open("data/common63/normalized/by_corpus/P+N.jsonl") as f:
    for line in f:
        steps.append(json.loads(line))

summary_patterns = re.compile(
    r'(##\s*Summary|The task has been completed|In summary|To summarize|'
    r'I have (successfully|fixed|completed|implemented)|'
    r'The fix (has been|is now)|Successfully (fixed|implemented|completed))',
    re.IGNORECASE
)

def extract_entities(text):
    if not text: return set()
    ents = set()
    ents.update(re.findall(r'`([\w/_\.]+)`', text))
    ents.update(re.findall(r'\b([\w]+\.py)\b', text))
    ents.update(re.findall(r'\b([a-z][a-z0-9]+_[a-z0-9_]+)\b', text))
    return {e for e in ents if len(e) > 3}

N_BINS = 10

reasoning_fields = ('native_reasoning', 'prompt_reasoning')
by_issue = defaultdict(list)
for step in steps:
    if step['corpus'] != 'P+N':
        continue
    traces = [step.get(field) or '' for field in reasoning_fields]
    if all(trace.strip() and not summary_patterns.search(trace) for trace in traces):
        by_issue[step['instance_id']].append(step)

def compute_bins(reasoning_field):
    issue_bin_means = defaultdict(list)
    for issue_steps in by_issue.values():
        sorted_steps = sorted(issue_steps, key=lambda x: x['step_index'])
        n = len(sorted_steps)
        bin_ents = defaultdict(list)
        for i, s in enumerate(sorted_steps):
            b = min(int(i / n * N_BINS), N_BINS - 1)
            bin_ents[b].append(len(extract_entities(s[reasoning_field])))
        for b in range(N_BINS):
            if bin_ents[b]:
                issue_bin_means[b].append(statistics.mean(bin_ents[b]))

    means, bands = [], []
    for bin_index in range(N_BINS):
        values = issue_bin_means[bin_index]
        means.append(statistics.mean(values) if values else np.nan)
        bands.append(np.percentile(values, [20, 80]) if values else (np.nan, np.nan))
    return means, bands

series = [
    ('native_reasoning', 'Model-native', '#5035A3', '-', 'o'),
    ('prompt_reasoning', 'Prompt-induced', '#9A4814', '--', 's'),
]

x = np.arange(N_BINS)
fig, ax = plt.subplots(figsize=(3.48, 2.5), layout='constrained')
for field, label, color, linestyle, marker in series:
    means, intervals = compute_bins(field)
    print(label, [round(value, 3) for value in means])
    lower, upper = zip(*intervals)
    ax.fill_between(x, lower, upper, color=color, alpha=0.10, linewidth=0)
    ax.plot(x, means, color=color, linestyle=linestyle, marker=marker, ms=3.5, label=label)

ax.set_xticks([0, 2, 4, 6, 9], ['0-10%', '20-30%', '40-50%', '60-70%', '90-100%'])
ax.set_ylim(bottom=0)
ax.set_xlabel('Normalized trajectory position')
ax.set_ylabel('Mean entities per response')
ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1), ncol=2)
ax.grid(axis='y', color='#D8DDE5', linewidth=0.6)
ax.set_axisbelow(True)
fig.savefig('figures/fig_entity_trajectory.pdf')
