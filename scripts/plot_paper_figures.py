"""Regenerate the paper's single-column vector figures from experiment summaries."""

import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("pdf")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
WIDTH = 251.15  # IEEEtran conference column width, in PDF points.
CHART_HEIGHT = 251
PANEL_HEIGHT = 53
PANEL_BOTTOMS = (176, 42)
LABEL = 9
HEADING = 10
INK = "#222831"
NATIVE = "#5035A3"
PROMPT = "#9A4814"
GRID = "#D8DDE5"


def read_summary(experiment):
    with (ROOT / "experiments" / experiment / "summary.csv").open(newline="") as file:
        return list(csv.DictReader(file))


def save(fig, filename):
    fig.savefig(FIGURES / filename)
    plt.close(fig)


def chart_panels(xlabels, titles=None, *, height=CHART_HEIGHT, bottoms=PANEL_BOTTOMS):
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    axes = []
    tags = ("(a)", "(b)", "(c)")
    for bottom, tag, xlabel, title in zip(bottoms, tags, xlabels, titles or [None] * len(bottoms)):
        ax = fig.add_axes([0.22, bottom / height, 0.71, PANEL_HEIGHT / height])
        axes.append(ax)
        fig.text(0.575, (bottom - 22) / height, xlabel, ha="center", va="center", size=LABEL)
        label = f"{tag} {title}" if title else tag
        fig.text(0.575, (bottom - 34) / height, label, ha="center", va="center", size=LABEL, family="serif")
    return fig, axes


def plot_flatten():
    height = 195
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()

    histories = (
        (
            "Keep message roles",
            "System, user, assistant,\nand tool messages",
            "No native reasoning",
        ),
        (
            "Serialize history",
            "System prompt + one user\nmessage with full history",
            "Native reasoning recorded",
        ),
    )
    for index, (transition, second_request, second_status) in enumerate(histories):
        left = 1 + index * 128

        def box(top, height, label, detail, status=None):
            fill = "#F1EDF9" if status == "Native reasoning recorded" else "#F4F6F9"
            ax.add_patch(Rectangle((left, top), 120, height, facecolor=fill, edgecolor=GRID, lw=0.7))
            ax.text(left + 5, top + 4, label, va="top", weight="bold")
            ax.text(left + 5, top + 15, detail, va="top", linespacing=1.15)
            if status:
                color = NATIVE if status == "Native reasoning recorded" else PROMPT
                ax.text(left + 5, top + 26, status, va="top", color=color)

        box(5, 26, "Request 1", "System prompt + task")
        box(35, 37, "Response 1", "THOUGHT + action", "Native reasoning recorded")
        ax.annotate(
            "",
            xy=(left + 11, 80),
            xytext=(left + 11, 73),
            arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 0.8, "shrinkA": 0, "shrinkB": 0},
        )
        ax.text(left + 20, 79, transition, va="center")
        box(89, 35, "Request 2", second_request)
        box(128, 37, "Response 2", "THOUGHT + action", second_status)
        panel_label = "(a) Default" if index == 0 else "(b) Flattened"
        ax.text(left + 60, 175, panel_label, ha="center", va="top", size=LABEL, family="serif")
    save(fig, "fig_flatten.pdf")


def plot_offsets():
    paired = [
        row
        for row in read_summary("pn_future_entity_steps63")
        if (row["cohort"], row["entity_scope"], row["metric"]) == ("fixed_window", "any_entity", "at_lag")
    ]
    separate = [row for row in read_summary("separate_future_entity_steps63") if row["entity_scope"] == "any_entity"]
    panels = (
        (
            separate,
            "n_anthropic_equal_issue_fraction",
            "p_only_equal_issue_fraction",
        ),
        (paired, "native_fraction", "prompt_fraction"),
    )
    fig, axes = chart_panels(
        ("Command offset", "Command offset"),
        titles=(
            "N-Only and P-Only on shared issues",
            "Paired traces in P+N",
        ),
    )
    for (rows, native_key, prompt_key), ax in zip(panels, axes, strict=True):
        rows = sorted(rows, key=lambda row: int(row["lag"]))
        offsets = [int(row["lag"]) for row in rows]
        native = [100 * float(row[native_key]) for row in rows]
        prompt = [100 * float(row[prompt_key]) for row in rows]
        ax.fill_between(offsets, native, prompt, color=NATIVE, alpha=0.09, linewidth=0)
        ax.plot(offsets, native, color=NATIVE, marker="o", label="Model-native")
        ax.plot(offsets, prompt, color=PROMPT, marker="s", ls="--", label="Prompt-induced")
        ax.set(xlim=(0.8, 5.2), ylim=(0, 35), yticks=range(0, 31, 10))
        ax.set_xticks(offsets, [f"t + {offset}" for offset in offsets])
        ax.grid(axis="y")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1 + 2 / PANEL_HEIGHT), ncols=2, borderaxespad=0)
    fig.supylabel("Source steps with a match (%)", x=0.04, y=0.54, size=LABEL)
    save(fig, "fig_exact_future_entity.pdf")


def plot_reference_fix():
    rows = {
        row["unit"]: row
        for row in read_summary("reference_fix_localization63")
        if row["window"] == "before_first_source_edit" and row["edit_evidence_filter"] == "all"
    }
    targets = [("Files", rows["file"]), ("Functions", rows["function"])]
    height = 355
    bottoms = (280, 146, 42)
    fig, (coverage, timing, lead) = chart_panels(
        ("Share of golden patch targets", "Share of targets named by both channels", "First mention difference (responses)"),
        titles=("Coverage by channel", "First mention order", "Lead in first mention"),
        height=height,
        bottoms=bottoms,
    )
    for ax, count in ((coverage, "targets"), (timing, "both_mentioned")):
        ax.set(xlim=(0, 100), ylim=(-0.55, 1.55), xticks=range(0, 101, 25))
        ax.set_yticks([1, 0], [f"{name}\n(n = {row[count]})" for name, row in targets])
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")

    segments = (
        ("native_earlier", NATIVE, "Model-native first", "white"),
        ("same_step", GRID, "Same response", INK),
        ("prompt_earlier", PROMPT, "Prompt-induced first", "white"),
    )
    for y, (_, row) in zip((1, 0), targets, strict=True):
        prompt, native = (100 * int(row[key]) / int(row["targets"]) for key in ("prompt_mentioned", "native_mentioned"))
        coverage.hlines(y, prompt, native, color="#A7B0BE", lw=1.4)
        for value, color, marker, offset, align in (
            (prompt, PROMPT, "s", -5, "right"),
            (native, NATIVE, "o", 5, "left"),
        ):
            coverage.plot(value, y, color=color, marker=marker)
            coverage.annotate(
                f"{value:.1f}%", (value, y), (offset, 0), textcoords="offset points", ha=align, va="center", color=color
            )

        left = 0
        for key, color, _, text_color in segments:
            count = int(row[key])
            width = 100 * count / int(row["both_mentioned"])
            timing.barh(y, width, left=left, height=0.42, color=color, edgecolor="white", linewidth=0.5)
            inside = width >= 7
            timing.text(
                left + width / 2,
                y if inside else y + 0.30,
                str(count),
                ha="center",
                va="center" if inside else "bottom",
                color=text_color if inside else color,
            )
            left += width

    coverage.legend(
        handles=[
            Line2D([], [], color=NATIVE, marker="o", ls="", label="Model-native"),
            Line2D([], [], color=PROMPT, marker="s", ls="", label="Prompt-induced"),
        ],
        loc="lower left",
        bbox_to_anchor=(0, 1 + 2 / PANEL_HEIGHT),
        ncols=2,
        borderaxespad=0,
    )
    fig.legend(
        handles=[Patch(facecolor=color, label=label) for _, color, label, _ in segments],
        loc="lower center",
        bbox_to_anchor=(0.5, (bottoms[1] + PANEL_HEIGHT + 2) / height),
        borderaxespad=0,
        ncols=3,
        columnspacing=0.7,
        handlelength=1,
    )
    mention_path = ROOT / "experiments/reference_fix_localization63/mention_timing.csv"
    with mention_path.open(newline="") as file:
        differences = [
            (row["unit"], int(row["prompt_first_step"]) - int(row["native_first_step"]))
            for row in csv.DictReader(file)
            if row["window"] == "before_first_source_edit"
            and row["unit"] in rows
            and row["prompt_first_step"]
            and row["native_first_step"]
        ]
    for unit, baseline in (("file", 19), ("function", 1)):
        counts = Counter(delta for target_unit, delta in differences if target_unit == unit)
        assert sum(counts.values()) == int(rows[unit]["both_mentioned"])
        for delta, count in counts.items():
            color = NATIVE if delta > 0 else PROMPT if delta < 0 else "#708090"
            lead.scatter([delta] * count, range(baseline, baseline + count), s=3.4, color=color)
    lead.axvline(0, color="#A7B0BE", lw=0.7, zorder=0)
    lead.set(xlim=(-4.5, 23.5), ylim=(-1, 29), xticks=[-3, 0, 5, 10, 15, 20])
    lead.set_yticks([22.5, 8.5], ["Files", "Functions"])
    lead.tick_params(axis="y", length=0)
    lead.spines["left"].set_visible(False)
    save(fig, "fig_golden_patch.pdf")


if __name__ == "__main__":
    with matplotlib.rc_context(
        {
            "font.family": "serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "font.size": LABEL,
            "axes.labelsize": LABEL,
            "xtick.labelsize": LABEL,
            "ytick.labelsize": LABEL,
            "legend.fontsize": LABEL,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "grid.color": GRID,
            "grid.linewidth": 0.55,
            "lines.linewidth": 1.6,
            "lines.markersize": 5,
            "legend.frameon": False,
            "legend.handlelength": 1.3,
            "legend.handletextpad": 0.45,
        }
    ):
        plot_flatten()
        plot_offsets()
        plot_reference_fix()
