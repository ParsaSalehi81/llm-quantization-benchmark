"""Static figures from compact results. No model or dataset access needed."""

import csv
from statistics import median
import os

from .prepare import LOCAL
from .report import load

os.environ.setdefault("MPLCONFIGDIR", str((LOCAL / "matplotlib").resolve()))
os.environ["MPL_IGNORE_SYSTEM_FONTS"] = "1"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

INK, MUTED, GRID = "#14283E", "#425D73", "#D7E1EA"
COLORS = ("#1C599B", "#AB481A")
GIB = 2 ** 30


def canvas(title, subtitle, height=4.5):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.text(.04, 1-.34/height, title, size=19, weight="bold", color=INK, va="center")
    fig.text(.04, 1-.72/height, subtitle, size=11.5, color=MUTED, va="center")
    return fig


def finish(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=160, facecolor="white",
                metadata={"Software": "Matplotlib"})
    plt.close(fig)


def baseline(ax, upper, ticks=4):
    ax.set_xlim(0, upper)
    ax.xaxis.set_major_locator(MaxNLocator(ticks, min_n_ticks=3))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.85)
    ax.tick_params(length=0, labelcolor=MUTED, labelsize=10, pad=6)
    ax.spines[:].set_visible(False)


def tradeoffs(folder, summary):
    models = summary["models"]
    changes = summary["changes"]
    fig = canvas("From eight bits to four",
                 f"Qwen2.5-1.5B-Instruct   /   {summary['paired']['n']:,} paired GSM8K questions"
                 "   /   Single-request speed and peak process memory", 4.0)
    specs = [("accuracy", "Exact match", 100, ".1f", "%", "accuracy_pp", " pp"),
             ("decode_tps", "Decode · tok/s", 1, ".1f", "", "decode_tps_pct", "%"),
             ("file_bytes", "GGUF · GiB", 1/GIB, ".2f", "", "file_bytes_pct", "%"),
             ("peak_bytes", "Peak · GiB", 1/GIB, ".2f", "", "peak_bytes_pct", "%")]
    for col, (key, title, factor, fmt, unit, delta, suffix) in enumerate(specs):
        ax = fig.add_axes([.123 + col*.219, .28, .184, .36])
        values = [m[key] * factor for m in models.values()]
        baseline(ax, 100 if col == 0 else max(values) * 1.10, 3)
        if col == 0:
            ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(-.5, 1.5)
        ax.set_yticks([1, 0], list(models) if col == 0 else [])
        ax.set_title(title, fontsize=11.5, color=INK, weight="bold", pad=6, loc="left")
        for y, v, color in zip([1, 0], values, COLORS):
            ax.barh(y, v, color=color, height=.65)
            ax.annotate(f"{v:{fmt}}{unit}", (v, y), xytext=(-6, 0), textcoords="offset points",
                        ha="right", va="center", color="white", fontsize=11, weight="bold")
        fig.text(.123 + col*.219, .08, f"{changes[delta]:+.1f}{suffix}", size=12,
                 color=INK, weight="bold", va="center")
    fig.text(.04, .08, "Change", size=11, color=MUTED, va="center")
    finish(fig, folder, "tradeoffs")


def stability(folder, summary):
    p = summary["paired"]
    n, valid = p["n"], p["valid_pairs"]
    fig = canvas("How often did the final answer change?",
                 f"{n:,} matched questions   /   Each cell counts questions."
                 " Missing answers count as incorrect and never agree.", 5.2)
    ax = fig.add_axes([.04, .085, .45, .68])
    ax.set(xlim=(0, 3.1), ylim=(0, 2.65))
    ax.axis("off")
    for x, label in enumerate(["Q4 correct", "Q4 incorrect"]):
        ax.text(x + 1.55, 2.31, label, ha="center", color=MUTED, weight="bold", size=11)
    for row, label in enumerate(["Q8 correct", "Q8 incorrect"]):
        ax.text(0, 1.58-row, label, ha="left", va="center", color=MUTED, weight="bold", size=11)
    cells = [(0, 1, "both_correct", "Stayed correct", "#D4E5F5"),
             (1, 1, "lost", "Lost", "#F8DED0"), (0, 0, "gained", "Gained", "#CDEAE3"),
             (1, 0, "both_wrong", "Stayed incorrect", "#E8EDF2")]
    for x, y, key, label, color in cells:
        cx, cy = x + 1.55, y + .58
        ax.add_patch(Rectangle((cx-.487, cy-.48), .974, .96, fc=color))
        ax.text(cx, cy+.1, f"{p[key]:,}", size=21, weight="bold", ha="center", va="center", color=INK)
        ax.text(cx, cy-.22, label, size=10.5, ha="center", va="center", color=INK)
    fig.text(.551, .68, "Final answers", size=13, color=INK, weight="bold")
    categories = [("Same, correct", p["both_correct"], "#1C599B"),
                  ("Same, wrong", p["agree"]-p["both_correct"], "#738DA6"),
                  ("Different numbers", valid-p["agree"], "#AB481A"),
                  ("One or both missing", n-valid, "#9FA9B1")]
    for i, (label, count, color) in enumerate(categories):
        y = .566 - i*.103
        fig.add_artist(Rectangle((.552, y-.014), .012, .028, fc=color, transform=fig.transFigure))
        fig.text(.58, y, label, size=11.5, color=INK, va="center")
        fig.text(.853, y, f"{count:,}", size=12, ha="right", weight="bold", color=INK, va="center")
        fig.text(.95, y, f"{count/n:.1%}", size=11.5, ha="right", color=MUTED, va="center")
    fig.text(.55, .108, f"Agreement overall   {p['agree']/n:.1%}", size=13, weight="bold", color=INK)
    finish(fig, folder, "stability")


def inference(folder, summary, meta):
    with (folder / "timing.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    models = summary["models"]
    rounds = sorted({int(row["block"]) for row in rows})
    tokens = meta["config"]["performance"]["tokens"]
    fig = canvas("Single-request performance",
                 f"{tokens} generated tokens per trial   /   Dots show individual trials."
                 " Lines connect the medians for each round.", 4.65)
    for col, model in enumerate(models):
        fig.text(.756+.12*col, .925, model, va="center", color=COLORS[col], weight="bold", size=12)
    for i, (key, label, scale) in enumerate([
            ("prompt_per_second", "Prompt · tokens/s", 1),
            ("predicted_per_second", "Decode · tokens/s", 1),
            ("latency_ms", "End to end · seconds", .001)]):
        ax = fig.add_axes([.072+i*.322, .18, .247, .49])
        top = max(float(r[key]) for r in rows) * scale
        ax.set_ylim(0, top * 1.12)
        ax.set_xlim(.7, len(rounds)+.3)
        ax.set_xticks([b+1 for b in rounds])
        ax.set_xlabel("Round", labelpad=5, color=MUTED, size=10.5)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="y", color=GRID, lw=.85)
        ax.tick_params(length=0, labelcolor=MUTED, labelsize=10, pad=5)
        ax.spines[:].set_visible(False)
        ax.set_title(label, fontsize=11.5, weight="bold", color=INK, pad=10, loc="left")
        for model, color, offset in zip(models, COLORS, [-.045, .045]):
            centers = []
            for b in rounds:
                values = [float(r[key])*scale for r in rows
                          if r["model"] == model and int(r["block"]) == b]
                centers.append(median(values))
                ax.scatter([b+1+offset]*len(values), values, s=33, color=color, alpha=.68,
                           linewidth=.5, edgecolor="white", zorder=3)
            ax.plot([b+1+offset for b in rounds], centers, color=color, lw=2, zorder=2)
    finish(fig, folder, "inference")


def workload(folder, summary, meta):
    with (folder / "answers.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    cfg = meta["config"]
    limit = cfg["max_tokens"]
    fig = canvas("How much work did each model do?",
                 f"{len(rows):,} questions per model   /   {cfg['slots']} concurrent slots"
                 f"   /   Natural stopping, up to {limit} generated tokens", 4.7)
    ax = fig.add_axes([.09, .185, .44, .54])
    baseline(ax, limit)
    ax.set_xticks([0, limit//4, limit//2, 3*limit//4, limit])
    ax.set_yticks(range(0, 101, 25), [f"{i}%" for i in range(0, 101, 25)])
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, lw=.85)
    ax.set_xlabel("Generated tokens", color=MUTED, labelpad=6)
    ax.set_title("Responses finished by each token count", loc="left", size=11.5,
                 color=INK, weight="bold", pad=10)
    labels = ["Mean length", "Hit a limit", "Evaluation time"]
    for j, label in enumerate(labels):
        fig.text(.586, .565-j*.145, label, size=11.2, color=MUTED, va="center")
    for col, ((model, stats), color) in enumerate(zip(summary["models"].items(), COLORS)):
        lengths = sorted(int(r[f"{model}_tokens"]) for r in rows
                         if r[f"{model}_method"] not in ("truncated", "timeout"))
        ax.step([0, *lengths, limit], [0, *[100*i/len(rows) for i in range(1, len(lengths)+1)],
                                      100*len(lengths)/len(rows)], color=color, lw=2.3, where="post")
        x = .813 + col*.135
        fig.text(x, .705, model, color=color, size=12, ha="right", weight="bold")
        seconds = stats["evaluation_s"]
        mean = stats["mean_tokens"]
        values = [f"{mean:.1f} tok" if mean else "N/A",
                  f"{stats['methods'].get('truncated', 0)/len(rows):.1%}",
                  f"{seconds/60:.1f} min" if seconds else "N/A"]
        for j, value in enumerate(values):
            fig.text(x, .565-j*.145, value, size=11.5, ha="right", va="center",
                     weight="bold", color=color)
    fig.text(.586, .122, "Startup and warm-up excluded.", color=MUTED, size=10.5)
    finish(fig, folder, "workload")

def plot(folder, summary):
    meta = load(folder / "metadata.json")
    tradeoffs(folder, summary)
    stability(folder, summary)
    inference(folder, summary, meta)
    workload(folder, summary, meta)
