"""Redraw selected comparisons from the published aggregate tables."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from verify import gains, read

INK, BLUE, RED, GREY = "#142E44", "#116B85", "#B04D2B", "#637B8A"
mpl.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#A7B9C5",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.color": INK, "ytick.color": INK, "ytick.major.size": 0, "axes.labelpad": 10,
    "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    "svg.hashsalt": "state-capacity-profiles", "axes.titleweight": "bold",
})


def panels(title, subtitle, count=1, height=4.45):
    fig, axes = plt.subplots(1, count, figsize=(11, height), squeeze=False)
    fig.subplots_adjust(left=.105, right=.966, bottom=.86 / height,
                        top=1 - 1.33 / height, wspace=.34)
    fig.text(.035, 1 - .36 / height, title, fontsize=18, weight="bold")
    fig.text(.036, 1 - .69 / height, subtitle, color=GREY, fontsize=11)
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E5EDF1")
    return fig, axes[0]


def memory():
    rows = {r["family"]: r for r in read("human/primary")}
    fig, axes = panels("Starting from the same score",
                       "Digit span and higher-load accuracy at the first visit  /  "
                       "Change in forecast error at the next visit", 2, 3.72)
    for ax, key, sign, title, label, colour, limits, ticks, digits in zip(
            axes, ("E3", "E4"), (1, -1), ("Higher-load accuracy", "Retest error"),
            ("Change per SD of digit span (pp)", "RMSE with both measures − history alone (pp)"),
            (BLUE, RED), ((-.5, 3.08), (-.1, .61)), ([0, 1, 2, 3], [0, .2, .4, .6]), (2, 3)):
        r = rows[key]
        x, lo, hi = (sign * 100 * float(r[k]) for k in ("estimate", "lower", "upper"))
        ax.set(xlim=limits, ylim=(-.55, .8), yticks=[], xticks=ticks, xlabel=label)
        ax.set_title(f"{title}   ·   n = {r['n']}", loc="left")
        ax.axvline(0, color=GREY, ls="--", lw=1)
        ax.plot([lo, hi], [0, 0], color=colour, lw=3, marker="|", ms=13)
        ax.plot(x, 0, "o", ms=11, color=colour, mec="white")
        ax.text(x, .25, f"{x:+.{digits}f}", color=colour, weight="bold",
                ha="center", fontsize=15)
    fig.text(.036, .04, "Lines show 95% intervals. Positive values indicate higher accuracy "
             "on the left and greater error on the right.", fontsize=10, color=GREY)
    return fig


def decoding():
    fig, (ax,) = panels("Does intervention decoding transfer?",
                        "Single-task networks  /  indirect features  /  ten seeds")
    data = read("networks/decoding")
    tasks = ["nback", "go_nogo", "context_xor"]
    for fold, dy, colour, label in (("seed", .12, BLUE, "Held-out seed"),
                                    ("task", -.12, RED, "Held-out task")):
        by_task = {r["task"]: r for r in data if r["fold"] == fold}
        for i, t in enumerate(tasks):
            x, lo, hi = [100 * float(by_task[t][k]) for k in ("mean", "lo", "hi")]
            ax.hlines(i + dy, lo, hi, color=colour, lw=2)
            ax.plot(x, i + dy, "o", color=colour, label=label if i == 0 else None)
            ax.text(hi + .25, i + dy, f"{x:.1f}%", va="center", color=colour)
    ax.set_yticks(range(3), ["n-back", "Go/no-go", "Context XOR"])
    fig.subplots_adjust(left=.15)
    ax.axvline(50, color=GREY, ls="--", lw=1)
    ax.set(xlim=(48.5, 62), ylim=(-.5, 2.5), xlabel="Balanced accuracy (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(.21, 1))
    return fig


def withdrawal():
    rows = read("networks/replay")
    fig, (ax,) = panels("Damage and recovery across widths",
                        "Loss differences on the same inputs  /  larger values indicate more damage or more recovery")
    for key, colour, name in (("D", BLUE, "Damage"), ("B", RED, "Withdrawal benefit"),
                              ("R", GREY, "Residual loss")):
        ax.plot([int(r["H"]) for r in rows], [float(r[key]) for r in rows],
                marker="o", color=colour, label=name, lw=2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([int(r["H"]) for r in rows], [r["H"] for r in rows])
    ax.set(xlabel="Hidden units", ylabel="Difference in NLL", ylim=(0, .26))
    ax.legend(loc="upper right")
    return fig


def external():
    fig, axes = panels("Matched scores and forecasts across experiments",
                       "Bars show marginal 95% intervals. Filled symbols mark Holm-adjusted P < 0.05 across 44 tests.",
                       2, 6.9)
    fig.subplots_adjust(left=.13, wspace=.45)
    for ax, key, title, label in zip(axes, ("V1", "V5"), ("Matched scores", "Later accuracy"),
                                     ("Hard-trial accuracy (pp per SD)", "Reduction in RMSE (pp)")):
        subset = [r for r in read("human/external") if r["test"] == key]
        ax.axvline(0, color=GREY, ls="--", lw=1)
        ax.set_yticks(range(len(subset)), [r["stream"] for r in subset])
        ax.set(ylim=(len(subset)-.5, -.5), xlabel=label)
        ax.set_title(title, loc="left")
        for i, r in enumerate(subset):
            if not r["effect"]:
                ax.text(.63, i, "No match", transform=ax.get_yaxis_transform(), va="center", color=GREY)
                continue
            x, lo, hi = [float(r[k]) for k in ("effect", "lo", "hi")]
            filled = float(r["holm"]) < .05
            ax.hlines(i, lo, hi, color=BLUE, lw=1.5)
            ax.plot(x, i, "o", mec=BLUE, mfc=BLUE if filled else "white", ms=7)
    return fig


def forecasts():
    rows = read("models/forecast")
    fig, axes = panels("What do models add to observed behaviour?",
                       "Experiments with a change in loss after Holm correction  /  denominator includes all estimable tasks",
                       2, 4.65)
    fig.subplots_adjust(left=.14, wspace=.52)
    for ax, endpoint, title in zip(axes, ("choiceNLL", "lateMAE"),
                                    ("Next choice  ·  NLL", "Later accuracy  ·  MAE")):
        ax.set_title(title, loc="left")
        ax.set(xlim=(0, 1.05), ylim=(-1, 1.62), xlabel="Fraction of experiments")
        ax.set_yticks([1, 0], ["Minitaur", "Centaur"])
        for y, size in ((1, "8"), (0, "70")):
            a, b, n = gains(rows, size, endpoint)
            for dy, k, label, colour in ((.17, a, "Lower loss", BLUE), (-.17, b, "Higher loss", RED)):
                ax.barh(y+dy, k/n, height=.26, color=colour, label=label if y else None)
                ax.text(k/n+.02, y+dy, f"{k}/{n}", va="center", color=colour, fontsize=10)
        ax.legend(loc="lower center", ncol=2, fontsize=9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--figure", type=int, choices=range(1, 6))
    parser.add_argument("--formats", nargs="+", default=["png"], choices=["png", "pdf", "svg"])
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for i, draw in enumerate((memory, decoding, withdrawal, external, forecasts), 1):
        if args.figure and i != args.figure:
            continue
        fig = draw()
        for ext in args.formats:
            path = args.output / f"Fig{i}.{ext}"
            metadata = {"pdf": {"CreationDate": None}, "svg": {"Date": None}, "png": {}}[ext]
            fig.savefig(path, dpi=160, metadata=metadata)
            print(path)
        plt.close(fig)


if __name__ == "__main__":
    main()
