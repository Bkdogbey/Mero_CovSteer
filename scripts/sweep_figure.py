"""Recreate the report's two-panel passage-width figure from saved results.

Uses results/width_sweep.json. No MOSEK license or reoptimization is needed.
The R3 count is a number of assigned transitions, not physical residence time.

Run from the repository root:
    python -m scripts.sweep_figure
    python -m scripts.sweep_figure --output results/sweep_report.pdf
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results" / "width_sweep.json"


def make_figure(data):
    """Return the report-style cost and schedule/speed figure."""
    upper = sorted((row for row in data["upper"] if row["feasible"]),
                   key=lambda row: row["width"])
    if not upper:
        raise ValueError("No feasible upper-route solutions in sweep data.")
    required = ("width", "J", "J_cov", "pairs_in_slit", "peak_vx")
    for row in upper:
        missing = [name for name in required if row.get(name) is None]
        if missing:
            raise ValueError(f"Missing sweep values at width {row['width']}: {missing}")

    widths = [row["width"] for row in upper]
    blue, orange, dark = "#2B5F9E", "#E76F1B", "#14213D"
    fig, (ax_cost, ax_speed) = plt.subplots(
        1, 2, figsize=(10.2, 3.2), layout="constrained"
    )

    ax_cost.plot(widths, [row["J"] for row in upper], "o-",
                 color=blue, linewidth=1.8, markersize=4, label="Upper: total cost")
    ax_cost.plot(widths, [row["J_cov"] for row in upper], "s--",
                 color="#7F97B0", linewidth=1.5, markersize=3.5,
                 label=r"Upper: $J_{\mathrm{fb}}$")
    ax_cost.axhline(data["lower"]["J"], color=orange, linestyle="--",
                    linewidth=1.6, label="Lower: total cost")
    ax_cost.set(xlim=(0.145, 0.515), ylim=(0.25, 1800),
                xlabel=r"Upper-passage width $w$", ylabel="Expected control cost")
    ax_cost.set_yscale("log")
    ax_cost.grid(alpha=0.20)
    ax_cost.legend(frameon=False, fontsize=7.5, loc="center right")

    ax_speed.plot(widths, [row["peak_vx"] for row in upper], "o-",
                  color=dark, linewidth=1.7, markersize=4)
    ax_speed.set(xlim=(0.145, 0.515), ylim=(3.0, 11.8),
                 xlabel=r"Upper-passage width $w$",
                 ylabel=r"Peak mean $v_x$ (m/s)")
    ax_speed.grid(alpha=0.20)
    ax_regions = ax_speed.twinx()
    counts = [row["pairs_in_slit"] for row in upper]
    ax_regions.step(widths, counts, where="mid", color=orange, linewidth=1.8)
    ax_regions.plot(widths, counts, "s", color=orange, markersize=3.8)
    ax_regions.set(ylim=(0.5, 4.5),
                   ylabel=r"Assigned $\mathcal{R}_3$ transitions")
    ax_regions.set_yticks((1, 2, 3, 4))

    ax_cost.set_title("(a) Control cost", fontsize=9, pad=6)
    ax_speed.set_title("(b) Route schedule and speed", fontsize=9, pad=6)
    # Width 0.15 has no returned solution. Do not extrapolate infeasibility.
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH,
                        help="Saved width sweep JSON (default: results/width_sweep.json)")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "sweep_report.png",
                        help="Output figure (.png or .pdf)")
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    fig = make_figure(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
