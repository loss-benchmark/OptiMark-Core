import tomllib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benchmark_core.optimization_engine.runner import BenchmarkResult

# Okabe-Ito, the standard colour-blind-safe qualitative set, chosen so figures
# stay readable in print.
#
# Eight colours is a hard limit: beyond eight series a line chart is unreadable
# regardless of palette, so the colours cycle and the line style changes with
# each cycle.
_OKABE_ITO_PALETTE = [
    "#000000",  # black
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
]

# Series are distinguished twice: by colour and by dash pattern. Colour is what
# disappears when a figure is printed in black and white, which is exactly where
# these plots are going.
_LINE_STYLES = ["-", "--", "-.", ":"]

_BEST_LOSSES_PATH = Path(__file__).with_name("best_losses.toml")

# Remaining part of the gap between the starting loss and the best known one, log-spaced from 79% down to 0.4%.
_ECDF_TARGETS = 10.0 ** (-np.arange(1, 25) / 10)


def _series_style(index: int) -> tuple:
    """Colour and dash pattern for the n-th series."""
    colour = _OKABE_ITO_PALETTE[index % len(_OKABE_ITO_PALETTE)]
    style = _LINE_STYLES[(index // len(_OKABE_ITO_PALETTE)) % len(_LINE_STYLES)]
    return colour, style


def _ecdf(result: BenchmarkResult, best_losses: dict) -> list[float]:
    """Percentage of targets reached so far at each measurement, empty without a best known loss."""
    best = best_losses.get(result.dataset_name, {}).get(result.model_name)
    if best is None or not result.loss_history or not result.loss_history[0] > best:
        return []
    remaining = (np.fmin.accumulate(result.loss_history) - best) / (result.loss_history[0] - best)
    return [float(100 * np.mean(r <= _ECDF_TARGETS)) for r in remaining]


def _combined_ecdf(results: dict[str, BenchmarkResult], best_losses: dict) -> dict[str, tuple]:
    """One ECDF per optimizer, averaged over all its runs that have a best known loss."""
    runs = {}
    for name, result in results.items():
        if curve := _ecdf(result, best_losses):
            optimizer = name.removeprefix(f"{result.model_name}_")
            runs.setdefault(optimizer, []).append((result.database_reaches_history, curve))

    combined = {}
    for optimizer, curves in runs.items():
        if len(curves) > 1:
            grid = np.unique(np.concatenate([x for x, _ in curves]))
            steps = [np.asarray(y)[np.searchsorted(x, grid, side="right") - 1] for x, y in curves]
            combined[optimizer] = (grid, np.mean(steps, axis=0), len(curves))
    return combined


class BenchmarkAnalyzer:
    """
    Creates plots from BenchmarkResult objects and benchmark CSV logs

    example run:
    python -m benchmark_core.optimization_engine.run_benchmark --dataset digits \
        --optimizer sgd --max-epochs 1 --max-gradients 100 --plot
    """

    def __init__(self, output_dir: str = "reports/model_analysis"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_results(self, results: dict[str, BenchmarkResult]) -> Path:
        run_dir = self.output_dir
        run_dir.mkdir(parents=True, exist_ok=True)

        styles = [_series_style(i) for i in range(len(results))]
        colors = [colour for colour, _ in styles]

        series_plots = [
            (
                "loss_vs_epoch.png",
                "Loss vs Epoch",
                "Loss",
                "Epoch",
                lambda r: r.epoch_history,
                lambda r: r.loss_history,
            ),
            (
                "loss_vs_db_reaches.png",
                "Loss vs DB Reaches",
                "Loss",
                "DB Reaches",
                lambda r: r.database_reaches_history,
                lambda r: r.loss_history,
            ),
            (
                "loss_vs_grads.png",
                "Loss vs Gradients",
                "Loss",
                "Gradients",
                lambda r: r.gradient_history,
                lambda r: r.loss_history,
            ),
            (
                "acc_vs_db_reaches.png",
                "Accuracy vs DB Reaches",
                "Accuracy (%)",
                "DB Reaches",
                lambda r: r.database_reaches_history,
                lambda r: r.accuracy_history,
            ),
            (
                "acc_vs_grads.png",
                "Accuracy vs Gradients",
                "Accuracy (%)",
                "Gradients",
                lambda r: r.gradient_history,
                lambda r: r.accuracy_history,
            ),
            (
                "acc_vs_epoch.png",
                "Accuracy vs Epoch",
                "Accuracy (%)",
                "Epoch",
                lambda r: r.epoch_history,
                lambda r: r.accuracy_history,
            ),
        ]

        best_losses = tomllib.loads(_BEST_LOSSES_PATH.read_text(encoding="utf-8"))
        for dataset, model in sorted({(r.dataset_name, r.model_name) for r in results.values()}):
            if model not in best_losses.get(dataset, {}):
                print(f"Error: no ECDF for {dataset}/{model}, its best known loss is missing in {_BEST_LOSSES_PATH}")
        if any(_ecdf(r, best_losses) for r in results.values()):
            series_plots.append(
                (
                    "ecdf_vs_db_reaches.png",
                    "ECDF of Targets vs DB Reaches",
                    "Targets Reached (%)",
                    "DB Reaches",
                    lambda r: r.database_reaches_history,
                    lambda r: _ecdf(r, best_losses),
                )
            )

        # (filename, title, ylabel, value_getter)
        bar_plots = [
            ("total_gradients.png", "Total Gradient Evaluations", "Gradients", lambda r: r.gradient_count),
            ("total_db_reaches.png", "Total Database Reaches", "Samples Processed", lambda r: r.database_reaches),
        ]

        # Default (light) style rather than dark_background: the plots are read
        # on a light page and printed on white paper.
        for filename, title, ylabel, xlabel, x_getter, y_getter in series_plots:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.set_xlabel(xlabel)
            for (name, result), (color, linestyle) in zip(results.items(), styles, strict=True):
                x = x_getter(result)
                y = y_getter(result)
                if x and y:
                    # Markers only when the series is short enough for them to
                    # mean anything; on a few thousand epochs they merge into a
                    # band and hide the curve.
                    marker = "o" if len(x) <= 60 else None
                    ax.plot(
                        x, y, marker=marker, markersize=4, label=name, color=color, linestyle=linestyle, linewidth=1.8
                    )
            ax.legend(frameon=False)
            ax.grid(alpha=0.25, linewidth=0.6)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            plt.tight_layout()
            plt.savefig(run_dir / filename, dpi=200, bbox_inches="tight")
            plt.close(fig)

        combined = _combined_ecdf(results, best_losses)
        if combined:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.set_title("ECDF of Targets vs DB Reaches, All Models")
            ax.set_ylabel("Targets Reached (%)")
            ax.set_xlabel("DB Reaches")
            for i, (name, (x, y, count)) in enumerate(combined.items()):
                color, linestyle = _series_style(i)
                ax.step(
                    x, y, where="post", label=f"{name} ({count} runs)", color=color, linestyle=linestyle, linewidth=1.8
                )
            ax.legend(frameon=False)
            ax.grid(alpha=0.25, linewidth=0.6)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            plt.tight_layout()
            plt.savefig(run_dir / "ecdf_combined.png", dpi=200, bbox_inches="tight")
            plt.close(fig)

        for filename, title, ylabel, value_getter in bar_plots:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            names = list(results.keys())
            values = [value_getter(r) for r in results.values()]
            ax.bar(names, values, color=colors, edgecolor="#333333", linewidth=0.6)
            ax.grid(alpha=0.25, axis="y", linewidth=0.6)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            plt.tight_layout()
            plt.savefig(run_dir / filename, dpi=200, bbox_inches="tight")
            plt.close(fig)

        print(f"Plots saved to: {run_dir}")
        return run_dir
