"""Plotting and visualization utilities for evaluation benchmarks."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_win_rate_heatmap(
    matrix_df: pd.DataFrame,
    output_path: str | Path = "evaluation/win_rates.png",
) -> None:
    """Plot and save a seaborn heatmap of the round-robin win-rate matrix."""
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(matrix_df, annot=True, fmt=".2f", cmap="Blues", cbar=True, vmin=0.0, vmax=1.0)
    plt.title("PTCG Agent Tournament: Win-Rate Matrix (Row vs. Column)")
    plt.xlabel("Opponent Agent")
    plt.ylabel("Player Agent")
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Heatmap saved to {out}")


def plot_decision_times(
    time_dict: dict[str, list[float]],
    output_path: str | Path = "evaluation/inference_times.png",
    unit_label: str = "ms",
) -> None:
    """Plot bar chart of per-move decision-time distributions across agents."""
    plt.figure(figsize=(7, 4))
    agents = list(time_dict.keys())
    means = [float(np.mean(time_dict[a])) if time_dict[a] else 0.0 for a in agents]
    stds = [float(np.std(time_dict[a])) if time_dict[a] else 0.0 for a in agents]

    palette = ["gray", "teal", "coral", "slateblue"][: len(agents)]
    plt.bar(agents, means, yerr=stds, capsize=5, color=palette)
    plt.ylabel(f"Average Inference Time per Move ({unit_label})")
    plt.title("Decision-Time Trade-off per Agent Architecture")
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Inference times plot saved to {out}")


if __name__ == "__main__":
    dummy_df = pd.DataFrame(
        [[0.50, 0.20, 0.15, 0.10],
         [0.80, 0.50, 0.45, 0.40],
         [0.85, 0.55, 0.50, 0.48],
         [0.90, 0.60, 0.52, 0.50]],
        index=["Random", "Heuristic", "Search", "RL"],
        columns=["Random", "Heuristic", "Search", "RL"],
    )
    plot_win_rate_heatmap(dummy_df)
