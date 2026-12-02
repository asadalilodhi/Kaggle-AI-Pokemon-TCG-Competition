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


def plot_training_curves(runs_dir: str | Path = "runs", output_path: str | Path = "evaluation/rl_ablation.png") -> None:
    """Sparse vs shaped reward: mean across seeds with min-max band."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    panels = [("eval_heuristic", "Greedy win rate vs Heuristic"),
              ("eval_random", "Greedy win rate vs Random"),
              ("train_win_rate", "Training win rate (mixed opponents)")]
    for reward, color in (("shaped", "teal"), ("sparse", "coral")):
        logs = [pd.read_csv(p) for p in sorted(Path(runs_dir).glob(f"{reward}_seed*/log.csv"))]
        if not logs:
            continue
        for ax, (col, title) in zip(axes, panels):
            values = pd.concat([x.set_index("episode")[col] for x in logs], axis=1)
            ax.plot(values.index, values.mean(axis=1), color=color, label=f"{reward} (n={len(logs)} seeds)")
            ax.fill_between(values.index, values.min(axis=1), values.max(axis=1), color=color, alpha=0.2)
            ax.set(title=title, xlabel="Training games", ylim=(0, 1))
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Training curves saved to {output_path}")


if __name__ == "__main__":
    plot_training_curves()
