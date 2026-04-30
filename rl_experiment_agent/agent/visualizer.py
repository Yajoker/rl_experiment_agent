from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class Visualizer:
    """Create static experiment figures."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_all(self, metrics: dict[str, Any], experiment_name: str) -> list[Path]:
        return [
            self.plot_reward_curve(metrics, experiment_name),
            self.plot_metric_bars(metrics, experiment_name),
        ]

    def plot_reward_curve(self, metrics: dict[str, Any], experiment_name: str) -> Path:
        rewards = [float(value) for value in metrics.get("reward_series", []) if value is not None]
        output_path = self.output_dir / f"{experiment_name}_reward_curve.png"

        fig, ax = plt.subplots(figsize=(9, 4.8), dpi=140)
        if rewards:
            ax.plot(range(1, len(rewards) + 1), rewards, color="#2563eb", linewidth=1.8)
            ax.set_xlabel("Episode")
            ax.set_ylabel("Reward")
        else:
            ax.text(0.5, 0.5, "No reward data", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_title(f"{experiment_name} reward curve")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)
        return output_path

    def plot_metric_bars(self, metrics: dict[str, Any], experiment_name: str) -> Path:
        output_path = self.output_dir / f"{experiment_name}_metric_bars.png"
        labels = ["success", "collision", "timeout"]
        values = [
            float(metrics.get("success_rate", 0.0) or 0.0),
            float(metrics.get("collision_rate", 0.0) or 0.0),
            float(metrics.get("timeout_rate", 0.0) or 0.0),
        ]
        colors = ["#16a34a", "#dc2626", "#f59e0b"]

        fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=140)
        ax.bar(labels, values, color=colors)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Rate")
        ax.set_title(f"{experiment_name} outcome rates")
        for index, value in enumerate(values):
            ax.text(index, min(value + 0.03, 0.98), f"{value:.1%}", ha="center")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)
        return output_path
