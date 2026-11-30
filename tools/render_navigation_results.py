"""Render README figures from archived TensorBoard runs or their checked-in snapshot.

Requires matplotlib; reading original logs also requires tensorboard.
Run from the repository root with --help for the three-log export options.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets"
SNAPSHOT = ASSETS / "navigation_results.json"
COLORS = ["#53738D", "#A9783E", "#278471"]
LABELS = ["InstinctMJ", "Uni-Perceptive / MuJoCo", "Uni-Perceptive / MJWarp"]
METRICS = {
    "reward": ("Train/mean_reward_0", "Train/mean_reward"),
    "std": ("Policy/mean_noise_std", "Policy/mean_std"),
    "fps": ("Perf/total_fps", "Perf/total_fps"),
    "length": ("Train/mean_episode_length", "Train/mean_episode_length"),
    "collection": ("Perf/collection_time", "Perf/collection_time"),
    "learning": ("Perf/learning_time", "Perf/learning_time"),
}


def read_run(root: Path, index: int) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(root), size_guidance={"scalars": 0}).Reload()
    tags = acc.Tags()["scalars"]
    values = {key: acc.Scalars(names[index != 0]) for key, names in METRICS.items()}

    def late(records):
        return [row.value for row in records if row.step > 4500]

    summary_path = root / "run_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    duration = summary.get("training_wall_time_sec")
    if duration is None:
        duration = acc.Scalars("Train/time/mean_reward_0")[-1].step
    term_sums = {
        tag.rsplit("/", 1)[-1]: sum(late(acc.Scalars(tag)))
        for tag in tags
        if tag.startswith("Episode_Termination/")
    }
    total = sum(term_sums.values())
    config_path = root / "run_config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    grid = [10, *range(50, 5000, 50), 4990]
    curves = {}
    for key in ("reward", "std", "fps", "length"):
        records = values[key]
        curves[key] = [min(records, key=lambda row: abs(row.step - step)).value for step in grid]
    return {
        "label": LABELS[index],
        "run": root.name,
        "seed": config.get("algo", {}).get("seed", 42 if index == 0 else 1),
        "final_checkpoint": "model_5000.pt" if index == 0 else "model_4999.pt",
        "physics": ["MuJoCo Warp / GPU", "MuJoCo / CPU", "MuJoCo Warp / GPU"][index],
        "controller": ["ONNX", "ONNX", "Torch MLP / GPU"][index],
        "summary": {
            "mean_fps": fmean(row.value for row in values["fps"]),
            "mean_collection": fmean(row.value for row in values["collection"]),
            "mean_learning": fmean(row.value for row in values["learning"]),
            "hours": duration / 3600,
            "late_reward": fmean(late(values["reward"])),
            "late_length": fmean(late(values["length"])),
            "late_std": fmean(late(values["std"])),
            "success_pct": 100 * term_sums["success"] / total,
            "collision_pct": 100 * term_sums["collision"] / total,
        },
        "iterations": grid,
        "curves": curves,
    }


def render(data: dict) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    runs = data["runs"]
    stats = [run["summary"] for run in runs]
    fig = plt.figure(figsize=(16, 8.6), facecolor="white")
    fig.text(0.03, 0.95, "G1 raycast navigation / training comparison", fontsize=20, weight="bold")
    fig.text(
        0.03,
        0.911,
        "256 environments × 24 steps × 5,000 PPO iterations = 30.72M environment steps",
        color="#4C5965",
        fontsize=11,
    )
    headlines = [
        (f"{stats[2]['mean_fps']:,.0f} env steps/s", "MJWarp mean logged throughput"),
        (f"{stats[2]['hours']:.1f} h", "MJWarp total training time"),
        (f"{stats[2]['success_pct']:.2f}%", "MJWarp late success fraction"),
        (f"{stats[2]['late_reward']:.2f}", "MJWarp late mean return"),
    ]
    for xpos, (value, label) in zip([0.03, 0.28, 0.53, 0.78], headlines):
        fig.text(xpos, 0.837, value, color=COLORS[2], fontsize=21, weight="bold")
        fig.text(xpos, 0.804, label, color="#4C5965", fontsize=10)
    rows = [
        ["Final checkpoint", *[run["final_checkpoint"] for run in runs]],
        ["Physics backend", *[run["physics"] for run in runs]],
        ["Low-level controller", *[run["controller"] for run in runs]],
        ["Seed", *[str(run["seed"]) for run in runs]],
        ["Late mean return", *[f"{s['late_reward']:.2f}" for s in stats]],
        ["Late success fraction", *[f"{s['success_pct']:.2f}%" for s in stats]],
        ["Late collision fraction", *[f"{s['collision_pct']:.2f}%" for s in stats]],
        ["Late episode length / env steps", *[f"{s['late_length']:.1f}" for s in stats]],
        ["Late action standard deviation", *[f"{s['late_std']:.2f}" for s in stats]],
        ["Mean logged throughput / env steps/s", *[f"{s['mean_fps']:,.0f}" for s in stats]],
        ["Mean collection time / s per iteration", *[f"{s['mean_collection']:.2f}" for s in stats]],
        ["Mean update time / s per iteration", *[f"{s['mean_learning']:.2f}" for s in stats]],
        ["Total training time / h", *[f"{s['hours']:.1f}" for s in stats]],
    ]
    ax = fig.add_axes([0.03, 0.15, 0.94, 0.60])
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Metric", *LABELS],
        cellLoc="right",
        colWidths=[0.34, 0.22, 0.22, 0.22],
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#E9EEF1" if row == 0 else ("#F3F5F6" if row % 2 else "white"))
        cell.get_text().set_ha("left" if col == 0 else "right")
        if row == 0:
            cell.get_text().set_weight("bold")
    fig.text(
        0.03,
        0.105,
        "Late = recorded iterations > 4,500. Success / collision fractions use termination counters.",
        fontsize=10,
        color="#4C5965",
    )
    fig.text(
        0.03,
        0.075,
        "Collision scope: InstinctMJ torso subtree; Uni-Perceptive whole body. Each series is one historical run.",
        fontsize=10,
        color="#4C5965",
    )
    fig.text(
        0.03,
        0.045,
        "Source: TensorBoard + run_summary.json, lyg2246, Oct 23 / Nov 10 / Nov 19, 2026.",
        fontsize=10,
        color="#4C5965",
    )
    fig.savefig(ASSETS / "navigation_results.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.6), facecolor="white")
    plots = [
        ("reward", "Training return", "Mean episode return"),
        ("std", "Policy action distribution", "Mean action standard deviation"),
        ("fps", "Logged training throughput", "Environment steps / s"),
        ("length", "Episode length", "Environment steps / episode"),
    ]
    for ax, (key, title, ylabel) in zip(axes.flat, plots):
        for run, color in zip(runs, COLORS):
            ax.plot(run["iterations"], run["curves"][key], label=run["label"], color=color, lw=1.6)
        ax.set(title=title, xlabel="PPO iteration", ylabel=ylabel, xlim=(0, 5000))
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.95)
    )
    fig.suptitle("G1 raycast navigation / training curves", fontsize=18, weight="bold", y=0.99)
    fig.text(
        0.05,
        0.02,
        "Source: same three historical TensorBoard runs. Nearest recorded points every 50 iterations; no smoothing.",
        fontsize=10,
        color="#4C5965",
    )
    fig.tight_layout(rect=(0.02, 0.05, 0.99, 0.9))
    fig.savefig(ASSETS / "navigation_training_curves.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logs",
        nargs=3,
        type=Path,
        metavar="RUN",
        help="InstinctMJ, Uni-Perceptive MuJoCo, Uni-Perceptive MJWarp run directories",
    )
    args = parser.parse_args()
    if args.logs:
        data = {
            "late_window": "iteration > 4500",
            "runs": [read_run(root, index) for index, root in enumerate(args.logs)],
        }
        SNAPSHOT.write_text(json.dumps(data, indent=2) + "\n")
    else:
        data = json.loads(SNAPSHOT.read_text())
    render(data)


if __name__ == "__main__":
    main()
