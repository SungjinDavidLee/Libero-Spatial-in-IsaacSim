#!/usr/bin/env python3
"""Generate GitHub-ready figures from the benchmark JSON artifacts.

The script deliberately uses relative paths so the visual package can be
reproduced after it is copied into a repository.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


TASK_DESCRIPTIONS = {
    0: "between plate and ramekin",
    1: "next to ramekin",
    2: "table center",
    3: "on cookie box",
    4: "inside top drawer",
    5: "on ramekin",
    6: "next to cookie box",
    7: "on stove",
    8: "next to plate",
    9: "on wooden cabinet",
}


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def prepare_output(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#d8dee4",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.8,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def make_success_rate(report: dict, output_dir: Path) -> None:
    overall = report["overall"]
    rows = report["per_task"]
    task_ids = [row["task_id"] for row in rows]
    rates = np.array([row["success_rate"] for row in rows]) * 100.0
    lower = np.array([row["success_rate_ci95"][0] for row in rows]) * 100.0
    upper = np.array([row["success_rate_ci95"][1] for row in rows]) * 100.0
    xerr = np.vstack((rates - lower, upper - rates))

    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    y = np.arange(len(task_ids))
    colors = ["#0f8b8d" if task_id == 6 else "#4c78a8" for task_id in task_ids]
    ax.barh(y, rates, color=colors, height=0.62, alpha=0.92)
    ax.errorbar(
        rates,
        y,
        xerr=xerr,
        fmt="none",
        ecolor="#263238",
        elinewidth=1.1,
        capsize=3,
        capthick=1.1,
    )
    ax.axvline(
        overall["success_rate"] * 100.0,
        color="#d1495b",
        linestyle="--",
        linewidth=1.4,
        label=f"Overall: {overall['success_rate'] * 100:.1f}%",
    )
    for index, value in enumerate(rates):
        ax.text(value + 1.2, index, f"{value:.1f}%", va="center", fontsize=9)
    ax.set_yticks(y, [f"Task {task_id}" for task_id in task_ids])
    ax.invert_yaxis()
    ax.set_xlim(0, max(65, float(upper.max()) + 7))
    ax.set_xlabel("Success rate (%)")
    ax.set_title("OpenVLA–LIBERO Spatial–Isaac Sim: task success rate", pad=28)
    ax.text(
        0.0,
        1.015,
        "n=50 episodes per task; whiskers show 95% binomial confidence intervals",
        transform=ax.transAxes,
        fontsize=9,
        color="#5c6770",
    )
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_figure(fig, output_dir / "task-success-rate.svg")


def classify_outcome(row: dict) -> str:
    if row.get("task_success") is True or row.get("category") == "success":
        return "Success"
    reason = (row.get("reason") or "").lower()
    if "lifted from or below" in reason:
        return "Lift/support"
    if "footprint is not within" in reason:
        return "Footprint"
    return "Placement/support"


def make_failure_breakdown(report: dict, summary: dict, output_dir: Path) -> None:
    task_ids = [row["task_id"] for row in report["per_task"]]
    categories = ["Success", "Placement/support", "Lift/support", "Footprint"]
    counts = {category: [] for category in categories}
    grouped = {task_id: {category: 0 for category in categories} for task_id in task_ids}
    for row in summary["rows"]:
        grouped[int(row["task_id"])][classify_outcome(row)] += 1
    for category in categories:
        counts[category] = [grouped[task_id][category] for task_id in task_ids]

    colors = {
        "Success": "#2a9d8f",
        "Placement/support": "#f4a261",
        "Lift/support": "#8064a2",
        "Footprint": "#e76f51",
    }
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    y = np.arange(len(task_ids))
    left = np.zeros(len(task_ids))
    for category in categories:
        values = np.array(counts[category])
        ax.barh(
            y,
            values,
            left=left,
            height=0.64,
            color=colors[category],
            label=category,
        )
        for index, (start, value) in enumerate(zip(left, values)):
            if value >= 3:
                text_color = "white" if category in {"Success", "Lift/support", "Footprint"} else "#263238"
                ax.text(
                    start + value / 2,
                    index,
                    str(int(value)),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=text_color,
                )
        left += values
    ax.set_yticks(y, [f"Task {task_id}" for task_id in task_ids])
    ax.invert_yaxis()
    ax.set_xlim(0, 50)
    ax.set_xlabel("Episodes (n=50 per task)")
    ax.set_title("Episode outcome composition by task", pad=28)
    ax.text(
        0.0,
        1.015,
        "Timeout is a failure subtype and is not counted as an additional outcome",
        transform=ax.transAxes,
        fontsize=9,
        color="#5c6770",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4, frameon=False)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    save_figure(fig, output_dir / "failure-breakdown-by-task.svg")


def normalize_columns(matrix: np.ndarray) -> np.ndarray:
    result = np.zeros_like(matrix, dtype=float)
    for column in range(matrix.shape[1]):
        values = matrix[:, column]
        minimum = values.min()
        maximum = values.max()
        if maximum == minimum:
            result[:, column] = 0.5
        else:
            result[:, column] = (values - minimum) / (maximum - minimum)
    return result


def annotate_heatmap(ax: plt.Axes, values: np.ndarray, labels: list[list[str]], color_values: np.ndarray) -> None:
    ax.imshow(color_values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            color = "white" if color_values[row, column] > 0.62 else "#263238"
            ax.text(column, row, labels[row][column], ha="center", va="center", fontsize=8, color=color)


def make_metric_heatmap(report: dict, summary: dict, output_dir: Path) -> None:
    rows = report["per_task"]
    task_ids = [row["task_id"] for row in rows]
    grouped: dict[int, list[dict]] = {task_id: [] for task_id in task_ids}
    for row in summary["rows"]:
        grouped[int(row["task_id"])].append(row)

    success_rates = np.array([row["success_rate"] * 100.0 for row in rows])
    ik_rates = np.array(
        [100.0 * sum(item.get("ik_failures", 0) > 0 for item in grouped[task_id]) / len(grouped[task_id]) for task_id in task_ids]
    )
    timeout_rates = np.array(
        [100.0 * sum(item.get("termination_reason") == "horizon_timeout" for item in grouped[task_id]) / len(grouped[task_id]) for task_id in task_ids]
    )
    rate_values = np.column_stack((success_rates, ik_rates, timeout_rates))
    rate_labels = [[f"{value:.0f}" for value in row] for row in rate_values]

    xy = np.array([np.mean([item["xy_error_m"] for item in grouped[task_id]]) for task_id in task_ids])
    vertical = np.array([np.mean([item["vertical_gap_m"] for item in grouped[task_id]]) for task_id in task_ids])
    steps = np.array([row["mean_applied_steps"] for row in rows])
    mean_values = np.column_stack((xy, vertical, steps))
    mean_labels = [[f"{value:.3f}" for value in row] for row in mean_values]
    mean_labels = [[f"{xy_value:.3f}", f"{vertical_value:+.3f}", f"{step_value:.0f}"] for xy_value, vertical_value, step_value in mean_values]

    fig, (ax_rate, ax_mean) = plt.subplots(
        1,
        2,
        figsize=(13.2, 5.8),
        gridspec_kw={"width_ratios": [1.0, 1.16]},
        sharey=True,
    )
    rate_colors = normalize_columns(rate_values)
    ax_rate.imshow(rate_colors, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    for row in range(rate_values.shape[0]):
        for column in range(rate_values.shape[1]):
            color = "white" if rate_colors[row, column] > 0.62 else "#263238"
            ax_rate.text(column, row, rate_labels[row][column], ha="center", va="center", fontsize=8, color=color)
    mean_colors = normalize_columns(mean_values)
    ax_mean.imshow(mean_colors, aspect="auto", cmap="Purples", vmin=0, vmax=1)
    for row in range(mean_values.shape[0]):
        for column in range(mean_values.shape[1]):
            color = "white" if mean_colors[row, column] > 0.62 else "#263238"
            ax_mean.text(column, row, mean_labels[row][column], ha="center", va="center", fontsize=8, color=color)

    for ax in (ax_rate, ax_mean):
        ax.set_yticks(np.arange(len(task_ids)), [f"Task {task_id}" for task_id in task_ids])
        ax.set_xticks(np.arange(3))
        ax.tick_params(axis="both", length=0)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    ax_rate.set_xticklabels(["Success %", "IK fail %", "Timeout %"], rotation=35, ha="right")
    ax_mean.set_xticklabels(["XY error (m)", "Vertical gap (m)", "Applied steps"], rotation=35, ha="right")
    ax_rate.set_title("Rates (%)\ncolor normalized by column")
    ax_mean.set_title("Task means\ncolor normalized by column")
    fig.suptitle("Task-level diagnostic heatmap", fontsize=15, y=1.02)
    fig.text(
        0.5,
        -0.01,
        "Cell text shows the raw value; darker cells indicate larger values within that column.",
        ha="center",
        fontsize=9,
        color="#5c6770",
    )
    fig.tight_layout()
    save_figure(fig, output_dir / "task-metric-heatmap.svg")


def make_xy_scatter(report: dict, summary: dict, output_dir: Path) -> None:
    rows = report["per_task"]
    task_ids = [row["task_id"] for row in rows]
    grouped: dict[int, list[dict]] = {task_id: [] for task_id in task_ids}
    for row in summary["rows"]:
        grouped[int(row["task_id"])].append(row)
    xy = np.array([np.mean([item["xy_error_m"] for item in grouped[task_id]]) for task_id in task_ids])
    success = np.array([row["success_rate"] * 100.0 for row in rows])
    ik_rate = np.array(
        [100.0 * sum(item.get("ik_failures", 0) > 0 for item in grouped[task_id]) / len(grouped[task_id]) for task_id in task_ids]
    )
    mean_steps = np.array([row["mean_applied_steps"] for row in rows])
    size = 60 + 220 * (mean_steps - mean_steps.min()) / max(1.0, mean_steps.max() - mean_steps.min())

    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    scatter = ax.scatter(
        xy,
        success,
        c=ik_rate,
        s=size,
        cmap="Oranges",
        vmin=0,
        vmax=100,
        edgecolors="#263238",
        linewidths=0.7,
        alpha=0.92,
    )
    for task_id, x_value, y_value in zip(task_ids, xy, success):
        ax.annotate(f"T{task_id}", (x_value, y_value), xytext=(6, 5), textcoords="offset points", fontsize=9)
    ax.axhline(report["overall"]["success_rate"] * 100.0, color="#d1495b", linestyle="--", linewidth=1.1)
    ax.set_xlabel("Mean final XY error (m)")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Task means: spatial error versus success rate", pad=28)
    ax.text(
        0.0,
        1.015,
        "Color = episodes with an IK failure; bubble size = mean applied steps",
        transform=ax.transAxes,
        fontsize=9,
        color="#5c6770",
    )
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    colorbar.set_label("IK-failure episodes (%)")
    ax.grid(True)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_figure(fig, output_dir / "xy-error-vs-success.svg")


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def make_camera_comparison(camera_pair: Path, libero_reference: Path, output_dir: Path) -> None:
    pair = Image.open(camera_pair).convert("RGB")
    reference = Image.open(libero_reference).convert("RGB")

    # These crops remove the viewer chrome from the supplied comparison images.
    raw = pair.crop((34, 70, 436, 358))
    sent = pair.crop((524, 70, 826, 358))
    reference = reference.crop((86, 30, 676, 620))

    canvas_width = 1290
    canvas_height = 480
    canvas = Image.new("RGB", (canvas_width, canvas_height), "#f6f8fa")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(25)
    body_font = load_font(17)
    small_font = load_font(14)
    labels = ["LIBERO reference", "Isaac Sim raw RGB", "OpenVLA sent RGB"]
    images = [reference, raw, sent]
    panel_width = 370
    panel_height = 300
    x_positions = [30, 460, 890]
    for x, label, image in zip(x_positions, labels, images):
        draw.text((x, 18), label, fill="#263238", font=title_font)
        fitted = ImageOps.contain(image, (panel_width, panel_height), method=Image.Resampling.LANCZOS)
        panel = Image.new("RGB", (panel_width, panel_height), "#ffffff")
        panel.paste(fitted, ((panel_width - fitted.width) // 2, (panel_height - fitted.height) // 2))
        canvas.paste(panel, (x, 58))
        draw.rectangle((x, 58, x + panel_width, 58 + panel_height), outline="#c8d0d8", width=2)

    draw.text((30, 390), "Server contract", fill="#263238", font=body_font)
    draw.text(
        (190, 390),
        "center_crop=True  |  square_crop=True  |  effective crop_area=0.35  |  output=224×224",
        fill="#4b5560",
        font=small_font,
    )
    draw.text(
        (30, 420),
        "Visual evidence from the supplied screenshots; use calibrated frame measurements for geometric conclusions.",
        fill="#5c6770",
        font=small_font,
    )
    canvas.save(output_dir / "camera-contract-comparison.png", format="PNG", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-json", type=Path, default=Path("data/benchmark_report.json"))
    parser.add_argument("--summary-json", type=Path, default=Path("data/summary.json"))
    parser.add_argument("--camera-pair", type=Path, default=Path("data/source_screenshots/isaac-camera-pair.png"))
    parser.add_argument("--libero-reference", type=Path, default=Path("data/source_screenshots/libero-reference.png"))
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    configure_matplotlib()
    prepare_output(args.output_dir)
    report = load_json(args.benchmark_json)
    summary = load_json(args.summary_json)
    make_success_rate(report, args.output_dir)
    make_failure_breakdown(report, summary, args.output_dir)
    make_metric_heatmap(report, summary, args.output_dir)
    make_xy_scatter(report, summary, args.output_dir)
    make_camera_comparison(args.camera_pair, args.libero_reference, args.output_dir)
    print(f"generated figures in {args.output_dir}")


if __name__ == "__main__":
    main()
