#!/usr/bin/env python3
"""
Run the standalone adaptive POD-ROM benchmark on several fine grids, then
assemble comparable CSV/JSON tables and plots.

Expected single-grid benchmark:
    src/experiments/run_adaptive_rom_scaling.py

The benchmark must accept the single-grid CLI options and write:
    <out>/<nx>x<ny>/scaling_metrics.json

Example:
    python src/experiments/compare_adaptive_rom_scaling.py

Each grid is run in a separate process to keep JAX compilation/cache state
and memory use more predictable.

Timing interpretation:
- FOM prediction: reference trajectory generation runtime.
- Adaptive prediction: adaptive ROM rollout runtime, including enrichment.
- Fixed prediction: fixed ROM rollout runtime.
- FOM train + predict: fine FOM training and reference prediction.
- Adaptive FOM-generation + prediction: fine FOM training trajectory
  generation plus adaptive ROM rollout. This does not include a separately
  measured POD/ROM setup time, because the single-grid benchmark does not
  currently time that phase independently.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_GRIDS = [(96, 72), (192, 144), (384, 288)]


def parse_grids(value: str):
    grids = []
    for item in value.split(","):
        item = item.strip().lower().replace("*", "x")
        try:
            nx_s, ny_s = item.split("x", 1)
            nx, ny = int(nx_s), int(ny_s)
        except Exception as exc:
            raise argparse.ArgumentTypeError(
                f"Invalid grid '{item}'. Use e.g. 96x72,192x144"
            ) from exc
        if nx < 24 or ny < 24:
            raise argparse.ArgumentTypeError(
                "Both grid dimensions must be at least 24."
            )
        grids.append((nx, ny))
    if not grids:
        raise argparse.ArgumentTypeError("At least one grid is required.")
    if len(set(grids)) != len(grids):
        raise argparse.ArgumentTypeError("Grid list contains duplicates.")
    return grids


def read_metrics(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def number(data, key):
    value = data.get(key)
    try:
        value = float(value)
        return value if math.isfinite(value) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def safe_ratio(numerator, denominator):
    if (
        math.isfinite(numerator)
        and math.isfinite(denominator)
        and denominator > 0
    ):
        return numerator / denominator
    return float("nan")


def make_row(nx, ny, metrics):
    training_fom = number(metrics, "training_fom_runtime_seconds")
    prediction_fom = number(metrics, "reference_fom_runtime_seconds")
    adaptive_prediction = number(metrics, "adaptive_runtime_seconds")
    fixed_prediction = number(metrics, "fixed_runtime_seconds")

    fom_total = training_fom + prediction_fom
    adaptive_generation_plus_prediction = training_fom + adaptive_prediction

    return {
        "grid": f"{nx}x{ny}",
        "nx": nx,
        "ny": ny,
        "velocity_dofs": 2 * nx * ny,
        "training_fom_seconds": training_fom,
        "fom_prediction_seconds": prediction_fom,
        "fom_training_plus_prediction_seconds": fom_total,
        "adaptive_rom_prediction_seconds": adaptive_prediction,
        "fixed_rom_prediction_seconds": fixed_prediction,
        "adaptive_fom_generation_plus_prediction_seconds":
            adaptive_generation_plus_prediction,
        "adaptive_prediction_speedup_vs_fom": safe_ratio(
            prediction_fom, adaptive_prediction
        ),
        "fixed_prediction_speedup_vs_fom": safe_ratio(
            prediction_fom, fixed_prediction
        ),
        "generation_plus_prediction_speedup": safe_ratio(
            fom_total, adaptive_generation_plus_prediction
        ),
        "adaptive_final_error": number(metrics, "final_adaptive_error"),
        "fixed_rom_final_error": number(metrics, "final_fixed_error"),
        "adaptive_max_error": number(metrics, "max_adaptive_error"),
        "fixed_rom_max_error": number(metrics, "max_fixed_error"),
        "initial_rank": number(metrics, "initial_rank"),
        "final_rank": number(metrics, "final_rank"),
        "enrichment_events": len(metrics.get("enrichment_events", [])),
        "training_duration_seconds": number(
            metrics, "training_duration_seconds"
        ),
        "prediction_duration_seconds": number(
            metrics, "prediction_duration_seconds"
        ),
        "training_snapshot_count": number(
            metrics, "training_snapshot_count"
        ),
    }


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_prediction_runtime(rows, out):
    labels = [r["grid"] for r in rows]
    x = list(range(len(rows)))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    series = [
        ("Fine FOM reference", "fom_prediction_seconds"),
        ("Adaptive ROM (incl. enrichment)", "adaptive_rom_prediction_seconds"),
        ("Fixed ROM", "fixed_rom_prediction_seconds"),
    ]
    for i, (label, key) in enumerate(series):
        ax.bar(
            [v + (i - 1) * width for v in x],
            [r[key] for r in rows],
            width,
            label=label,
        )
    ax.set_xticks(x, labels)
    ax.set_xlabel("Fine grid")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("Prediction runtime by grid resolution")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "01_prediction_runtime.png", dpi=220)
    plt.close(fig)


def plot_generation_plus_prediction(rows, out):
    labels = [r["grid"] for r in rows]
    x = list(range(len(rows)))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(
        [v - width / 2 for v in x],
        [r["fom_training_plus_prediction_seconds"] for r in rows],
        width,
        label="FOM: training + reference prediction",
    )
    ax.bar(
        [v + width / 2 for v in x],
        [r["adaptive_fom_generation_plus_prediction_seconds"] for r in rows],
        width,
        label="FOM training generation + adaptive prediction",
    )
    ax.set_xticks(x, labels)
    ax.set_xlabel("Fine grid")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("FOM generation and prediction costs")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "02_generation_plus_prediction.png", dpi=220)
    plt.close(fig)


def plot_errors(rows, out):
    labels = [r["grid"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        labels, [r["adaptive_final_error"] for r in rows],
        marker="o", linewidth=2, label="Adaptive ROM",
    )
    ax.plot(
        labels, [r["fixed_rom_final_error"] for r in rows],
        marker="s", linewidth=2, label="Fixed ROM",
    )
    ax.set_xlabel("Fine grid")
    ax.set_ylabel("Final relative error")
    ax.set_title("Final prediction error across grid resolutions")
    ax.legend()
    ax.grid(alpha=0.25)
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(out / "03_final_error.png", dpi=220)
    plt.close(fig)


def plot_speedups(rows, out):
    labels = [r["grid"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        labels, [r["adaptive_prediction_speedup_vs_fom"] for r in rows],
        marker="o", linewidth=2, label="Adaptive prediction speedup",
    )
    ax.plot(
        labels, [r["fixed_prediction_speedup_vs_fom"] for r in rows],
        marker="s", linewidth=2, label="Fixed prediction speedup",
    )
    ax.plot(
        labels, [r["generation_plus_prediction_speedup"] for r in rows],
        marker="^", linewidth=2,
        label="FOM generation + prediction comparison",
    )
    ax.axhline(1.0, linestyle="--", linewidth=1, label="Equal runtime")
    ax.set_xlabel("Fine grid")
    ax.set_ylabel("Speedup ratio (greater than 1 means ROM path is faster)")
    ax.set_title("ROM speedup across grid resolutions")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "04_speedup.png", dpi=220)
    plt.close(fig)


def plot_rank(rows, out):
    labels = [r["grid"] for r in rows]
    x = list(range(len(rows)))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(
        [v - width / 2 for v in x],
        [r["initial_rank"] for r in rows],
        width, label="Initial rank",
    )
    ax.bar(
        [v + width / 2 for v in x],
        [r["final_rank"] for r in rows],
        width, label="Final rank",
    )
    ax.set_xticks(x, labels)
    ax.set_xlabel("Fine grid")
    ax.set_ylabel("ROM basis rank")
    ax.set_title("Basis growth and enrichment")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    for i, row in enumerate(rows):
        if math.isfinite(row["final_rank"]):
            ax.text(
                i + width / 2, row["final_rank"],
                f'  {int(row["enrichment_events"])} events',
                va="bottom", fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(out / "05_rank_and_enrichment.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run and compare standalone adaptive POD-ROM benchmarks "
            "across multiple fine-grid resolutions."
        )
    )
    parser.add_argument(
        "--benchmark-script",
        type=Path,
        default=Path("src/experiments/run_adaptive_rom_scaling.py"),
        help="Path to the single-grid adaptive POD-ROM benchmark.",
    )
    parser.add_argument(
        "--grids", type=parse_grids, default=DEFAULT_GRIDS,
        help="Comma-separated grids, e.g. 96x72,192x144,384x288",
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("figures/adaptive_rom_grid_scaling"),
    )
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--training-duration", type=float, default=2.0)
    parser.add_argument("--prediction-duration", type=float, default=6.0)
    parser.add_argument("--training-save-every", type=int, default=5)
    parser.add_argument("--window-steps", type=int, default=20)
    parser.add_argument("--check-every", type=int, default=5)
    parser.add_argument("--cooldown-steps", type=int, default=20)
    parser.add_argument("--threshold-factor", type=float, default=1.5)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--pod-tolerance", type=float, default=1e-4)
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Reuse per-grid scaling_metrics.json files if present.",
    )
    args = parser.parse_args()

    benchmark = args.benchmark_script.resolve()
    if not benchmark.is_file():
        parser.error(
            f"Benchmark script not found: {benchmark}. "
            "Pass its actual path with --benchmark-script."
        )
    if args.dt <= 0:
        parser.error("--dt must be positive.")
    if args.training_duration <= 0 or args.prediction_duration <= 0:
        parser.error("Training and prediction durations must be positive.")
    if args.training_save_every < 1:
        parser.error("--training-save-every must be positive.")
    if args.window_steps < 1:
        parser.error("--window-steps must be positive.")
    if args.check_every < 1:
        parser.error("--check-every must be positive.")
    if args.cooldown_steps < 0:
        parser.error("--cooldown-steps cannot be negative.")
    if args.pod_tolerance <= 0:
        parser.error("--pod-tolerance must be positive.")
    if args.threshold_factor <= 0:
        parser.error("--threshold-factor must be positive.")
    if args.tau is not None and args.tau <= 0:
        parser.error("--tau must be positive when supplied.")

    training_steps = round(args.training_duration / args.dt)
    prediction_steps = round(args.prediction_duration / args.dt)
    if not math.isclose(training_steps * args.dt, args.training_duration):
        parser.error("--training-duration must be an integer multiple of --dt.")
    if not math.isclose(prediction_steps * args.dt, args.prediction_duration):
        parser.error("--prediction-duration must be an integer multiple of --dt.")
    if training_steps % args.training_save_every != 0:
        parser.error(
            "Training steps must be divisible by --training-save-every."
        )

    args.out.mkdir(parents=True, exist_ok=True)
    runs_root = args.out / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    metrics_by_grid = {}
    for nx, ny in args.grids:
        grid = f"{nx}x{ny}"
        grid_dir = runs_root / grid
        metrics_path = grid_dir / "scaling_metrics.json"

        if args.skip_existing and metrics_path.is_file():
            print(f"\n[SKIP] Reusing existing result for {grid}")
            metrics_by_grid[grid] = read_metrics(metrics_path)
            continue

        grid_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, str(benchmark),
            "--nx", str(nx),
            "--ny", str(ny),
            "--dt", str(args.dt),
            "--training-duration", str(args.training_duration),
            "--prediction-duration", str(args.prediction_duration),
            "--training-save-every", str(args.training_save_every),
            "--window-steps", str(args.window_steps),
            "--check-every", str(args.check_every),
            "--cooldown-steps", str(args.cooldown_steps),
            "--threshold-factor", str(args.threshold_factor),
            "--pod-tolerance", str(args.pod_tolerance),
            "--out", str(runs_root),
        ]
        if args.tau is not None:
            cmd.extend(["--tau", str(args.tau)])

        log_path = grid_dir / "benchmark.log"
        print(f"\n===== Running {grid} =====")
        print(" ".join(cmd))
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, text=True
            )

        if completed.returncode != 0:
            raise RuntimeError(
                f"Benchmark failed for {grid} (exit {completed.returncode}). "
                f"See log: {log_path}"
            )
        if not metrics_path.is_file():
            raise FileNotFoundError(
                f"Expected metrics file was not created: {metrics_path}. "
                "Check the benchmark's --out handling."
            )

        metrics_by_grid[grid] = read_metrics(metrics_path)
        print(f"Completed {grid}; log: {log_path}")

    rows = [
        make_row(nx, ny, metrics_by_grid[f"{nx}x{ny}"])
        for nx, ny in args.grids
    ]

    write_csv(args.out / "grid_scaling_summary.csv", rows)
    with (args.out / "grid_scaling_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "configuration": {
                    "grids": [f"{nx}x{ny}" for nx, ny in args.grids],
                    "dt": args.dt,
                    "training_duration_seconds": args.training_duration,
                    "prediction_duration_seconds": args.prediction_duration,
                    "training_save_every": args.training_save_every,
                    "window_steps": args.window_steps,
                    "check_every": args.check_every,
                    "cooldown_steps": args.cooldown_steps,
                    "threshold_factor": args.threshold_factor,
                    "tau": args.tau,
                    "pod_tolerance": args.pod_tolerance,
                },
                "timing_note": (
                    "The adaptive generation-plus-prediction figure includes "
                    "fine FOM training trajectory generation and adaptive "
                    "rollout, but not a separately measured POD/ROM setup time."
                ),
                "results": rows,
            },
            f, indent=2, allow_nan=True,
        )

    plot_prediction_runtime(rows, args.out)
    plot_generation_plus_prediction(rows, args.out)
    plot_errors(rows, args.out)
    plot_speedups(rows, args.out)
    plot_rank(rows, args.out)

    print("\n===== COMBINED ADAPTIVE POD-ROM GRID-SCALING TABLE =====")
    print(
        f"{'Grid':>10} {'DOFs':>10} {'FOM pred (s)':>14} "
        f"{'Adaptive (s)':>14} {'Fixed (s)':>12} "
        f"{'Adapt. error':>14} {'Fixed error':>13}"
    )
    for row in rows:
        print(
            f"{row['grid']:>10} {row['velocity_dofs']:>10d} "
            f"{row['fom_prediction_seconds']:>14.4f} "
            f"{row['adaptive_rom_prediction_seconds']:>14.4f} "
            f"{row['fixed_rom_prediction_seconds']:>12.4f} "
            f"{row['adaptive_final_error']:>14.4e} "
            f"{row['fixed_rom_final_error']:>13.4e}"
        )

    print(f"\nCombined CSV, JSON and plots saved in: {args.out.resolve()}")
    print(
        "Per-grid metrics, logs and benchmark outputs are in: "
        f"{runs_root.resolve()}"
    )


if __name__ == "__main__":
    main()
