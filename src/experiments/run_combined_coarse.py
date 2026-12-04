#!/usr/bin/env python3
"""
Run the existing coarse-FOM-guided adaptive POD-ROM benchmark on several
fine grids, then assemble comparable CSV/JSON tables and plots.

Expected benchmark script (adjust with --benchmark-script if needed):
    src/experiments/benchmark_adaptive_scaling.py

The benchmark script must accept the arguments already used by the uploaded
single-grid script and write:
    <out>/<nx>x<ny>/scaling_metrics.json

Example:
    python src/experiments/compare_coarse_rom_scaling.py

This script deliberately runs each grid in a separate process. That keeps
JAX compilation/cache state and memory use more predictable.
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
        if nx <= 0 or ny <= 0:
            raise argparse.ArgumentTypeError("Grid dimensions must be positive.")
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


def make_row(nx, ny, metrics):
    training_fom = number(metrics, "training_fom_runtime_seconds")
    prediction_fom = number(metrics, "reference_fom_runtime_seconds")
    fom_total = training_fom + prediction_fom

    adaptive_online = number(metrics, "online_adaptive_total_seconds")
    adaptive_complete = number(metrics, "complete_adaptive_workflow_seconds")
    fixed_prediction = number(metrics, "fixed_rom_prediction_seconds")
    adaptive_prediction = number(metrics, "adaptive_rom_runtime_seconds")
    coarse_prediction = number(metrics, "coarse_fom_runtime_seconds")

    return {
        "grid": f"{nx}x{ny}",
        "nx": nx,
        "ny": ny,
        "velocity_dofs": 2 * nx * ny,
        "training_fom_seconds": training_fom,
        "fom_prediction_seconds": prediction_fom,
        "fom_training_plus_prediction_seconds": fom_total,
        "adaptive_rom_prediction_seconds": adaptive_prediction,
        "coarse_fom_prediction_seconds": coarse_prediction,
        "adaptive_online_total_seconds": adaptive_online,
        "fixed_rom_prediction_seconds": fixed_prediction,
        "adaptive_complete_workflow_seconds": adaptive_complete,
        "online_speedup_vs_fom": (
            prediction_fom / adaptive_online
            if adaptive_online > 0 and math.isfinite(prediction_fom) else float("nan")
        ),
        "end_to_end_speedup_vs_fom": (
            fom_total / adaptive_complete
            if adaptive_complete > 0 and math.isfinite(fom_total) else float("nan")
        ),
        "adaptive_final_error": number(metrics, "final_adaptive_error"),
        "fixed_rom_final_error": number(metrics, "final_fixed_error"),
        "initial_rank": number(metrics, "initial_rank"),
        "final_rank": number(metrics, "final_rank"),
        "enrichment_events": len(metrics.get("enrichment_events", [])),
        "offline_total_including_training_seconds": number(
            metrics, "offline_total_including_training_seconds"
        ),
        "prediction_duration_seconds": number(metrics, "prediction_duration_seconds"),
        "training_duration_seconds": number(metrics, "training_duration_seconds"),
    }


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_runtime_prediction(rows, out):
    labels = [r["grid"] for r in rows]
    x = list(range(len(rows)))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9, 5))
    series = [
        ("FOM prediction", "fom_prediction_seconds"),
        ("Adaptive online (coarse FOM + ROM)", "adaptive_online_total_seconds"),
        ("Fixed ROM prediction", "fixed_rom_prediction_seconds"),
    ]
    for i, (label, key) in enumerate(series):
        vals = [r[key] for r in rows]
        ax.bar([v + (i - 1) * width for v in x], vals, width, label=label)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Fine grid")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("Prediction cost by grid resolution")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "01_prediction_runtime.png", dpi=220)
    plt.close(fig)


def plot_end_to_end(rows, out):
    labels = [r["grid"] for r in rows]
    x = list(range(len(rows)))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([v - width / 2 for v in x],
           [r["fom_training_plus_prediction_seconds"] for r in rows],
           width, label="FOM: training + reference prediction")
    ax.bar([v + width / 2 for v in x],
           [r["adaptive_complete_workflow_seconds"] for r in rows],
           width, label="Adaptive workflow: offline + online")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Fine grid")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("End-to-end cost (including offline training)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "02_end_to_end_runtime.png", dpi=220)
    plt.close(fig)


def plot_errors(rows, out):
    labels = [r["grid"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(labels, [r["adaptive_final_error"] for r in rows],
            marker="o", linewidth=2, label="Adaptive ROM")
    ax.plot(labels, [r["fixed_rom_final_error"] for r in rows],
            marker="s", linewidth=2, label="Fixed ROM")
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
    ax.plot(labels, [r["online_speedup_vs_fom"] for r in rows],
            marker="o", linewidth=2, label="Online: FOM prediction / adaptive online")
    ax.plot(labels, [r["end_to_end_speedup_vs_fom"] for r in rows],
            marker="s", linewidth=2, label="End-to-end: FOM train+predict / adaptive workflow")
    ax.axhline(1.0, linestyle="--", linewidth=1, label="Equal runtime")
    ax.set_xlabel("Fine grid")
    ax.set_ylabel("Speedup ratio (greater than 1 means adaptive is faster)")
    ax.set_title("Adaptive ROM speedup across grid resolutions")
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
    ax.bar([v - width / 2 for v in x], [r["initial_rank"] for r in rows],
           width, label="Initial rank")
    ax.bar([v + width / 2 for v in x], [r["final_rank"] for r in rows],
           width, label="Final rank")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Fine grid")
    ax.set_ylabel("ROM basis rank")
    ax.set_title("Basis growth and enrichment")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    for i, row in enumerate(rows):
        ax.text(i + width / 2, row["final_rank"],
                f'  {int(row["enrichment_events"])} events',
                va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "05_rank_and_enrichment.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Run and compare coarse-FOM-guided adaptive ROM grid-scaling experiments."
    )
    parser.add_argument(
        "--benchmark-script", type=Path,
        default=Path("src/experiments/benchmark_adaptive_scaling.py"),
        help="Path to the existing single-grid benchmark script."
    )
    parser.add_argument("--grids", type=parse_grids,
                        default=DEFAULT_GRIDS,
                        help="Comma-separated grids, e.g. 96x72,192x144,384x288")
    parser.add_argument("--out", type=Path,
                        default=Path("figures/grid_scaling_comparison"))
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--dt-coarse", type=float, default=0.04)
    parser.add_argument("--training-duration", type=float, default=2.0)
    parser.add_argument("--prediction-duration", type=float, default=6.0)
    parser.add_argument("--training-save-every", type=int, default=5)
    parser.add_argument("--coarse-factor", type=int, default=4)
    parser.add_argument("--check-every", type=int, default=4)
    parser.add_argument("--threshold-factor", type=float, default=1.5)
    parser.add_argument("--difference-window", type=int, default=10)
    parser.add_argument("--cooldown-steps", type=int, default=50)
    parser.add_argument("--pod-tolerance", type=float, default=1e-4)
    parser.add_argument("--enrichment-tolerance", type=float, default=1e-3)
    parser.add_argument("--max-rank", type=int, default=25)
    parser.add_argument("--skip-existing", action="store_true",
                        help="Reuse per-grid scaling_metrics.json files if present.")
    args = parser.parse_args()

    benchmark = args.benchmark_script.resolve()
    if not benchmark.is_file():
        parser.error(
            f"Benchmark script not found: {benchmark}. "
            "Pass its actual path with --benchmark-script."
        )
    args.out.mkdir(parents=True, exist_ok=True)
    runs_root = args.out / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    # The existing benchmark checks this relationship.
    ratio = args.dt_coarse / args.dt
    if not math.isclose(ratio, round(ratio), rel_tol=0, abs_tol=1e-8):
        parser.error("--dt-coarse must be an integer multiple of --dt.")
    if args.check_every != int(round(ratio)):
        parser.error("--check-every must equal dt-coarse / dt.")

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
            "--nx", str(nx), "--ny", str(ny),
            "--dt", str(args.dt), "--dt-coarse", str(args.dt_coarse),
            "--training-duration", str(args.training_duration),
            "--prediction-duration", str(args.prediction_duration),
            "--training-save-every", str(args.training_save_every),
            "--coarse-factor", str(args.coarse_factor),
            "--check-every", str(args.check_every),
            "--threshold-factor", str(args.threshold_factor),
            "--difference-window", str(args.difference_window),
            "--cooldown-steps", str(args.cooldown_steps),
            "--pod-tolerance", str(args.pod_tolerance),
            "--enrichment-tolerance", str(args.enrichment_tolerance),
            "--max-rank", str(args.max_rank),
            "--out", str(runs_root),
        ]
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
                "Check that the benchmark's --out handling matches this script."
            )
        metrics_by_grid[grid] = read_metrics(metrics_path)
        print(f"Completed {grid}; log: {log_path}")

    rows = [
        make_row(nx, ny, metrics_by_grid[f"{nx}x{ny}"])
        for nx, ny in args.grids
    ]
    write_csv(args.out / "grid_scaling_summary.csv", rows)
    with (args.out / "grid_scaling_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {"configuration": {
                "grids": [f"{nx}x{ny}" for nx, ny in args.grids],
                "dt": args.dt,
                "dt_coarse": args.dt_coarse,
                "coarse_factor": args.coarse_factor,
                "training_duration_seconds": args.training_duration,
                "prediction_duration_seconds": args.prediction_duration,
            }, "results": rows},
            f, indent=2, allow_nan=True
        )

    plot_runtime_prediction(rows, args.out)
    plot_end_to_end(rows, args.out)
    plot_errors(rows, args.out)
    plot_speedups(rows, args.out)
    plot_rank(rows, args.out)

    print("\n===== COMBINED GRID-SCALING TABLE =====")
    print(f"{'Grid':>10} {'DOFs':>10} {'FOM pred (s)':>14} "
          f"{'Adaptive online (s)':>20} {'FOM total (s)':>15} "
          f"{'Adaptive total (s)':>19} {'Adapt. error':>14} {'Fixed error':>13}")
    for r in rows:
        print(
            f"{r['grid']:>10} {r['velocity_dofs']:>10d} "
            f"{r['fom_prediction_seconds']:>14.4f} "
            f"{r['adaptive_online_total_seconds']:>20.4f} "
            f"{r['fom_training_plus_prediction_seconds']:>15.4f} "
            f"{r['adaptive_complete_workflow_seconds']:>19.4f} "
            f"{r['adaptive_final_error']:>14.4e} "
            f"{r['fixed_rom_final_error']:>13.4e}"
        )

    print(f"\nCombined CSV, JSON and plots saved in: {args.out.resolve()}")
    print("Per-grid raw metrics, logs and benchmark outputs are in: "
          f"{runs_root.resolve()}")


if __name__ == "__main__":
    main()
