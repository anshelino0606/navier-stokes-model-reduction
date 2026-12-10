
from pathlib import Path
import argparse
import json
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "src" / "experiments"

COARSE_SCRIPT = SCRIPTS / "run_coarse_rom_scaling.py"
ADAPTIVE_SCRIPT = SCRIPTS / "run_adaptive_rom_scaling.py"


def parse_grids(value):
    grids = []
    for item in value.split(","):
        nx, ny = item.lower().strip().split("x")
        grids.append((int(nx), int(ny)))
    return grids


def run_script(command):
    print("\nRunning:", " ".join(map(str, command)))
    subprocess.run(command, cwd=ROOT, check=True)


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing metrics file: {path}")
    with open(path) as f:
        return json.load(f)


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing history file: {path}")
    return pd.read_csv(path)


def get(data, *keys):
    for key in keys:
        value = data.get(key)
        if value is not None:
            return float(value)
    return np.nan


def history_column(frame, *names):
    for name in names:
        if name in frame.columns:
            return frame[name].to_numpy(dtype=float)

    raise KeyError(
        f"Could not find any of these columns: {names}. "
        f"Available columns: {list(frame.columns)}"
    )


def interpolate(time_source, values, time_target):
    """Interpolate a history onto the common reference time grid."""
    time_source = np.asarray(time_source, dtype=float)
    values = np.asarray(values, dtype=float)
    time_target = np.asarray(time_target, dtype=float)

    valid = np.isfinite(time_source) & np.isfinite(values)

    if valid.sum() < 2:
        raise ValueError("Not enough valid samples to interpolate a history.")

    order = np.argsort(time_source[valid])
    t = time_source[valid][order]
    y = values[valid][order]

    return np.interp(time_target, t, y)


def cumulative_integral(time, values):
    time = np.asarray(time, dtype=float)
    values = np.asarray(values, dtype=float)

    result = np.zeros_like(values)
    result[1:] = np.cumsum(
        0.5 * (values[1:] + values[:-1]) * np.diff(time)
    )
    return result


def plot_five_curves(
    time,
    reference,
    fixed_10,
    fixed_full,
    coarse,
    adaptive,
    ylabel,
    title,
    filename,
    out,
    semilogy=False,
):
    fig, ax = plt.subplots(figsize=(10, 5))

    plot = ax.semilogy if semilogy else ax.plot

    plot(
        time,
        reference,
        linewidth=2.2,
        label="Fine FOM reference",
    )
    plot(
        time,
        fixed_10,
        linewidth=1.7,
        linestyle=":",
        label="Fixed POD rank 10",
    )
    plot(
        time,
        fixed_full,
        linewidth=1.7,
        linestyle="--",
        label="Fixed POD full",
    )
    plot(
        time,
        coarse,
        linewidth=1.8,
        linestyle="-.",
        label="Coarse-FOM-guided adaptive POD-ROM",
    )
    plot(
        time,
        adaptive,
        linewidth=1.8,
        linestyle="-",
        label="Residual-indicator adaptive POD-ROM",
    )

    ax.set_xlabel("Time")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / filename, dpi=180)
    plt.close(fig)


def plot_rank(time, coarse_rank, adaptive_rank, out):
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.step(
        time,
        coarse_rank,
        where="post",
        linewidth=1.8,
        linestyle="--",
        label="Coarse-FOM-guided adaptive POD-ROM",
    )
    ax.step(
        time,
        adaptive_rank,
        where="post",
        linewidth=1.8,
        linestyle="-.",
        label="Residual-indicator adaptive POD-ROM",
    )

    ax.set_xlabel("Time")
    ax.set_ylabel("POD rank")
    ax.set_title("Adaptive POD rank evolution")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "five_method_rank_evolution.png", dpi=180)
    plt.close(fig)


def plot_metrics(row, out):
    labels = [
        "Fine FOM",
        "Fixed POD rank 10",
        "Fixed POD full",
        "Coarse-guided POD-ROM",
        "Residual-adaptive POD-ROM",
    ]

    # Final prediction error.
    errors = [
        0.0,
        row["fixed_10_error"],
        row["fixed_full_error"],
        row["coarse_guided_error"],
        row["residual_adaptive_error"],
    ]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(labels, errors)
    ax.set_ylabel("Final relative prediction error")
    ax.set_title(f"Final prediction error — {row['grid']}")
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(out / "five_method_final_error.png", dpi=180)
    plt.close(fig)

    # Online prediction runtime.
    runtimes = [
        row["fom_prediction_seconds"],
        row["fixed_10_runtime_seconds"],
        row["fixed_full_runtime_seconds"],
        row["coarse_guided_online_seconds"],
        row["residual_adaptive_online_seconds"],
    ]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(labels, runtimes)
    ax.set_ylabel("Runtime (seconds)")
    ax.set_title(f"Online runtime — {row['grid']}")
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(out / "five_method_online_runtime.png", dpi=180)
    plt.close(fig)

    # End-to-end runtime.
    complete = [
        row["fom_complete_seconds"],
        row["fixed_10_complete_seconds"],
        row["fixed_full_complete_seconds"],
        row["coarse_guided_complete_seconds"],
        row["residual_adaptive_complete_seconds"],
    ]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(labels, complete)
    ax.set_ylabel("Runtime (seconds)")
    ax.set_title(f"End-to-end runtime — {row['grid']}")
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(out / "five_method_end_to_end_runtime.png", dpi=180)
    plt.close(fig)


def make_combined_histories(coarse_dir, adaptive_dir, out, grid):
    """
    Combine the fine-FOM reference, both fixed POD baselines,
    and both adaptive POD-ROM histories on one common time grid.

    The fixed POD histories are loaded from the coarse-guided run.
    """

    coarse_energy = load_csv(coarse_dir / "energy_history.csv")
    adaptive_energy = load_csv(adaptive_dir / "energy_history.csv")

    coarse_time = load_csv(coarse_dir / "time_history.csv")
    adaptive_time = load_csv(adaptive_dir / "time_history.csv")

    # Use the coarse-guided run's reference time grid.
    t_ref_all = history_column(coarse_energy, "time")

    t_min = max(
        np.min(t_ref_all),
        coarse_time["time"].min(),
        adaptive_energy["time"].min(),
        adaptive_time["time"].min(),
    )

    t_max = min(
        np.max(t_ref_all),
        coarse_time["time"].max(),
        adaptive_energy["time"].max(),
        adaptive_time["time"].max(),
    )

    mask = (t_ref_all >= t_min) & (t_ref_all <= t_max)
    time = t_ref_all[mask]

    if len(time) < 2:
        raise ValueError(
            f"{grid}: the histories do not have a sufficient "
            "overlapping time interval."
        )

    def coarse_energy_series(*names):
        return history_column(coarse_energy, *names)[mask]

    def adaptive_energy_series(*names):
        return interpolate(
            adaptive_energy["time"],
            history_column(adaptive_energy, *names),
            time,
        )

    def coarse_time_series(*names):
        return interpolate(
            coarse_time["time"],
            history_column(coarse_time, *names),
            time,
        )

    def adaptive_time_series(*names):
        return interpolate(
            adaptive_time["time"],
            history_column(adaptive_time, *names),
            time,
        )

    # ---------------------------------------------------------
    # Kinetic energy
    # ---------------------------------------------------------
    reference_energy = coarse_energy_series("reference_energy")
    fixed_10_energy = coarse_energy_series("fixed_10_energy")
    fixed_full_energy = coarse_energy_series("fixed_full_energy")
    coarse_guided_energy = coarse_energy_series("adaptive_energy")
    residual_adaptive_energy = adaptive_energy_series("adaptive_energy")

    # ---------------------------------------------------------
    # Forcing injection
    # ---------------------------------------------------------
    reference_injection = coarse_energy_series("reference_injection")
    fixed_10_injection = coarse_energy_series("fixed_10_injection")
    fixed_full_injection = coarse_energy_series("fixed_full_injection")
    coarse_guided_injection = coarse_energy_series("adaptive_injection")
    residual_adaptive_injection = adaptive_energy_series("adaptive_injection")

    # ---------------------------------------------------------
    # Viscous dissipation
    # ---------------------------------------------------------
    reference_dissipation = coarse_energy_series("reference_dissipation")
    fixed_10_dissipation = coarse_energy_series("fixed_10_dissipation")
    fixed_full_dissipation = coarse_energy_series("fixed_full_dissipation")
    coarse_guided_dissipation = coarse_energy_series("adaptive_dissipation")
    residual_adaptive_dissipation = adaptive_energy_series("adaptive_dissipation")

    # ---------------------------------------------------------
    # Prediction errors
    # ---------------------------------------------------------
    reference_error = np.zeros(len(time))
    fixed_10_error = coarse_time_series("fixed_10_error")
    fixed_full_error = coarse_time_series("fixed_full_error")
    coarse_guided_error = coarse_time_series("adaptive_error")
    residual_adaptive_error = adaptive_time_series("adaptive_error")

    # ---------------------------------------------------------
    # Adaptive ranks
    # ---------------------------------------------------------
    coarse_rank = coarse_time_series("adaptive_rank")
    adaptive_rank = adaptive_time_series("adaptive_rank")

    # ---------------------------------------------------------
    # Save combined histories
    # ---------------------------------------------------------
    combined = pd.DataFrame({
        "time": time,

        "reference_energy": reference_energy,
        "fixed_10_energy": fixed_10_energy,
        "fixed_full_energy": fixed_full_energy,
        "coarse_guided_energy": coarse_guided_energy,
        "residual_adaptive_energy": residual_adaptive_energy,

        "reference_injection": reference_injection,
        "fixed_10_injection": fixed_10_injection,
        "fixed_full_injection": fixed_full_injection,
        "coarse_guided_injection": coarse_guided_injection,
        "residual_adaptive_injection": residual_adaptive_injection,

        "reference_dissipation": reference_dissipation,
        "fixed_10_dissipation": fixed_10_dissipation,
        "fixed_full_dissipation": fixed_full_dissipation,
        "coarse_guided_dissipation": coarse_guided_dissipation,
        "residual_adaptive_dissipation": residual_adaptive_dissipation,

        "reference_error": reference_error,
        "fixed_10_error": fixed_10_error,
        "fixed_full_error": fixed_full_error,
        "coarse_guided_error": coarse_guided_error,
        "residual_adaptive_error": residual_adaptive_error,

        "coarse_guided_rank": coarse_rank,
        "residual_adaptive_rank": adaptive_rank,
    })

    combined.to_csv(
        out / "five_method_time_history.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 1. Kinetic energy
    # ---------------------------------------------------------
    plot_five_curves(
        time,
        reference_energy,
        fixed_10_energy,
        fixed_full_energy,
        coarse_guided_energy,
        residual_adaptive_energy,
        "Kinetic energy",
        f"Five-method kinetic energy — {grid}",
        "five_method_kinetic_energy.png",
        out,
    )

    # ---------------------------------------------------------
    # 2. Forcing injection
    # ---------------------------------------------------------
    plot_five_curves(
        time,
        reference_injection,
        fixed_10_injection,
        fixed_full_injection,
        coarse_guided_injection,
        residual_adaptive_injection,
        "Forcing injection",
        f"Five-method forcing injection — {grid}",
        "five_method_forcing_injection.png",
        out,
    )

    # ---------------------------------------------------------
    # 3. Viscous dissipation
    # ---------------------------------------------------------
    plot_five_curves(
        time,
        reference_dissipation,
        fixed_10_dissipation,
        fixed_full_dissipation,
        coarse_guided_dissipation,
        residual_adaptive_dissipation,
        "Viscous dissipation",
        f"Five-method viscous dissipation — {grid}",
        "five_method_viscous_dissipation.png",
        out,
    )

    # ---------------------------------------------------------
    # 4. Cumulative energy injection
    # ---------------------------------------------------------
    plot_five_curves(
        time,
        cumulative_integral(time, reference_injection),
        cumulative_integral(time, fixed_10_injection),
        cumulative_integral(time, fixed_full_injection),
        cumulative_integral(time, coarse_guided_injection),
        cumulative_integral(time, residual_adaptive_injection),
        "Cumulative energy injection",
        f"Five-method cumulative energy injection — {grid}",
        "five_method_cumulative_injection.png",
        out,
    )

    # ---------------------------------------------------------
    # 5. Cumulative viscous dissipation
    # ---------------------------------------------------------
    plot_five_curves(
        time,
        cumulative_integral(time, reference_dissipation),
        cumulative_integral(time, fixed_10_dissipation),
        cumulative_integral(time, fixed_full_dissipation),
        cumulative_integral(time, coarse_guided_dissipation),
        cumulative_integral(time, residual_adaptive_dissipation),
        "Cumulative viscous dissipation",
        f"Five-method cumulative viscous dissipation — {grid}",
        "five_method_cumulative_dissipation.png",
        out,
    )

    # ---------------------------------------------------------
    # 6. Prediction error
    # ---------------------------------------------------------
    plot_five_curves(
        time,
        reference_error,
        fixed_10_error,
        fixed_full_error,
        coarse_guided_error,
        residual_adaptive_error,
        "Relative velocity error",
        f"Five-method prediction error — {grid}",
        "five_method_prediction_error.png",
        out,
    )

    # Fixed POD ranks do not evolve, so only the adaptive methods
    # are included in the rank-evolution plot.
    plot_rank(time, coarse_rank, adaptive_rank, out)

    # ---------------------------------------------------------
    # Coarse-FOM discrepancy
    # ---------------------------------------------------------
    discrepancy_path = coarse_dir / "coarse_discrepancy_history.csv"

    if discrepancy_path.exists():
        discrepancy = load_csv(discrepancy_path)

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(
            discrepancy["time"],
            discrepancy["coarse_discrepancy"],
            label="Coarse-FOM-guided discrepancy",
        )
        ax.set_xlabel("Time")
        ax.set_ylabel("Coarse discrepancy")
        ax.set_title(f"Coarse-FOM discrepancy — {grid}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "coarse_fom_discrepancy.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run and compare Fine FOM, fixed POD rank 10, fixed full POD, "
            "coarse-guided adaptive POD-ROM, and residual-indicator "
            "adaptive POD-ROM."
        )
    )

    parser.add_argument("--grids", default="96x72,192x144,384x288")

    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--dt-coarse", type=float, default=0.04)
    parser.add_argument("--training-duration", type=float, default=2.0)
    parser.add_argument("--prediction-duration", type=float, default=6.0)
    parser.add_argument("--training-save-every", type=int, default=5)

    parser.add_argument("--coarse-factor", type=int, default=4)
    parser.add_argument("--coarse-check-every", type=int, default=4)
    parser.add_argument("--difference-window", type=int, default=10)
    parser.add_argument("--coarse-cooldown-steps", type=int, default=50)
    parser.add_argument("--enrichment-tolerance", type=float, default=1e-3)
    parser.add_argument("--max-rank", type=int, default=25)

    parser.add_argument("--adaptive-window-steps", type=int, default=20)
    parser.add_argument("--adaptive-check-every", type=int, default=5)
    parser.add_argument("--adaptive-cooldown-steps", type=int, default=20)

    parser.add_argument("--threshold-factor", type=float, default=1.5)
    parser.add_argument("--pod-tolerance", type=float, default=1e-4)

    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "figures" / "method_comparison_final",
    )
    parser.add_argument("--skip-existing", action="store_true")

    args = parser.parse_args()

    # Require coarse time step and check interval to match the fine-step ratio.
    ratio = args.dt_coarse / args.dt

    if not np.isclose(ratio, round(ratio)):
        raise ValueError(
            "dt_coarse must be an integer multiple of dt. "
            "With dt=0.01, dt_coarse=0.04 gives a ratio of 4."
        )

    if args.coarse_check_every != int(round(ratio)):
        raise ValueError(
            f"coarse-check-every must equal dt_coarse/dt "
            f"({int(round(ratio))})."
        )

    grids = parse_grids(args.grids)

    coarse_root = args.out / "coarse_guided"
    adaptive_root = args.out / "residual_adaptive"
    comparison_root = args.out / "comparison"

    records = []

    for nx, ny in grids:
        grid = f"{nx}x{ny}"

        print("\n" + "=" * 65)
        print(f"RUNNING FIVE-METHOD COMPARISON: {grid}")
        print("=" * 65)

        coarse_dir = coarse_root / grid
        adaptive_dir = adaptive_root / grid

        coarse_metrics_path = coarse_dir / "scaling_metrics.json"
        adaptive_metrics_path = adaptive_dir / "scaling_metrics.json"

        # -----------------------------------------------------
        # Coarse-FOM-guided adaptive POD-ROM and fixed POD runs
        # -----------------------------------------------------
        if not (args.skip_existing and coarse_metrics_path.exists()):
            run_script([
                sys.executable,
                str(COARSE_SCRIPT),
                "--nx", str(nx),
                "--ny", str(ny),
                "--dt", str(args.dt),
                "--dt-coarse", str(args.dt_coarse),
                "--training-duration", str(args.training_duration),
                "--prediction-duration", str(args.prediction_duration),
                "--training-save-every", str(args.training_save_every),
                "--coarse-factor", str(args.coarse_factor),
                "--check-every", str(args.coarse_check_every),
                "--threshold-factor", str(args.threshold_factor),
                "--difference-window", str(args.difference_window),
                "--cooldown-steps", str(args.coarse_cooldown_steps),
                "--pod-tolerance", str(args.pod_tolerance),
                "--enrichment-tolerance", str(args.enrichment_tolerance),
                "--max-rank", str(args.max_rank),
                "--out", str(coarse_root),
            ])

        # -----------------------------------------------------
        # Residual-indicator adaptive POD-ROM
        # -----------------------------------------------------
        if not (args.skip_existing and adaptive_metrics_path.exists()):
            run_script([
                sys.executable,
                str(ADAPTIVE_SCRIPT),
                "--nx", str(nx),
                "--ny", str(ny),
                "--dt", str(args.dt),
                "--training-duration", str(args.training_duration),
                "--prediction-duration", str(args.prediction_duration),
                "--training-save-every", str(args.training_save_every),
                "--window-steps", str(args.adaptive_window_steps),
                "--check-every", str(args.adaptive_check_every),
                "--cooldown-steps", str(args.adaptive_cooldown_steps),
                "--threshold-factor", str(args.threshold_factor),
                "--pod-tolerance", str(args.pod_tolerance),
                "--out", str(adaptive_root),
            ])

        c = load_json(coarse_metrics_path)
        a = load_json(adaptive_metrics_path)

        training_fom = get(c, "training_fom_runtime_seconds")
        fom_prediction = get(c, "reference_fom_runtime_seconds")

        fixed_10_runtime = get(
            c,
            "fixed_10_runtime_seconds",
            "fixed_rank_10_runtime_seconds",
        )
        fixed_full_runtime = get(
            c,
            "fixed_full_runtime_seconds",
            "fixed_pod_full_runtime_seconds",
        )

        row = {
            "grid": grid,
            "nx": nx,
            "ny": ny,
            "velocity_dofs": 2 * nx * ny,

            "dt": args.dt,
            "dt_coarse": args.dt_coarse,
            "coarse_check_every": args.coarse_check_every,

            # Fine FOM.
            "fom_prediction_seconds": fom_prediction,
            "fom_training_seconds": training_fom,
            "fom_complete_seconds": training_fom + fom_prediction,

            # Fixed POD baselines.
            "fixed_10_rank": get(c, "fixed_10_rank"),
            "fixed_full_rank": get(c, "fixed_full_rank"),
            "fixed_10_error": get(
                c,
                "final_fixed_10_error",
                "fixed_10_final_error",
            ),
            "fixed_full_error": get(
                c,
                "final_fixed_full_error",
                "fixed_full_final_error",
            ),
            "fixed_10_runtime_seconds": fixed_10_runtime,
            "fixed_full_runtime_seconds": fixed_full_runtime,
            "fixed_10_complete_seconds": training_fom + fixed_10_runtime,
            "fixed_full_complete_seconds": training_fom + fixed_full_runtime,

            # Coarse-guided adaptive POD-ROM.
            "coarse_guided_online_seconds": get(
                c,
                "online_adaptive_total_seconds",
                "adaptive_total_runtime_seconds",
            ),
            "coarse_guided_complete_seconds": get(
                c,
                "complete_adaptive_workflow_seconds",
                "adaptive_total_with_precomputation_seconds",
            ),
            "coarse_guided_error": get(
                c,
                "final_adaptive_error",
                "adaptive_final_error",
            ),

            # Residual-indicator adaptive POD-ROM.
            "residual_adaptive_online_seconds": get(
                a,
                "adaptive_runtime_seconds",
            ),
            "residual_adaptive_complete_seconds": (
                get(a, "training_fom_runtime_seconds")
                + get(a, "adaptive_runtime_seconds")
            ),
            "residual_adaptive_error": get(
                a,
                "final_adaptive_error",
                "adaptive_final_error",
            ),

            "coarse_guided_final_rank": get(c, "final_rank"),
            "residual_adaptive_final_rank": get(a, "final_rank"),
        }

        grid_out = comparison_root / grid
        grid_out.mkdir(parents=True, exist_ok=True)

        # Produce the overlaid five-method scientific diagnostic plots.
        make_combined_histories(
            coarse_dir,
            adaptive_dir,
            grid_out,
            grid,
        )

        # Produce runtime and final-error comparisons.
        plot_metrics(row, grid_out)

        with open(grid_out / "comparison_metrics.json", "w") as f:
            json.dump(row, f, indent=2)

        pd.DataFrame([row]).to_csv(
            grid_out / "comparison_metrics.csv",
            index=False,
        )

        records.append(row)

    # ---------------------------------------------------------
    # Summary across all requested resolutions
    # ---------------------------------------------------------
    comparison_root.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records)

    df.to_csv(
        comparison_root / "all_grids_summary.csv",
        index=False,
    )

    with open(comparison_root / "all_grids_summary.json", "w") as f:
        json.dump(records, f, indent=2)

    # ---------------------------------------------------------
    # Runtime scaling across resolutions
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        df["grid"],
        df["fom_prediction_seconds"],
        "o-",
        label="Fine FOM",
    )
    ax.plot(
        df["grid"],
        df["fixed_10_runtime_seconds"],
        "o-",
        label="Fixed POD rank 10",
    )
    ax.plot(
        df["grid"],
        df["fixed_full_runtime_seconds"],
        "o-",
        label="Fixed POD full",
    )
    ax.plot(
        df["grid"],
        df["coarse_guided_online_seconds"],
        "o-",
        label="Coarse-FOM-guided adaptive POD-ROM",
    )
    ax.plot(
        df["grid"],
        df["residual_adaptive_online_seconds"],
        "o-",
        label="Residual-indicator adaptive POD-ROM",
    )

    ax.set_xlabel("Grid resolution")
    ax.set_ylabel("Runtime (seconds)")
    ax.set_title("Five-method runtime scaling")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        comparison_root / "runtime_scaling_all_grids.png",
        dpi=180,
    )
    plt.close(fig)

    print("\nTiming interpretation:")
    print(
        "Fixed POD runtimes measure prediction using the precomputed "
        "training-snapshot bases. Their end-to-end times add the FOM "
        "training-snapshot generation time. Coarse-guided online runtime "
        "includes coarse-FOM evolution. Residual-adaptive online runtime "
        "includes its fine-FOM enrichment work."
    )

    print("\nFive-method comparison complete.")
    print(df.to_string(index=False))
    print(f"\nAll results saved in: {args.out}")


if __name__ == "__main__":
    main()
