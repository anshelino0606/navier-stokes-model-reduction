from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

COARSE_DIR = ROOT / "figures" / "grid_scaling_comparison"
STANDALONE_DIR = ROOT / "figures" / "adaptive_rom_grid_scaling"
OUT_DIR = ROOT / "figures" / "combined_grid_scaling_comparison"


def load_summary(folder):
    path = folder / "grid_scaling_summary.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing summary file: {path}")

    df = pd.read_csv(path)

    required = {"grid", "nx", "ny"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    df["grid"] = df["grid"].astype(str)
    return df


def merge_results(coarse, standalone):
    coarse = coarse.set_index("grid")
    standalone = standalone.set_index("grid")

    common = sorted(
        set(coarse.index) & set(standalone.index),
        key=lambda g: (
            int(g.split("x")[0]),
            int(g.split("x")[1])
        )
    )

    if not common:
        raise ValueError("No common grid resolutions found.")

    rows = []

    for grid in common:
        c = coarse.loc[grid]
        s = standalone.loc[grid]

        # Existing FOM, coarse-FOM and fixed-ROM results
        # are retained from the coarse-guided benchmark.

        fom_prediction = float(c["fom_prediction_seconds"])
        fom_total = float(c["fom_training_plus_prediction_seconds"])

        coarse_adaptive_online = float(
            c["adaptive_online_total_seconds"]
        )

        standalone_adaptive_online = float(
            s["adaptive_rom_prediction_seconds"]
        )

        coarse_workflow = float(
            c["adaptive_complete_workflow_seconds"]
        )

        standalone_workflow = float(
            s["adaptive_fom_generation_plus_prediction_seconds"]
        )

        rows.append({
            "grid": grid,
            "nx": int(c["nx"]),
            "ny": int(c["ny"]),
            "velocity_dofs": int(c["velocity_dofs"]),

            # FOM
            "fom_prediction_seconds": fom_prediction,
            "fom_training_seconds": float(c["training_fom_seconds"]),
            "fom_training_plus_prediction_seconds": fom_total,

            # Coarse FOM
            "coarse_fom_prediction_seconds": float(
                c["coarse_fom_prediction_seconds"]
            ),

            # Fixed POD-ROM
            "fixed_rom_prediction_seconds": float(
                c["fixed_rom_prediction_seconds"]
            ),
            "fixed_rom_final_error": float(
                c["fixed_rom_final_error"]
            ),

            # Coarse-FOM-guided adaptive POD-ROM
            "coarse_guided_rom_runtime_seconds": float(
                c["adaptive_rom_prediction_seconds"]
            ),
            "coarse_guided_coarse_fom_runtime_seconds": float(
                c["coarse_fom_prediction_seconds"]
            ),
            "coarse_guided_adaptive_online_seconds": (
                coarse_adaptive_online
            ),
            "coarse_guided_complete_workflow_seconds": coarse_workflow,
            "coarse_guided_final_error": float(
                c["adaptive_final_error"]
            ),
            "coarse_guided_initial_rank": int(c["initial_rank"]),
            "coarse_guided_final_rank": int(c["final_rank"]),
            "coarse_guided_enrichment_events": int(
                c["enrichment_events"]
            ),

            # Residual-indicator adaptive POD-ROM
            "residual_adaptive_runtime_seconds": (
                standalone_adaptive_online
            ),
            "residual_adaptive_generation_plus_prediction_seconds": (
                standalone_workflow
            ),
            "residual_adaptive_final_error": float(
                s["adaptive_final_error"]
            ),
            "residual_adaptive_initial_rank": int(
                s["initial_rank"]
            ),
            "residual_adaptive_final_rank": int(
                s["final_rank"]
            ),
            "residual_adaptive_enrichment_events": int(
                s["enrichment_events"]
            ),

            # Speedups calculated against the same FOM reference
            "coarse_guided_online_speedup": (
                fom_prediction / coarse_adaptive_online
                if coarse_adaptive_online > 0 else np.nan
            ),
            "residual_adaptive_online_speedup": (
                fom_prediction / standalone_adaptive_online
                if standalone_adaptive_online > 0 else np.nan
            ),
            "coarse_guided_end_to_end_speedup": (
                fom_total / coarse_workflow
                if coarse_workflow > 0 else np.nan
            ),
            "residual_adaptive_end_to_end_speedup": (
                fom_total / standalone_workflow
                if standalone_workflow > 0 else np.nan
            ),

            # Original benchmark speedups, retained for reference
            "coarse_guided_reported_online_speedup": float(
                c["online_speedup_vs_fom"]
            ),
            "residual_adaptive_reported_online_speedup": float(
                s["adaptive_prediction_speedup_vs_fom"]
            ),

            "training_duration_seconds": float(
                c["training_duration_seconds"]
            ),
            "prediction_duration_seconds": float(
                c["prediction_duration_seconds"]
            ),
        })

    return pd.DataFrame(rows)


def plot_bars(df, columns, labels, ylabel, title, filename):
    x = np.arange(len(df))
    width = 0.8 / len(columns)

    fig, ax = plt.subplots(figsize=(11, 5.5))

    for i, (column, label) in enumerate(zip(columns, labels)):
        values = pd.to_numeric(df[column], errors="coerce")
        offset = (i - (len(columns) - 1) / 2) * width

        ax.bar(
            x + offset,
            values,
            width=width,
            label=label
        )

    ax.set_xticks(x)
    ax.set_xticklabels(df["grid"])
    ax.set_xlabel("Grid resolution")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / filename, dpi=200)
    plt.close(fig)


def make_plots(df):
    # 01: Prediction runtime
    plot_bars(
        df,
        [
            "fom_prediction_seconds",
            "coarse_fom_prediction_seconds",
            "fixed_rom_prediction_seconds",
            "coarse_guided_adaptive_online_seconds",
            "residual_adaptive_runtime_seconds",
        ],
        [
            "Fine FOM",
            "Coarse FOM",
            "Fixed POD-ROM",
            "Coarse-guided adaptive",
            "Residual-indicator adaptive",
        ],
        "Runtime (seconds)",
        "Prediction and adaptive online runtime",
        "01_prediction_runtime.png",
    )

    # 02: Generation plus prediction
    plot_bars(
        df,
        [
            "fom_training_plus_prediction_seconds",
            "coarse_guided_complete_workflow_seconds",
            "residual_adaptive_generation_plus_prediction_seconds",
        ],
        [
            "FOM training + prediction",
            "Coarse-guided complete workflow",
            "Residual-adaptive generation + prediction",
        ],
        "Runtime (seconds)",
        "Generation and prediction runtime",
        "02_generation_plus_prediction.png",
    )

    # 03: Final error
    plot_bars(
        df,
        [
            "fixed_rom_final_error",
            "coarse_guided_final_error",
            "residual_adaptive_final_error",
        ],
        [
            "Fixed POD-ROM",
            "Coarse-guided adaptive",
            "Residual-indicator adaptive",
        ],
        "Final relative error",
        "Final prediction error",
        "03_final_error.png",
    )

    # 04: Online speedup
    plot_bars(
        df,
        [
            "coarse_guided_online_speedup",
            "residual_adaptive_online_speedup",
        ],
        [
            "Coarse-guided adaptive",
            "Residual-indicator adaptive",
        ],
        "Speedup relative to fine FOM",
        "Online speedup comparison",
        "04_speedup.png",
    )

    # 05: Basis rank and enrichment events
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    x = np.arange(len(df))
    width = 0.18

    axes[0].bar(
        x - 1.5 * width,
        df["coarse_guided_initial_rank"],
        width,
        label="Coarse-guided initial",
    )
    axes[0].bar(
        x - 0.5 * width,
        df["coarse_guided_final_rank"],
        width,
        label="Coarse-guided final",
    )
    axes[0].bar(
        x + 0.5 * width,
        df["residual_adaptive_initial_rank"],
        width,
        label="Residual initial",
    )
    axes[0].bar(
        x + 1.5 * width,
        df["residual_adaptive_final_rank"],
        width,
        label="Residual final",
    )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["grid"])
    axes[0].set_xlabel("Grid resolution")
    axes[0].set_ylabel("Basis rank")
    axes[0].set_title("Reduced basis rank")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(
        x - width / 2,
        df["coarse_guided_enrichment_events"],
        width,
        label="Coarse-guided",
    )
    axes[1].bar(
        x + width / 2,
        df["residual_adaptive_enrichment_events"],
        width,
        label="Residual-indicator",
    )

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["grid"])
    axes[1].set_xlabel("Grid resolution")
    axes[1].set_ylabel("Number of enrichment events")
    axes[1].set_title("Enrichment events")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "05_rank_and_enrichment.png", dpi=200)
    plt.close(fig)


def copy_run_results(grids):
    destination = OUT_DIR / "runs"
    destination.mkdir(parents=True, exist_ok=True)

    sources = [
        (COARSE_DIR / "runs", "coarse_guided"),
        (STANDALONE_DIR / "runs", "residual_indicator"),
    ]

    for source_root, method_name in sources:
        if not source_root.exists():
            print(f"Warning: no runs folder found at {source_root}")
            continue

        for grid in grids:
            source = source_root / grid

            if not source.exists():
                print(f"Warning: missing run results: {source}")
                continue

            target = destination / grid / method_name

            shutil.copytree(
                source,
                target,
                dirs_exist_ok=True,
            )


def main():
    print("Reading existing benchmark summaries...")

    coarse = load_summary(COARSE_DIR)
    standalone = load_summary(STANDALONE_DIR)

    print("Combining common grid resolutions...")

    combined = merge_results(coarse, standalone)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save CSV
    csv_path = OUT_DIR / "grid_scaling_summary.csv"
    combined.to_csv(csv_path, index=False)

    # Save JSON
    json_path = OUT_DIR / "grid_scaling_summary.json"
    records = combined.astype(object).where(
        pd.notna(combined), None
    ).to_dict(orient="records")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            records,
            f,
            indent=2,
            allow_nan=False,
            default=lambda x: x.item() if hasattr(x, "item") else str(x),
        )

    print("Generating comparison plots...")
    make_plots(combined)

    print("Copying individual grid results...")
    copy_run_results(combined["grid"].tolist())

    print("\nCombined results created successfully.")
    print(f"\nOutput directory:\n{OUT_DIR}")

    print("\nFiles:")
    for path in sorted(OUT_DIR.iterdir()):
        print(" ", path.name)

    print("\nCombined grid summary:")
    print(combined[
        [
            "grid",
            "fom_prediction_seconds",
            "coarse_fom_prediction_seconds",
            "coarse_guided_adaptive_online_seconds",
            "residual_adaptive_runtime_seconds",
            "coarse_guided_final_error",
            "residual_adaptive_final_error",
        ]
    ].to_string(index=False))

    print(
        "\nTiming note: the coarse-guided online runtime includes "
        "coarse-FOM evolution. The residual-indicator adaptive "
        "runtime includes its fine-FOM enrichment work. End-to-end "
        "times include the respective generation costs. Interpret "
        "these comparisons with those scopes in mind."
    )


if __name__ == "__main__":
    main()

