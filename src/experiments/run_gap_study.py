"""Gap study: coarse-FOM-only baseline, matched-rank comparison and alpha sweep.

Closes two gaps in the method comparison:

1. Coarse-FOM-only baseline. Every coarse-guided run now also reports the error
   of the prolonged coarse FOM, ||P u_c - u_ref||_M / ||u_ref||_M, and the
   coarse-band resolution floor ||P R u_ref - u_ref||_M / ||u_ref||_M. This
   shows how much the ROM adds over simply running the coarse model.

2. Matched rank and alpha. All adaptive methods are run with the same cap on
   the basis size (--ranks) and the same POD weight alpha in M + alpha K
   (--alphas). The coarse-guided method is also run without its state
   correction (enrichment only), which separates the effect of the new modes
   from the effect of the correction a <- [a; 0] + B d_c.

The fine training and reference trajectories are generated once per grid and
shared by every run. Results go to <out>/<nx>x<ny>/:

  summary.csv, summary.md          one row per run
  error_matched_rank.png           e(t) for all methods at one rank and alpha
  <method>_r<rank>_a<alpha>/        the per-run outputs of the method scripts

Example (about 10 minutes on a laptop CPU at 192x144):

  python src/experiments/run_gap_study.py --nx 192 --ny 144
  python src/experiments/run_gap_study.py --nx 96 --ny 72 --ranks 12 --alphas 0.0625   # quick check
"""

from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments import coarse_rom_optimized as coarse
from experiments import run_adaptive_rom_scaling as residual
from experiments.run_coarse_rom_scaling import build_fine_model, build_initial_condition, generate_fom_trajectory

jax.config.update("jax_enable_x64", True)

METHODS = ("coarse_guided", "coarse_no_correction", "residual")


def alpha_tag(alpha):
    return f"{alpha:.4g}".replace(".", "p")


def generate_data(args):
    model = build_fine_model(args.nx, args.ny)
    dt = args.dt
    training_steps = int(round(args.training_duration / dt))
    prediction_steps = int(round(args.prediction_duration / dt))

    u0 = build_initial_condition(model)
    train_traj, train_runtime = generate_fom_trajectory(u0, model, dt, training_steps, "Training")
    idx = np.arange(0, training_steps + 1, args.training_save_every)
    S = train_traj[jnp.asarray(idx)].T
    t_train = idx.astype(float) * dt

    ref_traj, ref_runtime = generate_fom_trajectory(train_traj[-1], model, dt, prediction_steps, "Reference")
    t_ref = args.training_duration + np.arange(prediction_steps + 1, dtype=float) * dt
    U_ref = ref_traj.T

    return model, t_train, S, t_ref, U_ref, train_runtime, ref_runtime


def run_one(method, rank, alpha, data, args, out_root):
    model, t_train, S, t_ref, U_ref, _, _ = data
    out = out_root / f"{method}_r{rank}_a{alpha_tag(alpha)}"

    if method == "residual":
        run_args = SimpleNamespace(
            dt=args.dt, window_steps=args.window_steps, check_every=args.residual_check_every,
            cooldown_steps=args.residual_cooldown_steps, threshold_factor=args.threshold_factor, tau=None,
            pod_tolerance=args.pod_tolerance, out=out, alpha=alpha, max_rank=rank,
        )
        start = time.perf_counter()
        result = residual.run_adaptive(t_train=t_train, S=S, t_ref=t_ref, U_ref=U_ref, model=model, args=run_args)
        wall = time.perf_counter() - start
        online = result["adaptive_runtime_seconds"]
        events = len(result["enrichment_events"])
    else:
        run_args = SimpleNamespace(
            dt=args.dt, dt_coarse=args.dt_coarse, check_every=int(round(args.dt_coarse / args.dt)),
            coarse_factor=args.coarse_factor, threshold_factor=args.threshold_factor,
            difference_window=args.difference_window, cooldown_steps=args.coarse_cooldown_steps,
            pod_tolerance=args.pod_tolerance, enrichment_tolerance=args.enrichment_tolerance,
            max_rank=rank, out=out, alpha=alpha, state_correction=(method == "coarse_guided"),
        )
        start = time.perf_counter()
        result = coarse.run_experiment(t_train=t_train, S=S, t_ref=t_ref, U_ref=U_ref, fine_model=model, args=run_args)
        wall = time.perf_counter() - start
        online = result["adaptive_total_runtime_seconds"]
        events = len(result["enrichment_events"])

    history = pd.read_csv(out / "time_history.csv")

    row = {
        "method": method,
        "max_rank": rank,
        "alpha": alpha,
        "final_rank": result["final_rank"],
        "enrichments": events,
        "final_error": result["final_adaptive_error"],
        "max_error": result["max_adaptive_error"],
        "mean_error": float(history["adaptive_error"].mean()),
        "online_seconds": online,
        "wall_seconds": wall,
    }

    if method != "residual":
        row.update({
            "coarse_only_final_error": result["final_coarse_only_error"],
            "coarse_only_max_error": result["max_coarse_only_error"],
            "coarse_only_mean_error": result["mean_coarse_only_error"],
            "coarse_resolution_floor_final": result["final_coarse_resolution_floor"],
        })

    return row, history


def plot_matched(histories, rank, alpha, coarse_only_csv, out_path):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = {
        "coarse_guided": "coarse-guided (enrichment + correction)",
        "coarse_no_correction": "coarse-guided, enrichment only",
        "residual": "residual-adaptive",
    }

    for method, history in histories.items():
        ax.semilogy(history["time"], np.maximum(history["adaptive_error"], 1e-16), label=labels[method])

    if coarse_only_csv is not None and coarse_only_csv.exists():
        base = pd.read_csv(coarse_only_csv)
        ax.semilogy(base["time"], base["coarse_only_error"], "k--", label=r"coarse FOM alone, $P u_c$")
        ax.semilogy(base["time"], base["coarse_resolution_floor"], "k:", label=r"coarse-band floor, $P R u_{ref}$")

    ax.set_ylim(bottom=1e-4)
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\|u - u_{ref}\|_M / \|u_{ref}\|_M$")
    ax.set_title(rf"Matched rank $r_{{\max}}={rank}$, $\alpha={alpha:.4g}$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nx", type=int, default=192)
    parser.add_argument("--ny", type=int, default=144)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--dt-coarse", type=float, default=0.04)
    parser.add_argument("--coarse-factor", type=int, default=4)
    parser.add_argument("--training-duration", type=float, default=2.0)
    parser.add_argument("--prediction-duration", type=float, default=6.0)
    parser.add_argument("--training-save-every", type=int, default=5)
    parser.add_argument("--ranks", type=int, nargs="+", default=[12, 20],
                        help="Common caps on the adaptive basis size")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 1.0 / 16.0, 0.25],
                        help="POD weights alpha in M + alpha K (1/16 = 1/k_f^2 is the previous default)")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--threshold-factor", type=float, default=1.5)
    parser.add_argument("--pod-tolerance", type=float, default=1e-4)
    parser.add_argument("--enrichment-tolerance", type=float, default=1e-3)
    parser.add_argument("--difference-window", type=int, default=10)
    parser.add_argument("--coarse-cooldown-steps", type=int, default=50)
    parser.add_argument("--window-steps", type=int, default=20)
    parser.add_argument("--residual-check-every", type=int, default=5)
    parser.add_argument("--residual-cooldown-steps", type=int, default=20)
    parser.add_argument("--plot-rank", type=int, default=None, help="Rank for the matched-rank figure (default: first of --ranks)")
    parser.add_argument("--plot-alpha", type=float, default=1.0 / 16.0)
    parser.add_argument("--out", type=Path, default=ROOT / "figures/gap_study")
    args = parser.parse_args()

    out_root = args.out / f"{args.nx}x{args.ny}"
    out_root.mkdir(parents=True, exist_ok=True)

    print("Generating the fine training and reference trajectories once...")
    data = generate_data(args)
    fom_training, fom_prediction = data[5], data[6]

    rows = []
    histories = {}
    plot_rank = args.plot_rank if args.plot_rank is not None else args.ranks[0]

    for rank in args.ranks:
        for alpha in args.alphas:
            for method in args.methods:
                print(f"\n######## {method} | r_max={rank} | alpha={alpha:.4g} ########")
                row, history = run_one(method, rank, alpha, data, args, out_root)
                row["fom_prediction_seconds"] = fom_prediction
                row["speedup_vs_fom_online"] = fom_prediction / row["online_seconds"]
                rows.append(row)
                if rank == plot_rank and np.isclose(alpha, args.plot_alpha):
                    histories[method] = history

    summary = pd.DataFrame(rows)
    summary.to_csv(out_root / "summary.csv", index=False)

    with open(out_root / "summary.md", "w") as f:
        f.write(f"# Gap study, {args.nx}x{args.ny}, coarse factor {args.coarse_factor}\n\n")
        f.write(f"Fine FOM: training {fom_training:.2f} s, prediction {fom_prediction:.2f} s.\n\n")
        cols = list(summary.columns)
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "---|" * len(cols) + "\n")
        for _, r in summary.iterrows():
            cells = [f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v) for v in r.tolist()]
            f.write("| " + " | ".join(cells) + " |\n")
        f.write("\n")

    with open(out_root / "config.json", "w") as f:
        json.dump({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, f, indent=2)

    if histories:
        coarse_csv = out_root / f"coarse_guided_r{plot_rank}_a{alpha_tag(args.plot_alpha)}" / "coarse_only_baseline.csv"
        plot_matched(histories, plot_rank, args.plot_alpha, coarse_csv, out_root / "error_matched_rank.png")

    print("\n================ GAP STUDY SUMMARY ================")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nSaved to {out_root}")


if __name__ == "__main__":
    main()
