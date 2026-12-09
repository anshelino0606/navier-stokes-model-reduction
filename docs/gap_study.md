# Gap study: coarse-FOM-only baseline, matched rank and α sweep

This study closes two gaps in the method comparison.

## 1. Coarse-FOM-only baseline

The coarse-guided ROM uses a coarse FOM that follows the true trajectory. To show what the ROM adds over simply running that coarse model, every coarse-guided run now also reports, at each coarse step that coincides with a reference frame:

$$
e_{\text{coarse}}(t)=\frac{\|Pu_c(t)-u_{\text{ref}}(t)\|_M}{\|u_{\text{ref}}(t)\|_M},
\qquad
e_{\text{floor}}(t)=\frac{\|PRu_{\text{ref}}(t)-u_{\text{ref}}(t)\|_M}{\|u_{\text{ref}}(t)\|_M}.
$$

$e_{\text{coarse}}$ is the error of the prolonged coarse FOM alone. $e_{\text{floor}}$ is the error of the exact solution truncated to the coarse Fourier band: no field that only knows the coarse band can do better.

Output: `coarse_only_baseline.csv` (columns `time`, `adaptive_error`, `coarse_only_error`, `coarse_resolution_floor`) and the keys `final_/max_/mean_coarse_only_error` and `final_/max_coarse_resolution_floor` in `metrics.json`.

## 2. Matched rank, α sweep and correction ablation

New options:

| Script | Option | Meaning |
|---|---|---|
| `run_adaptive_rom_scaling.py` | `--max-rank R` | Cap on the residual-adaptive basis; no FOM bursts once the cap is reached |
| `run_adaptive_rom_scaling.py`, `run_coarse_rom_scaling.py`, `coarse_rom_optimized.py` | `--alpha A` | POD weight in $M+\alpha K$ (default $1/k_f^2=1/16$) |
| `run_coarse_rom_scaling.py`, `coarse_rom_optimized.py` | `--no-state-correction` | Ablation: enrich the basis but skip $a\leftarrow[a;0]+B\,d_c$ |

Defaults are unchanged, so earlier commands reproduce earlier results.

`src/experiments/run_gap_study.py` generates the fine training and reference trajectories once per grid and runs every combination of

- method: `coarse_guided`, `coarse_no_correction`, `residual`;
- common rank cap: `--ranks` (default 12 and 20);
- POD weight: `--alphas` (default $0$, $1/16$, $1/4$).

```bash
python src/experiments/run_gap_study.py --nx 192 --ny 144            # full study
python src/experiments/run_gap_study.py --nx 96 --ny 72 --ranks 12 --alphas 0.0625   # quick check
```

Outputs in `figures/gap_study/<nx>x<ny>/`: `summary.csv`, `summary.md`, `config.json`, `error_matched_rank.png` (error histories of all methods at one rank and α, with the coarse-only baseline and the resolution floor), and one folder per run.

Reported per run: final rank, number of enrichments, final, maximum and time-mean relative error, online runtime and speed-up against the fine FOM prediction, and for coarse-guided runs the coarse-only baseline.
