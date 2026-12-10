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

## Results at $192\times144$ (coarse grid $48\times36$, prediction $[2,8]$)

Fine FOM prediction: 28.9 s. Errors are relative $M$-norm errors; "mean" is the time average over $[2,8]$.

**Coarse FOM alone:** final 0.152, max 0.152, mean 0.046 (resolution floor at $t=8$: 0.025). Its prediction costs about 0.2 s.

| Method | $r_{\max}$ | $\alpha$ | final $r$ | events | final $e$ | max $e$ | mean $e$ | online [s] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| coarse-guided | 12 | 0 | 12 | 6 | 0.73 | 0.96 | 0.26 | 15.0 |
| coarse-guided | 12 | 1/16 | 12 | 4 | 0.38 | 0.72 | 0.20 | 5.2 |
| coarse-guided | 12 | 1/4 | 12 | 4 | 0.33 | 0.72 | 0.20 | 3.0 |
| coarse-guided | 20 | 0 | 20 | 9 | 0.25 | 0.60 | 0.10 | 12.8 |
| coarse, no correction | 12 | 1/16 | 12 | 5 | 0.73 | 1.77 | 0.68 | 4.8 |
| coarse, no correction | 20 | 0 | 20 | 9 | 0.52 | 1.31 | 0.42 | 8.6 |
| residual | 12 | 1/16 | 12 | 5 | 0.96 | 1.39 | 0.50 | 18.4 |
| residual | 20 | 1/16 | 20 | 7 | 0.83 | 1.23 | 0.44 | 23.2 |

Full table: `figures/gap_study/192x144/summary.md`. With $\alpha\ge1/16$ the coarse-guided method stops at $r=12$ even when $r_{\max}=20$, because its enrichment tolerance selects no further modes.

Observations:

1. **The coarse FOM alone is more accurate than every ROM** (mean error 0.046 against 0.10–0.26 for the best coarse-guided runs) and cheaper online. With this setup, the coarse-guided ROM does not beat its own guide; its value would have to come from settings where the coarse FOM is too expensive or too inaccurate on its own.
2. **The state correction does most of the work.** Without it, the coarse-guided method is no better than the residual method (mean error 0.68 against 0.50 at $r_{\max}=12$, $\alpha=1/16$).
3. **At matched rank the residual method is clearly worse** (final error 0.96 at $r_{\max}=12$, 0.83 at 20) than its uncapped run (0.43 with $r=48$): its earlier accuracy came from the large basis.
4. **$\alpha$ matters for enrichment.** $\alpha=0$ gives worse coarse-guided results at $r_{\max}=12$ (final 0.73) but, by adding more modes, the best result at $r_{\max}=20$ (final 0.25, mean 0.10). $\alpha=1/4$ is slightly better than $1/16$. The residual method is insensitive to $\alpha$.
