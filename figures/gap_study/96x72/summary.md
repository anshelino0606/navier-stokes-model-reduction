# Gap study, 96x72, coarse factor 4

Fine FOM: training 1.83 s, prediction 9.29 s.

| method | max_rank | alpha | final_rank | enrichments | final_error | max_error | mean_error | online_seconds | wall_seconds | coarse_only_final_error | coarse_only_max_error | coarse_only_mean_error | coarse_resolution_floor_final | fom_prediction_seconds | speedup_vs_fom_online |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| coarse_guided | 12 | 0.0625 | 9 | 3 | 0.7634 | 1.066 | 0.3844 | 8.894 | 88.77 | 0.7719 | 0.9351 | 0.305 | 0.09591 | 9.293 | 1.045 |
| coarse_no_correction | 12 | 0.0625 | 12 | 5 | 1.02 | 1.772 | 0.6908 | 5.317 | 17.04 | 0.7719 | 0.9351 | 0.305 | 0.09591 | 9.293 | 1.748 |
| residual | 12 | 0.0625 | 12 | 5 | 0.9566 | 1.388 | 0.5022 | 13.56 | 27.27 | nan | nan | nan | nan | 9.293 | 0.6854 |

