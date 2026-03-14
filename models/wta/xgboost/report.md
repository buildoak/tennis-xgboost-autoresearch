# WTA XGBoost Report

- tour: `wta`
- train rows: `112343`
- test rows: `335`
- cutoff date: `2025-12-31`
- test mode: `date`
- test set: all matches after cutoff (7 tournaments)

## Metrics

| metric | value |
| --- | --- |
| accuracy | 0.6896 |
| roc_auc | 0.7435 |
| brier_score | 0.2075 |
| log_loss | 0.6003 |

## Per-Tournament Breakdown

| tourney_name | matches | correct | accuracy |
| --- | --- | --- | --- |
| Indian Wells | 89.0 | 68.0 | 0.7640449438202247 |
| Doha | 55.0 | 35.0 | 0.6363636363636364 |
| Dubai | 55.0 | 39.0 | 0.7090909090909091 |
| Brisbane | 47.0 | 35.0 | 0.7446808510638298 |
| Auckland | 31.0 | 23.0 | 0.7419354838709677 |
| Hobart | 31.0 | 16.0 | 0.5161290322580645 |
| Abu Dhabi | 27.0 | 15.0 | 0.5555555555555556 |

## Top 20 Features

| feature | importance |
| --- | --- |
| elo_diff | 0.1187862902879715 |
| surface_elo_shrunk_diff | 0.047269824892282486 |
| tourney_level_D | 0.029141342267394066 |
| surface_elo_diff | 0.02767462097108364 |
| opponent_elo_avg_last_100_diff | 0.02470271848142147 |
| rank_edge | 0.021395796909928322 |
| round_RR | 0.02110549993813038 |
| opponent_surface_elo_avg_last_100_diff | 0.01928134448826313 |
| matches_last_30_days_diff | 0.013886970467865467 |
| surface_service_points_won_rate_last_25_diff | 0.01106143370270729 |
| rank_points_diff | 0.010163933970034122 |
| win_rate_last_50_diff | 0.007506337482482195 |
| win_rate_last_100_diff | 0.007462848909199238 |
| surface_win_rate_diff | 0.007428436540067196 |
| opponent_surface_elo_avg_last_50_diff | 0.007196555379778147 |
| performance_vs_expectation_last_100_diff | 0.007046174723654985 |
| surface_service_points_won_rate_last_10_diff | 0.006955406162887812 |
| point_win_rate_last_10_diff | 0.0069184619933366776 |
| win_rate_last_25_diff | 0.006856474094092846 |
| service_points_won_rate_last_10_diff | 0.006643679458647966 |