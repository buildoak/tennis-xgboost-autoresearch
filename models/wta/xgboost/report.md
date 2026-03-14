# WTA XGBoost Report

- tour: `wta`
- train rows: `107246`
- test rows: `127`
- cutoff date: `2023-12-31`
- test event: `Australian Open` (2024)

## Metrics

| metric | value |
| --- | --- |
| accuracy | 0.6535 |
| roc_auc | 0.7026 |
| brier_score | 0.2279 |
| log_loss | 0.6473 |

## Top 20 Features

| feature | importance |
| --- | --- |
| elo_diff | 0.09900413453578949 |
| surface_elo_shrunk_diff | 0.054331135004758835 |
| tourney_level_D | 0.027873855084180832 |
| rank_edge | 0.027304837480187416 |
| win_rate_last_100_diff | 0.026105735450983047 |
| surface_elo_diff | 0.023463668301701546 |
| rank_points_diff | 0.02257213555276394 |
| opponent_elo_avg_last_100_diff | 0.02134178951382637 |
| round_RR | 0.018347345292568207 |
| opponent_surface_elo_avg_last_100_diff | 0.015599527396261692 |
| matches_last_30_days_diff | 0.014104221947491169 |
| win_rate_last_50_diff | 0.012528521940112114 |
| point_win_rate_last_25_diff | 0.01049826666712761 |
| point_win_rate_last_10_diff | 0.009346348233520985 |
| service_points_won_rate_last_10_diff | 0.007760189473628998 |
| opponent_elo_avg_last_50_diff | 0.007366620469838381 |
| rank_points_change_91_days_diff | 0.006912903860211372 |
| surface_service_points_won_rate_last_10_diff | 0.006097436882555485 |
| surface_win_rate_diff | 0.005968247074633837 |
| win_rate_last_30_days_diff | 0.00578015623614192 |