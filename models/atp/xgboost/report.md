# ATP XGBoost Report

- tour: `atp`
- train rows: `126483`
- test rows: `127`
- cutoff date: `2023-12-31`
- test event: `Australian Open` (2024)

## Metrics

| metric | value |
| --- | --- |
| accuracy | 0.7165 |
| roc_auc | 0.8478 |
| brier_score | 0.1683 |
| log_loss | 0.5025 |

## Top 20 Features

| feature | importance |
| --- | --- |
| elo_diff | 0.1252472698688507 |
| surface_elo_diff | 0.10285217314958572 |
| rank_edge | 0.03077864460647106 |
| matches_last_30_days_diff | 0.019070524722337723 |
| opponent_elo_avg_last_100_diff | 0.017735855653882027 |
| point_win_rate_last_10_diff | 0.015792986378073692 |
| surface_point_win_rate_last_25_diff | 0.014861936680972576 |
| surface_elo_shrunk_diff | 0.013563930056989193 |
| tourney_level_D | 0.012381907552480698 |
| surface_matches_diff | 0.009487129747867584 |
| opponent_elo_avg_last_50_diff | 0.008213886991143227 |
| surface_point_win_rate_last_10_diff | 0.007821093313395977 |
| service_points_won_rate_last_10_diff | 0.006907389499247074 |
| opponent_surface_elo_avg_last_50_diff | 0.006319190375506878 |
| age_diff | 0.006250882055610418 |
| round_RR | 0.006171005312353373 |
| surface_service_points_won_rate_last_10_diff | 0.0060743908397853374 |
| surface_service_points_won_rate_last_25_diff | 0.005624732002615929 |
| surface_win_rate_diff | 0.00561467045918107 |
| tourney_level_G | 0.005264527164399624 |