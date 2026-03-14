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
| accuracy | 0.6657 |
| roc_auc | 0.7282 |
| brier_score | 0.2126 |
| log_loss | 0.6118 |

## Per-Tournament Breakdown

| tourney_name | matches | correct | accuracy |
| --- | --- | --- | --- |
| Indian Wells | 89.0 | 65.0 | 0.7303370786516854 |
| Doha | 55.0 | 34.0 | 0.6181818181818182 |
| Dubai | 55.0 | 39.0 | 0.7090909090909091 |
| Brisbane | 47.0 | 34.0 | 0.723404255319149 |
| Auckland | 31.0 | 22.0 | 0.7096774193548387 |
| Hobart | 31.0 | 14.0 | 0.45161290322580644 |
| Abu Dhabi | 27.0 | 15.0 | 0.5555555555555556 |

## Top 20 Features

| feature | importance |
| --- | --- |
| elo_diff | 0.12144209444522858 |
| surface_elo_shrunk_diff | 0.046422284096479416 |
| tourney_level_D | 0.033124059438705444 |
| surface_elo_diff | 0.028660297393798828 |
| opponent_elo_avg_last_100_diff | 0.02308228425681591 |
| opponent_surface_elo_avg_last_100_diff | 0.020592667162418365 |
| rank_edge | 0.0203083548694849 |
| round_RR | 0.015800893306732178 |
| matches_last_30_days_diff | 0.014569262973964214 |
| surface_service_points_won_rate_last_10_diff | 0.010946257971227169 |
| rank_points_diff | 0.010766205377876759 |
| surface_win_rate_diff | 0.0080481031909585 |
| win_rate_last_100_diff | 0.007707841228693724 |
| point_win_rate_last_10_diff | 0.007475480902940035 |
| point_win_rate_last_25_diff | 0.007392910309135914 |
| opponent_surface_elo_avg_last_50_diff | 0.0072693717665970325 |
| surface_point_win_rate_last_25_diff | 0.006703844293951988 |
| rank_points_change_91_days_diff | 0.006483244709670544 |
| elo_delta_avg_last_100_diff | 0.00599594647064805 |
| opponent_elo_avg_last_50_diff | 0.00596714997664094 |