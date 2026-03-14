# ATP XGBoost Report

- tour: `atp`
- train rows: `132503`
- test rows: `607`
- cutoff date: `2025-12-31`
- test mode: `date`
- test set: all matches after cutoff (17 tournaments)

## Metrics

| metric | value |
| --- | --- |
| accuracy | 0.6870 |
| roc_auc | 0.7472 |
| brier_score | 0.2052 |
| log_loss | 0.5948 |

## Per-Tournament Breakdown

| tourney_name | matches | correct | accuracy |
| --- | --- | --- | --- |
| Australian Open | 127.0 | 99.0 | 0.7795275590551181 |
| Indian Wells Masters | 89.0 | 57.0 | 0.6404494382022472 |
| Acapulco | 31.0 | 21.0 | 0.6774193548387096 |
| Dubai | 31.0 | 21.0 | 0.6774193548387096 |
| Rotterdam | 31.0 | 24.0 | 0.7741935483870968 |
| Rio de Janeiro | 31.0 | 20.0 | 0.6451612903225806 |
| Doha | 31.0 | 25.0 | 0.8064516129032258 |
| Dallas | 31.0 | 24.0 | 0.7741935483870968 |
| Brisbane | 31.0 | 16.0 | 0.5161290322580645 |
| Adelaide | 27.0 | 19.0 | 0.7037037037037037 |
| Hong Kong | 27.0 | 18.0 | 0.6666666666666666 |
| Auckland | 27.0 | 17.0 | 0.6296296296296297 |
| United Cup | 25.0 | 12.0 | 0.48 |
| Montpellier | 19.0 | 7.0 | 0.3684210526315789 |
| Santiago | 19.0 | 13.0 | 0.6842105263157895 |
| Delray Beach | 15.0 | 13.0 | 0.8666666666666667 |
| Buenos Aires | 15.0 | 11.0 | 0.7333333333333333 |

## Top 20 Features

| feature | importance |
| --- | --- |
| elo_diff | 0.14569859206676483 |
| surface_elo_diff | 0.067546546459198 |
| rank_edge | 0.04052859917283058 |
| surface_point_win_rate_last_25_diff | 0.01778375543653965 |
| opponent_elo_avg_last_100_diff | 0.017779450863599777 |
| matches_last_30_days_diff | 0.015641948208212852 |
| point_win_rate_last_10_diff | 0.01338427048176527 |
| tourney_level_D | 0.012412693351507187 |
| surface_matches_diff | 0.010647444054484367 |
| surface_point_win_rate_last_10_diff | 0.010288824327290058 |
| opponent_elo_avg_last_50_diff | 0.008499550633132458 |
| service_points_won_rate_last_10_diff | 0.0076163592748343945 |
| opponent_surface_elo_avg_last_100_diff | 0.007562329061329365 |
| round_RR | 0.0066895755007863045 |
| age_diff | 0.006390915717929602 |
| point_win_rate_last_25_diff | 0.006314808037132025 |
| surface_elo_shrunk_diff | 0.006229418329894543 |
| surface_win_rate_diff | 0.005972261540591717 |
| tourney_level_G | 0.005647077690809965 |
| surface_service_points_won_rate_last_10_diff | 0.005396188236773014 |