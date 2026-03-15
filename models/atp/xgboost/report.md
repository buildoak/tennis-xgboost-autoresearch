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
| accuracy | 0.7002 |
| roc_auc | 0.7585 |
| brier_score | 0.2008 |
| log_loss | 0.5847 |

## Per-Tournament Breakdown

| tourney_name | matches | correct | accuracy |
| --- | --- | --- | --- |
| Australian Open | 127.0 | 93.0 | 0.7322834645669292 |
| Indian Wells Masters | 89.0 | 61.0 | 0.6853932584269663 |
| Acapulco | 31.0 | 20.0 | 0.6451612903225806 |
| Dubai | 31.0 | 22.0 | 0.7096774193548387 |
| Rotterdam | 31.0 | 24.0 | 0.7741935483870968 |
| Rio de Janeiro | 31.0 | 21.0 | 0.6774193548387096 |
| Doha | 31.0 | 26.0 | 0.8387096774193549 |
| Dallas | 31.0 | 25.0 | 0.8064516129032258 |
| Brisbane | 31.0 | 21.0 | 0.6774193548387096 |
| Adelaide | 27.0 | 16.0 | 0.5925925925925926 |
| Hong Kong | 27.0 | 19.0 | 0.7037037037037037 |
| Auckland | 27.0 | 19.0 | 0.7037037037037037 |
| United Cup | 25.0 | 13.0 | 0.52 |
| Montpellier | 19.0 | 9.0 | 0.47368421052631576 |
| Santiago | 19.0 | 12.0 | 0.631578947368421 |
| Delray Beach | 15.0 | 12.0 | 0.8 |
| Buenos Aires | 15.0 | 12.0 | 0.8 |

## Top 20 Features

| feature | importance |
| --- | --- |
| elo_diff | 0.11349492520093918 |
| surface_elo_diff | 0.05106291547417641 |
| rank_edge | 0.026627175509929657 |
| tourney_level_D | 0.012631701305508614 |
| opponent_surface_elo_avg_last_100_diff | 0.010910887271165848 |
| matches_last_30_days_diff | 0.010146217420697212 |
| hand_unknown_sum | 0.010088467039167881 |
| opponent_elo_avg_last_100_diff | 0.009640516713261604 |
| surface_point_win_rate_last_25_diff | 0.009524555876851082 |
| surface_elo_shrunk_diff | 0.009107363410294056 |
| surface_matches_diff | 0.008435109630227089 |
| season_surface_matches_diff | 0.007176285143941641 |
| point_win_rate_last_10_diff | 0.0068667177110910416 |
| reliability_career_matches_min | 0.006714948918670416 |
| reliability_surface_matches_min | 0.006661095190793276 |
| surface_point_win_rate_last_10_diff | 0.005859731696546078 |
| surface_vs_opp_hand_point_win_rate_diff | 0.005291231442242861 |
| best_of_5 | 0.004976110067218542 |
| age_diff | 0.004505093675106764 |
| service_points_won_rate_last_10_diff | 0.004452230408787727 |