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
| accuracy | 0.6853 |
| roc_auc | 0.7462 |
| brier_score | 0.2057 |
| log_loss | 0.5960 |

## Per-Tournament Breakdown

| tourney_name | matches | correct | accuracy |
| --- | --- | --- | --- |
| Australian Open | 127.0 | 98.0 | 0.7716535433070866 |
| Indian Wells Masters | 89.0 | 60.0 | 0.6741573033707865 |
| Acapulco | 31.0 | 20.0 | 0.6451612903225806 |
| Dubai | 31.0 | 23.0 | 0.7419354838709677 |
| Rotterdam | 31.0 | 23.0 | 0.7419354838709677 |
| Rio de Janeiro | 31.0 | 20.0 | 0.6451612903225806 |
| Doha | 31.0 | 25.0 | 0.8064516129032258 |
| Dallas | 31.0 | 22.0 | 0.7096774193548387 |
| Brisbane | 31.0 | 16.0 | 0.5161290322580645 |
| Adelaide | 27.0 | 18.0 | 0.6666666666666666 |
| Hong Kong | 27.0 | 17.0 | 0.6296296296296297 |
| Auckland | 27.0 | 16.0 | 0.5925925925925926 |
| United Cup | 25.0 | 11.0 | 0.44 |
| Montpellier | 19.0 | 9.0 | 0.47368421052631576 |
| Santiago | 19.0 | 13.0 | 0.6842105263157895 |
| Delray Beach | 15.0 | 13.0 | 0.8666666666666667 |
| Buenos Aires | 15.0 | 12.0 | 0.8 |

## Top 20 Features

| feature | importance |
| --- | --- |
| elo_diff | 0.13417083024978638 |
| surface_elo_diff | 0.07276269793510437 |
| rank_edge | 0.04314086213707924 |
| opponent_surface_elo_avg_last_100_diff | 0.02052428387105465 |
| surface_point_win_rate_last_25_diff | 0.018837820738554 |
| matches_last_30_days_diff | 0.017940184101462364 |
| point_win_rate_last_10_diff | 0.013823144137859344 |
| opponent_elo_avg_last_100_diff | 0.01328575424849987 |
| surface_point_win_rate_last_10_diff | 0.012579994276165962 |
| tourney_level_D | 0.011269016191363335 |
| opponent_elo_avg_last_50_diff | 0.01075026486068964 |
| surface_elo_shrunk_diff | 0.009924947284162045 |
| surface_matches_diff | 0.009329378604888916 |
| service_points_won_rate_last_10_diff | 0.0076848482713103294 |
| round_RR | 0.007144362200051546 |
| age_diff | 0.006521968171000481 |
| opponent_elo_avg_last_10_diff | 0.005652765743434429 |
| tourney_level_G | 0.0054454258643090725 |
| surface_service_points_won_rate_last_10_diff | 0.005443736910820007 |
| surface_win_rate_diff | 0.005387119948863983 |