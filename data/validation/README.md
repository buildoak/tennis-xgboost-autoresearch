# Validation Data

Validation sets for forward-testing model predictions on unseen tournaments.

## Current Setup

Validation is built into the train/test split:
- **Holdout:** Australian Open 2024
- **Cutoff:** 2023-12-31 (all training data before this date)

The holdout event is extracted from the Sackmann data by matching tournament name and year.

## Adding New Tournaments

To add a new validation set (e.g., Indian Wells 2026):

1. Create a CSV matching the Sackmann schema with columns:
   `tourney_id, tourney_name, tourney_date, surface, tourney_level, match_num,
   winner_id, winner_name, winner_rank, winner_rank_points, winner_seed, winner_age, winner_ht,
   loser_id, loser_name, loser_rank, loser_rank_points, loser_seed, loser_age, loser_ht,
   score, round, minutes, w_ace, w_df, w_svpt, w_1stIn, w_1stWon, w_2ndWon, w_SvGms,
   w_bpSaved, w_bpFaced, l_ace, l_df, l_svpt, l_1stIn, l_1stWon, l_2ndWon, l_SvGms,
   l_bpSaved, l_bpFaced`

2. Place it here as `{tour}_{event}_{year}.csv` (e.g., `atp_indian_wells_2026.csv`)

3. Pass `--test-event "Indian Wells" --test-year 2026` to the CLI

Note: Indian Wells 2026 is future work — requires scraping as it's not yet in Sackmann repos.
