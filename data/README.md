# Data Directory

## Directory Structure

```
data/
  raw/
    tennis_atp/          # Jeff Sackmann ATP repo (cloned)
    tennis_wta/          # Jeff Sackmann WTA repo (cloned)
    sources/
      tml/               # Tennis Match Live raw downloads (intermediate)
  processed/             # Feature parquets (generated, gitignored)
  validation/            # Held-out tournament results for forward-testing
```

## Data Sources

### 1. Sackmann ATP & WTA (Primary)

- **Repo:** [github.com/JeffSackmann/tennis_atp](https://github.com/JeffSackmann/tennis_atp), [tennis_wta](https://github.com/JeffSackmann/tennis_wta)
- **License:** CC BY-NC-SA 4.0
- **Coverage:**
  - ATP main-draw: 1968--2024 (original Sackmann), 198,454 total matches
  - WTA main-draw: 1968--2024 (original Sackmann), 160,754 total matches
  - Plus: qual/challengers (ATP 1978--2024), futures (ATP 1991--2024), qual/ITF (WTA 1968--2024)
  - Rankings, player metadata files included
- **Format:** CSV, 49 columns per file (see Schema below)
- **Provenance:** Cloned repos with their own `.git` history preserved

### 2. TML Augmentation (ATP 2025--2026)

- **Source:** Tennis Match Live database export
- **Files:** `data/raw/sources/tml/2025.csv`, `2026.csv`, `ATP_Database.csv`
- **Purpose:** Provided ATP match data for 2025 and early 2026 before Sackmann updated
- **Processing:** `scripts/convert_tml_to_sackmann.py` converts TML's 50-column format (has extra `indoor` field) to Sackmann's 49-column schema and writes the result into `tennis_atp/atp_matches_2025.csv` and `atp_matches_2026.csv`
- **ATP_Database.csv:** TML player lookup table (12 columns, latin1 encoding). Used for player ID mapping during conversion
- **Note:** TML raw files are kept for provenance. The converted Sackmann-format files in `tennis_atp/` are the ones used by the pipeline

### 3. Scraped WTA 2025--2026

- **Source:** Various: tennisabstract.com, Wikipedia grand slam draws
- **Scripts:** `scripts/scrape_wta_tennisabstract.py`, `scripts/scrape_grand_slams_wiki.py`, `scripts/fill_wta_nov_dec_2025.py`
- **Coverage:** WTA main-draw 2025 (2,416 matches) and 2026 through early March (246 matches, excluding Indian Wells)
- **Note:** WTA 2026 intentionally excludes Indian Wells -- those matches live in the validation set

### 4. Scraped ATP Feb--Mar 2026 Fill

- **Source:** Various
- **Script:** `scripts/fill_atp_feb_mar_2026.py`
- **Purpose:** Fills ATP 2026 gaps between TML's last update and the present

## Year Coverage Summary

| Tour | Years | Source | Matches |
|------|-------|--------|---------|
| ATP  | 1968--2024 | Sackmann (original) | ~195k |
| ATP  | 2025 | TML, converted to Sackmann format | 2,944 |
| ATP  | 2026 (Jan--Mar, excl. Indian Wells) | TML + scraped fill | 514 |
| WTA  | 1968--2024 | Sackmann (original) | ~158k |
| WTA  | 2025 | Scraped (tennisabstract, Wikipedia) | 2,416 |
| WTA  | 2026 (Jan--Mar, excl. Indian Wells) | Scraped | 246 |

## Schema (49 Columns)

All main-draw match files share this schema (from Sackmann's `matches_data_dictionary.txt`):

| Column | Description |
|--------|-------------|
| `tourney_id` | Unique tournament ID, e.g. `2024-0404`. First 4 chars = year |
| `tourney_name` | Tournament name |
| `surface` | Hard, Clay, Grass, Carpet |
| `draw_size` | Number of players (often rounded to power of 2) |
| `tourney_level` | G=Grand Slam, M=Masters, A=Tour, C=Challenger, etc. |
| `tourney_date` | YYYYMMDD, usually Monday of tournament week |
| `match_num` | Match identifier within tournament |
| `winner_id` | Sackmann player ID for winner |
| `winner_seed` | Seed number (empty if unseeded) |
| `winner_entry` | WC=wild card, Q=qualifier, LL=lucky loser, PR=protected ranking |
| `winner_name` | Full name |
| `winner_hand` | R=right, L=left, U=unknown |
| `winner_ht` | Height in cm |
| `winner_ioc` | 3-letter country code |
| `winner_age` | Age in years at tourney_date |
| `loser_id` through `loser_age` | Same fields for the loser |
| `score` | Match score, e.g. `6-4 7-6(3)` |
| `best_of` | 3 or 5 |
| `round` | F, SF, QF, R16, R32, R64, R128, RR, BR, ER |
| `minutes` | Match duration |
| `w_ace` through `w_bpFaced` | Winner serve stats (ace, df, svpt, 1stIn, 1stWon, 2ndWon, SvGms, bpSaved, bpFaced) |
| `l_ace` through `l_bpFaced` | Loser serve stats (same 9 fields) |
| `winner_rank` | ATP/WTA rank at tourney_date |
| `winner_rank_points` | Ranking points |
| `loser_rank` | Loser rank |
| `loser_rank_points` | Loser ranking points |

## Validation Set

### Indian Wells 2026

Held-out forward-test data, scraped from tennisexplorer.com on 2026-03-14.

| File | Tour | Matches | Rounds |
|------|------|---------|--------|
| `indian_wells_2026_atp.csv` | ATP | 93 | R128--SF |
| `indian_wells_2026_wta.csv` | WTA | 96 | R128--F |

**What's populated:** tourney metadata, player identifiers (name, ID, seed, entry, hand, height, IOC), score, round.

**What's empty:** serve/return stats (w_ace etc.), minutes, ages, rankings -- not available from results-only scraping.

**Separation guarantee:** Indian Wells matches are excluded from the 2026 training files (`atp_matches_2026.csv` has 0 IW matches; `wta_matches_2026.csv` has 0 IW matches after cleanup on 2026-03-14).

See `data/validation/README.md` for full details and caveats.

## Processed Data

`data/processed/` holds feature parquets generated by `tennis-predict --tour {atp|wta} build-features`. These are gitignored and must be regenerated when raw data changes.

## How to Refresh Data

1. **ATP 1968--2024:** `cd data/raw/tennis_atp && git pull` (Sackmann updates during the season)
2. **WTA 1968--2024:** `cd data/raw/tennis_wta && git pull`
3. **ATP 2025--2026:** Re-run `scripts/convert_tml_to_sackmann.py` with fresh TML exports, or wait for Sackmann to update
4. **WTA 2025--2026:** Re-run scraping scripts (`scrape_wta_tennisabstract.py`, etc.)
5. **Rebuild features:** `tennis-predict --tour atp build-features && tennis-predict --tour wta build-features`

## Known Gaps and Caveats

1. **ATP 2025--2026 serve stats:** TML data includes serve stats; scraped fill data may have gaps
2. **WTA 2025--2026 serve stats:** Scraped data has incomplete or missing serve stats for most matches
3. **ATP 2026 Indian Wells:** Final not yet played at time of scrape (2026-03-14)
4. **WTA validation bracket:** Minor bracket inconsistencies (5 QFs instead of 4) due to scraping artifacts -- does not affect ML model
5. **Player ID matching:** A handful of players in 2025--2026 data have no Sackmann ID (new/minor tour players not in historical data)
6. **TML ATP_Database.csv encoding:** latin1, not UTF-8. Contains accented player names
7. **Doubles/futures/qual data:** Present in the Sackmann repos but not currently used by the prediction pipeline

## License

- Sackmann ATP/WTA data: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- Scraped data: collected for research purposes, no redistribution license
- TML data: proprietary source, intermediate files kept for provenance only
