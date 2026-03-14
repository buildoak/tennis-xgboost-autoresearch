"""Data loading and synchronization for ATP and WTA Sackmann repositories."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

from tennis_predict.config import (
    DEFAULT_START_YEAR,
    MATCH_FILE_PREFIXES,
    RANKING_FILE_PREFIXES,
    SACKMANN_REPOS,
)


def sync_repo(tour: str, destination: Path, refresh: bool = False) -> Path:
    """Clone or pull a Sackmann tennis data repository.

    Args:
        tour: 'atp' or 'wta'
        destination: target directory for the git clone
        refresh: if True, pull latest changes
    """
    destination = destination.resolve()
    if destination.exists() and (destination / ".git").exists():
        if refresh:
            subprocess.run(
                ["git", "-C", str(destination), "pull", "--ff-only"], check=True
            )
        return destination

    url = SACKMANN_REPOS[tour]
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", url, str(destination)], check=True
    )
    return destination


def main_match_files(
    raw_repo_dir: Path, tour: str, start_year: int = DEFAULT_START_YEAR
) -> list[Path]:
    """Find main-tour match CSV files, excluding qualifiers and ITF."""
    prefix = MATCH_FILE_PREFIXES[tour]
    candidates = sorted(raw_repo_dir.glob(f"{prefix}_*.csv"))
    files: list[Path] = []
    for path in candidates:
        stem = path.stem
        if "qual" in stem or "itf" in stem or "futures" in stem or "chall" in stem:
            continue
        year_token = stem.split("_")[-1]
        if not year_token.isdigit():
            continue
        if int(year_token) < start_year:
            continue
        files.append(path)
    if not files:
        raise FileNotFoundError(
            f"No main-tour {tour.upper()} match files found in {raw_repo_dir}"
        )
    return files


def load_matches(
    raw_repo_dir: Path, tour: str, start_year: int = DEFAULT_START_YEAR
) -> pd.DataFrame:
    """Load and clean match data from Sackmann CSV files.

    Enforces temporal ordering by match_date, tourney_name, match_num.
    """
    frames: list[pd.DataFrame] = []
    for path in main_match_files(raw_repo_dir, tour, start_year=start_year):
        frame = pd.read_csv(path, low_memory=False)
        frame["source_year"] = int(path.stem.split("_")[-1])
        frames.append(frame)

    matches = pd.concat(frames, ignore_index=True)
    matches = matches.dropna(
        subset=["winner_id", "loser_id", "tourney_date", "match_num"]
    ).copy()

    integerish = [
        "winner_id", "loser_id", "winner_rank", "loser_rank",
        "winner_rank_points", "loser_rank_points", "winner_seed", "loser_seed",
        "match_num", "minutes",
        "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
        "w_SvGms", "w_bpSaved", "w_bpFaced",
        "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon",
        "l_SvGms", "l_bpSaved", "l_bpFaced",
    ]
    floatish = ["winner_age", "loser_age", "winner_ht", "loser_ht"]

    for column in integerish + floatish:
        if column in matches.columns:
            matches[column] = pd.to_numeric(matches[column], errors="coerce")

    matches["winner_id"] = matches["winner_id"].astype("int64")
    matches["loser_id"] = matches["loser_id"].astype("int64")
    matches["match_num"] = matches["match_num"].astype("int64")
    # tourney_date can be float (e.g. 20240101.0) in some data files
    matches["tourney_date"] = pd.to_numeric(matches["tourney_date"], errors="coerce")
    matches = matches.dropna(subset=["tourney_date"]).copy()
    matches["match_date"] = pd.to_datetime(
        matches["tourney_date"].astype(int).astype(str), format="%Y%m%d"
    )
    matches["surface"] = matches["surface"].fillna("Unknown")
    matches["tourney_name"] = matches["tourney_name"].fillna("Unknown")
    matches["round"] = matches["round"].fillna("Unknown")
    matches["tourney_level"] = matches["tourney_level"].fillna("Unknown")

    matches = matches.sort_values(
        by=["match_date", "tourney_name", "match_num", "winner_name", "loser_name"],
        kind="mergesort",
    ).reset_index(drop=True)
    return matches


def ranking_files(raw_repo_dir: Path, tour: str) -> list[Path]:
    """Find ranking CSV files for a given tour."""
    prefix = RANKING_FILE_PREFIXES[tour]
    files = sorted(raw_repo_dir.glob(f"{prefix}_*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No {tour.upper()} rankings files found in {raw_repo_dir}"
        )
    return files


def load_rankings(
    raw_repo_dir: Path, tour: str, start_year: int = DEFAULT_START_YEAR
) -> pd.DataFrame:
    """Load and clean rankings data from Sackmann CSV files."""
    frames: list[pd.DataFrame] = []
    for path in ranking_files(raw_repo_dir, tour):
        frame = pd.read_csv(
            path,
            usecols=["ranking_date", "rank", "player", "points"],
            low_memory=False,
        )
        frames.append(frame)

    rankings = pd.concat(frames, ignore_index=True)
    rankings = rankings.rename(columns={"player": "player_id"})
    for column in ("player_id", "rank", "points"):
        rankings[column] = pd.to_numeric(rankings[column], errors="coerce")

    rankings["ranking_date"] = pd.to_datetime(
        rankings["ranking_date"].astype(str), format="%Y%m%d", errors="coerce"
    )
    rankings = rankings.dropna(subset=["player_id", "ranking_date", "rank"]).copy()

    minimum_date = pd.Timestamp(year=max(start_year - 1, 1968), month=1, day=1)
    rankings = rankings.loc[rankings["ranking_date"] >= minimum_date].copy()
    rankings["player_id"] = rankings["player_id"].astype("int64")
    rankings = rankings.sort_values(
        ["player_id", "ranking_date", "rank"], kind="mergesort"
    )
    rankings = rankings.drop_duplicates(
        subset=["player_id", "ranking_date"], keep="first"
    )
    return rankings.reset_index(drop=True)


def event_slice(
    features: pd.DataFrame, event_name: str, year: int
) -> pd.DataFrame:
    """Extract rows matching a tournament name and year."""
    names = features["tourney_name"].fillna("")
    years = pd.to_datetime(features["match_date"]).dt.year
    mask = names.str.contains(event_name, case=False, na=False) & (years == year)
    return features.loc[mask].copy()
