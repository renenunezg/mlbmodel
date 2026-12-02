"""Form on the MLB prospect cards: the windows and season comparison of ``v2/form.py`` applied to minor-league plate appearances.

A prospect's games are every regular-season game he played at Triple-A through the complex and Dominican Summer
leagues (Stats API sports 11 to 16) in the latest season with minor-league games before the date; the Arizona Fall
League and the winter leagues (sport 17) are left out, and so are MLB games. A promotion inside the window counts:
the window is his last games wherever he played them.

Each plate appearance is valued in runs to the batting team:

- Triple-A and the Florida State League: Statcast ``delta_run_exp`` summed over the plate appearance's pitches, as on
  the MLB cards, joined to the feed's play by game and at-bat number.
- Every other level (Double-A, High-A, the other Single-A leagues, rookie ball) and any Triple-A or FSL plate
  appearance the Savant cache lacks: the average ``delta_run_exp`` of the play's event type on the same season's
  Triple-A and FSL plate appearances (its linear weight). The feed cache keeps no base-out state, so these values
  carry the event's average run expectancy change rather than its change in that game's base-out situation.

Every plate appearance is then measured against its league's average plate appearance that season, so moving to a
league with more or less scoring reads as neither a hot nor a cold stretch and the two valuations share a zero.
For a prospect who stayed in one league this changes nothing (the same constant leaves both rates). The league
average does not adjust for the better competition a promotion brings.

The prospect scoring (``score.py``) computes form with the rest of the board and publishes it in the same insert.
This module's command fills or refreshes ``form`` on the live board in place, without a rescore, writing only the
rows whose value changed.

Usage:
    python -m v2.prospects.form [--as-of 2026-12-01] [--no-write]
"""
from __future__ import annotations

import argparse
import logging
from datetime import UTC, date, datetime

import pandas as pd

from backend.data.game_types import regular_season_pitches
from backend.log import setup_logging
from v2 import form as mlb_form
from v2.players.inputs import STATCAST_DIR
from v2.prospects import feeds

log = logging.getLogger(__name__)

MINOR_SPORT_IDS = (11, 12, 13, 14, 15, 16)
SAVANT_LEVELS = ("aaa", "fsl")  # minor-league Statcast caches that carry delta_run_exp


def feed_plate_appearances(season: int) -> pd.DataFrame:
    """Every play with a result in the season's minor-league feeds: date, game_pk, at_bat_number, league_id, batter,
    pitcher, event_type."""
    frames = []
    for sport_id in MINOR_SPORT_IDS:
        games = feeds.read_kind(sport_id, season, "games")
        plays = feeds.read_kind(sport_id, season, "plays")
        if games.empty or plays.empty:
            continue
        plays = plays[["game_pk", "batter", "pitcher", "event_type"]].copy()
        plays["at_bat_number"] = plays.groupby("game_pk").cumcount() + 1  # rows keep the feed's play order
        game = games.drop_duplicates("game_pk").set_index("game_pk")
        plays["date"] = pd.to_datetime(plays["game_pk"].map(game["date"])).dt.date
        plays["league_id"] = plays["game_pk"].map(game["league_id"])
        frames.append(plays[plays["event_type"].notna()])
    if not frames:
        return pd.DataFrame(columns=["date", "game_pk", "at_bat_number", "league_id", "batter", "pitcher", "event_type"])
    return pd.concat(frames, ignore_index=True)


def savant_plate_appearances(season: int) -> pd.DataFrame:
    """The season's Triple-A and FSL plate appearances from Statcast: game_pk, at_bat_number, batter, rv."""
    frames = []
    for level in SAVANT_LEVELS:
        path = STATCAST_DIR / f"statcast_{level}_{season}.parquet"
        if path.exists():
            pitches = regular_season_pitches(pd.read_parquet(path, columns=mlb_form.COLUMNS), season)
            frames.append(mlb_form.plate_appearances(pitches)[["game_pk", "at_bat_number", "batter", "rv"]])
    if not frames:
        raise FileNotFoundError(f"No Triple-A or FSL Statcast cache for {season}; the linear weights have nothing to fit on")
    return pd.concat(frames, ignore_index=True)


def valued(plays: pd.DataFrame, savant: pd.DataFrame) -> pd.DataFrame:
    """Plays with ``rv``: the Statcast value where the play is in ``savant`` (same game, at-bat number and batter),
    else its event type's mean Statcast value, centred on the league's average plate appearance."""
    key = ["game_pk", "at_bat_number", "batter"]
    out = plays.merge(savant[key + ["rv"]].drop_duplicates(["game_pk", "at_bat_number"]), on=key, how="left")
    weights = out.dropna(subset=["rv"]).groupby("event_type")["rv"].mean()
    unweighted = set(out.loc[out["rv"].isna(), "event_type"]) - set(weights.index)
    if unweighted:
        counts = out.loc[out["event_type"].isin(unweighted), "event_type"].value_counts()
        log.info(f"prospect form: dropping {int(counts.sum())} plays whose event type never appears in the Statcast "
                 f"plate appearances: {counts.to_dict()}")
    out["source"] = out["rv"].notna().map({True: "statcast", False: "linear_weight"})
    out["rv"] = out["rv"].fillna(out["event_type"].map(weights))
    out = out.dropna(subset=["rv"])
    out["rv"] = out["rv"] - out.groupby("league_id")["rv"].transform("mean")
    return out


def season_plate_appearances(as_of: date) -> pd.DataFrame:
    """The latest minor-league regular season's valued plate appearances before ``as_of``."""
    for season in (as_of.year, as_of.year - 1):
        plays = feed_plate_appearances(season)
        plays = plays[plays["date"] < as_of]
        if not plays.empty:
            pas = valued(plays, savant_plate_appearances(season))
            shares = pas.groupby("source").size() / len(pas)
            log.info(f"prospect form: {season} through {pas['date'].max()}, {len(pas):,} plate appearances, "
                     f"{shares.round(3).to_dict()}")
            return pas
    raise ValueError(f"No minor-league plate appearances cached for {as_of.year} or {as_of.year - 1}")


def card_form(population: pd.DataFrame, as_of: date) -> pd.Series:
    """Each prospect's form by his card's role (``position_group`` SP or RP pitch, any other bats), aligned with
    ``population``'s rows; NaN when he has none."""
    pas = season_plate_appearances(as_of)
    relievers = set(population.loc[population["position_group"].eq("RP"), "player_id"].astype("int64"))
    return mlb_form.card_form(population, mlb_form.form(pas, as_of, relievers))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--as-of", type=date.fromisoformat, default=datetime.now(UTC).date())
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    setup_logging()
    board = mlb_form.live("prospect_values")
    values = pd.Series(card_form(board, args.as_of).to_numpy(), index=board["player_id"].astype("int64").to_numpy())
    log.info(f"prospect form as of {args.as_of}: {values.notna().sum()} of {len(values)} prospects have one")
    updates = mlb_form.changed(board.set_index(board["player_id"].astype("int64"))["form"], values)
    if args.no_write:
        log.info(f"{len(updates)} rows would change; not writing")
    elif updates.empty:
        log.info("prospect form unchanged; skipping the write")
    else:
        mlb_form.publish(updates, "prospect_values")


if __name__ == "__main__":
    main()
