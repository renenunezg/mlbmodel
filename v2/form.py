"""Form on the MLB player cards: a player's latest games against his own season, in runs per 100 plate appearances.

``form`` for a batter = run value per 100 plate appearances over his last 10 games minus the same rate over his
whole season; for a pitcher, over his last 3 appearances per 100 batters faced, with the sign flipped so positive is
a hot stretch on every card. A plate appearance's run value is Statcast's ``delta_run_exp`` summed over its pitches
(the change in the batting team's run expectancy). A pitcher's card (position group SP or RP) shows his pitching form
and every other card his batting form.

The season is the latest regular season with games before ``as_of`` and the window is anchored on each player's own
latest games, so out of season the cards show how his season ended. Form is null when the player has no more games
in the season than the window holds (the stretch would be his whole season, so there is nothing to compare it with).
Games are ordered by date, then by game_pk within a doubleheader.

There is no plate-appearance minimum. Ten games give 20 or more plate appearances to 96% of 2026 hitters (median 34),
so a 20 PA floor would change almost nothing. Three relief appearances are usually 10 to 19 batters faced, so a
floor would remove almost every reliever. A reliever's form is the noisiest on the board (one plate appearance has
a run value SD of 0.44 runs, about 13 runs per 100 over 12 batters): it describes his last three outings and is not
a forecast.

Runs in ``players.yml`` after the grades (which republish ``player_values`` with ``form`` null), and writes only the
rows whose value changed, so an unchanged board (the offseason) costs no write and no site revalidation.

Usage:
    python -m v2.form [--as-of 2026-09-15] [--no-write]
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import requests
from sqlalchemy import text

from backend.data.game_types import INACTIVE_GAME_STATUSES, regular_season_pitches
from backend.db import engine
from backend.log import setup_logging
from v2.players.inputs import STATCAST_DIR

log = logging.getLogger(__name__)

BATTER_GAMES = 10
PITCHER_APPEARANCES = 3
PITCHER_GROUPS = {"SP", "RP"}
SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"
COLUMNS = ["game_type", "game_date", "game_pk", "at_bat_number", "batter", "pitcher", "events", "delta_run_exp"]


def plate_appearances(pitches: pd.DataFrame) -> pd.DataFrame:
    """One row per completed plate appearance: (date, game_pk, batter, pitcher, rv) with rv in batting-team runs."""
    p = pitches.assign(delta_run_exp=pd.to_numeric(pitches["delta_run_exp"], errors="coerce"),
                       done=pitches["events"].notna())
    pa = p.groupby(["game_pk", "at_bat_number"]).agg(
        date=("game_date", "first"), batter=("batter", "first"), pitcher=("pitcher", "first"),
        rv=("delta_run_exp", "sum"), done=("done", "any"))
    pa = pa[pa["done"]].reset_index()
    pa["date"] = pd.to_datetime(pa["date"]).dt.date
    return pa[["date", "game_pk", "batter", "pitcher", "rv"]]


def form(pas: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """Rows (player_id, role, form, window_n) for every batter and pitcher with more games than his window."""
    season = pas[pas["date"] < as_of]
    parts = []
    for role, actor, sign, games in (("bat", "batter", 1.0, BATTER_GAMES), ("pit", "pitcher", -1.0, PITCHER_APPEARANCES)):
        g = (season.groupby([actor, "game_pk"]).agg(date=("date", "first"), n=("rv", "size"), rv=("rv", "sum"))
             .reset_index().sort_values(["date", "game_pk"], ascending=False))
        g["back"] = g.groupby(actor).cumcount()
        total = g.groupby(actor)[["n", "rv"]].sum().assign(games=g.groupby(actor).size())
        win = g[g["back"] < games].groupby(actor)[["n", "rv"]].sum()
        win = win[total["games"].reindex(win.index) > games]
        value = sign * 100 * (win["rv"] / win["n"] - (total["rv"] / total["n"]).reindex(win.index))
        parts.append(pd.DataFrame({"player_id": win.index.astype("int64"), "role": role,
                                   "form": value.round(1).to_numpy(), "window_n": win["n"].to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def latest_final_date(start: date, end: date) -> date | None:
    """The latest official date from ``start`` to ``end`` with a regular-season game played to a finish."""
    response = requests.get(SCHEDULE_URL, params={"sportId": 1, "gameType": "R", "startDate": str(start),
                                                  "endDate": str(end)}, timeout=60)
    response.raise_for_status()
    played = [date.fromisoformat(g["officialDate"]) for d in response.json()["dates"] for g in d["games"]
              if g["status"]["abstractGameState"] == "Final" and g["status"]["detailedState"] not in INACTIVE_GAME_STATUSES]
    return max(played, default=None)


def season_plate_appearances(as_of: date) -> pd.DataFrame:
    """The latest season's plate appearances before ``as_of``, refusing a cache that trails the Stats API schedule."""
    end = as_of - timedelta(days=1)
    pas = None
    for year in (end.year, end.year - 1):
        path = STATCAST_DIR / f"statcast_{year}.parquet"
        if path.exists():
            pas = plate_appearances(regular_season_pitches(pd.read_parquet(path, columns=COLUMNS), year))
            pas = pas[pas["date"] <= end]
            if not pas.empty:
                break
    if pas is None or pas.empty:
        raise ValueError(f"No regular-season Statcast plate appearances for {end.year} or {end.year - 1}")
    cached = pas["date"].max()
    scheduled = latest_final_date(cached, end)
    if scheduled != cached:
        raise ValueError(f"The Statcast cache ends at {cached}, but regular-season games were played through "
                         f"{scheduled}; refresh the cache first")
    return pas


def card_form(population: pd.DataFrame, values: pd.DataFrame) -> pd.Series:
    """Each published player's form by his card's role, indexed by player_id (NaN when he has none)."""
    role = np.where(population["position_group"].isin(PITCHER_GROUPS), "pit", "bat")
    keys = pd.MultiIndex.from_arrays([population["player_id"].astype("int64"), role])
    return pd.Series(values.set_index(["player_id", "role"])["form"].reindex(keys).to_numpy(),
                     index=population["player_id"].astype("int64").to_numpy(), name="form")


def live() -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(text("SELECT player_id, position_group, form FROM player_values"), conn)


def changed(current: pd.Series, new: pd.Series) -> pd.Series:
    """The new values that differ from the published ones (NaN is a value to write: it clears a stale form)."""
    current = current.reindex(new.index).astype(float)
    both_null = current.isna() & new.isna()
    return new[~both_null & ~np.isclose(current.fillna(np.inf), new.fillna(np.inf), rtol=0, atol=0.05)]


def publish(updates: pd.Series) -> None:
    rows = [{"player_id": int(pid), "form": None if pd.isna(v) else float(v)} for pid, v in updates.items()]
    with engine.begin() as conn:
        conn.execute(text("UPDATE player_values p SET form = i.form FROM jsonb_to_recordset(CAST(:rows AS jsonb)) "
                          "AS i(player_id bigint, form numeric) WHERE p.player_id = i.player_id"),
                     {"rows": json.dumps(rows)})
    log.info(f"updated form on {len(rows)} player_values rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--as-of", type=date.fromisoformat, default=datetime.now(UTC).date())
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    setup_logging()
    published = live()
    values = card_form(published, form(season_plate_appearances(args.as_of), args.as_of))
    log.info(f"form as of {args.as_of}: {values.notna().sum()} of {len(values)} published players have one")
    updates = changed(published.set_index(published["player_id"].astype("int64"))["form"], values)
    if args.no_write:
        log.info(f"{len(updates)} rows would change; not writing")
    elif updates.empty:
        log.info("form unchanged; skipping the write")
    else:
        publish(updates)


if __name__ == "__main__":
    main()
