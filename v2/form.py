"""Form on the MLB player cards: a player's last 14 days against his own season, in runs per 100 plate appearances.

``form`` = run value per 100 plate appearances over the 14 days before ``as_of`` minus the same rate over his
regular season through the day before ``as_of``. A plate appearance's run value is Statcast's ``delta_run_exp``
summed over its pitches (the change in the batting team's run expectancy). Pitchers are rated per 100 batters
faced with the sign flipped, so positive is a hot stretch on every card. A pitcher's card (position group SP or RP)
shows his pitching form and every other card his batting form.

Form is null when the player has fewer than ``MIN_SAMPLE`` plate appearances (batters faced) in the window, or none
in the season before the window starts (the stretch would be his whole season, so form is zero by construction).
Out of season the window holds no games and every value is null.

Window and minimum, from the 2024-2026 regular seasons (weekly cut dates from May 1): an everyday hitter gets about
55 plate appearances in 14 days and a starter two or three starts (median 48 batters faced). Seven days is pure
noise (the stretch carries nothing into the next seven days); 14 is the shortest window whose stretch carries a
trace forward (about 3% of it, the same as 21 and 28 days). A minimum of 20 keeps 77% of hitters and 95% of starters
with any plate appearance in the window and the relievers in regular use (54%), and drops cameos whose rate one swing
decides. Even at 20 most of the spread is sampling noise (one plate appearance has a run value SD of 0.44 runs), so
form describes a stretch; it is not a forecast.

Runs in ``players.yml`` after the grades (which republish ``player_values`` with ``form`` null), and writes only
the rows whose value changed, so an unchanged board (the offseason) costs no write and no site revalidation.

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

WINDOW_DAYS = 14
MIN_SAMPLE = 20
PITCHER_GROUPS = {"SP", "RP"}
SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"
COLUMNS = ["game_type", "game_date", "game_pk", "at_bat_number", "batter", "pitcher", "events", "delta_run_exp"]


def plate_appearances(pitches: pd.DataFrame) -> pd.DataFrame:
    """One row per completed plate appearance: (date, batter, pitcher, rv) with rv in batting-team runs."""
    p = pitches.assign(delta_run_exp=pd.to_numeric(pitches["delta_run_exp"], errors="coerce"),
                       done=pitches["events"].notna())
    pa = p.groupby(["game_pk", "at_bat_number"]).agg(
        date=("game_date", "first"), batter=("batter", "first"), pitcher=("pitcher", "first"),
        rv=("delta_run_exp", "sum"), done=("done", "any"))
    pa = pa[pa["done"]].reset_index(drop=True)
    pa["date"] = pd.to_datetime(pa["date"]).dt.date
    return pa[["date", "batter", "pitcher", "rv"]]


def form(pas: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """Rows (player_id, role, form, window_n) for every batter and pitcher that clears the minimum."""
    start = as_of - timedelta(days=WINDOW_DAYS)
    season = pas[pas["date"] < as_of]
    parts = []
    for role, actor, sign in (("bat", "batter", 1.0), ("pit", "pitcher", -1.0)):
        g = season.groupby(actor)
        before = season[season["date"] < start].groupby(actor).size()
        win = season[season["date"] >= start].groupby(actor)["rv"].agg(["size", "mean"])
        win = win[(win["size"] >= MIN_SAMPLE) & win.index.isin(before.index)]
        value = sign * 100 * (win["mean"] - g["rv"].mean().reindex(win.index))
        parts.append(pd.DataFrame({"player_id": win.index.astype("int64"), "role": role,
                                   "form": value.round(1).to_numpy(), "window_n": win["size"].to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def latest_final_date(start: date, end: date) -> date | None:
    """The latest official date from ``start`` to ``end`` with a regular-season game played to a finish."""
    response = requests.get(SCHEDULE_URL, params={"sportId": 1, "gameType": "R", "startDate": str(start),
                                                  "endDate": str(end)}, timeout=60)
    response.raise_for_status()
    played = [date.fromisoformat(g["officialDate"]) for d in response.json()["dates"] for g in d["games"]
              if g["status"]["abstractGameState"] == "Final" and g["status"]["detailedState"] not in INACTIVE_GAME_STATUSES]
    return max(played, default=None)


def window_plate_appearances(as_of: date) -> pd.DataFrame:
    """The season's plate appearances through the day before ``as_of``, refusing a cache that misses the window's games."""
    end = as_of - timedelta(days=1)
    path = STATCAST_DIR / f"statcast_{end.year}.parquet"
    pas = (plate_appearances(regular_season_pitches(pd.read_parquet(path, columns=COLUMNS), end.year))
           if path.exists() else pd.DataFrame(columns=["date", "batter", "pitcher", "rv"]))
    pas = pas[pas["date"] <= end]
    start = as_of - timedelta(days=WINDOW_DAYS)
    cached = max(pas.loc[pas["date"] >= start, "date"], default=None)
    scheduled = latest_final_date(start, end)
    if cached != scheduled:
        raise ValueError(f"Statcast cache {path.name} ends its {start} to {end} window at {cached}, "
                         f"but regular-season games were played through {scheduled}; refresh the cache first")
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
    values = card_form(published, form(window_plate_appearances(args.as_of), args.as_of))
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
