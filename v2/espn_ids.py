"""Crosswalk from MLB Stats API person ids to ESPN athlete ids, published to ``mlb.player_espn_ids``.

The site serves MLB headshots from ESPN's CDN, which is keyed by ESPN's own athlete ids. Two sources:

1. The Smart Fantasy Baseball player id map (``MLBID``, ``ESPNID``), a maintained public sheet.
2. ESPN's 30 public MLB rosters, matched to the Stats API person record of every published player
   (``player_values`` and ``prospect_values``) on full name plus birth date. A match is taken only when the
   name and birth date pick exactly one ESPN athlete and exactly one published player.

Where the two disagree the roster match wins: on 2026-12-01 all 8 such players were right on the roster and wrong
in SFBB (a retired ESPN id, or another player of the same name). Each source is cut to one-to-one pairs first, so no
ESPN id is published for two players: a missing row falls back to MLB's own photo on the site, a wrong row shows
somebody else's face.

Usage:
    python -m v2.espn_ids [--no-write]
"""
from __future__ import annotations

import argparse
import io
import logging
import re
import unicodedata

import pandas as pd
import requests
from sqlalchemy import text

from backend.db import engine
from backend.log import setup_logging

log = logging.getLogger(__name__)

# smartfantasybaseball.com/PLAYERIDMAPCSV redirects here; its own server refuses python-requests (406).
SFBB_URL = "https://docs.google.com/spreadsheets/d/1JgczhD5VDQ1EiXqVG-blttZcVwbZd5_Ne_mefUGwJnk/pub?gid=0&single=true&output=csv"
ESPN_TEAMS_URL = "https://site.api.espn.com/apis/site/v2/sports/baseball/mlb/teams"
ESPN_ROSTER_URL = "https://site.api.espn.com/apis/site/v2/sports/baseball/mlb/teams/{team_id}/roster"
PEOPLE_URL = "https://statsapi.mlb.com/api/v1/people"
PEOPLE_BATCH = 150
ESPN_TEAMS = 30
MIN_ROWS = 3000  # the SFBB map alone held about 3,850 pairs on 2026-12-01
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def _get(url: str, **params) -> requests.Response:
    response = requests.get(url, params=params or None, timeout=60)
    response.raise_for_status()
    return response


def _name_key(name: str | None) -> str | None:
    """Lowercase ASCII letters and spaces, generational suffixes dropped: 'Luis Robert Jr.' -> 'luis robert'."""
    if not name:
        return None
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    tokens = [t for t in re.sub(r"[^a-z ]", " ", ascii_name.lower().replace(".", "").replace("'", "")).split()
              if t not in SUFFIXES]
    return " ".join(tokens) or None


def sfbb_pairs() -> pd.DataFrame:
    """MLBID -> ESPNID from the SFBB map; ids appearing in more than one pair are dropped."""
    frame = pd.read_csv(io.StringIO(_get(SFBB_URL).text), dtype=str, usecols=["MLBID", "ESPNID"])
    frame = frame.apply(lambda col: pd.to_numeric(col.str.strip(), errors="coerce")).dropna()
    frame = frame.astype("int64").drop_duplicates()
    frame = frame[(frame["MLBID"] > 0) & (frame["ESPNID"] > 0)]
    frame = frame[~frame["MLBID"].duplicated(keep=False) & ~frame["ESPNID"].duplicated(keep=False)]
    return frame.rename(columns={"MLBID": "player_id", "ESPNID": "espn_id"}).reset_index(drop=True)


def espn_roster() -> pd.DataFrame:
    """Every athlete on ESPN's MLB rosters with the name keys and birth date the match uses."""
    leagues = _get(ESPN_TEAMS_URL).json()["sports"][0]["leagues"][0]["teams"]
    team_ids = [int(t["team"]["id"]) for t in leagues]
    if len(team_ids) != ESPN_TEAMS:
        raise ValueError(f"ESPN lists {len(team_ids)} MLB teams, expected {ESPN_TEAMS}")
    rows = []
    for team_id in team_ids:
        for group in _get(ESPN_ROSTER_URL.format(team_id=team_id)).json()["athletes"]:
            for athlete in group["items"]:
                born = (athlete.get("dateOfBirth") or "")[:10]
                names = {athlete.get("fullName"), athlete.get("displayName"),
                         f"{athlete.get('firstName', '')} {athlete.get('lastName', '')}"}
                rows += [{"espn_id": int(athlete["id"]), "born": born, "name": key}
                         for key in {_name_key(n) for n in names} - {None} if born]
    return pd.DataFrame(rows).drop_duplicates()


def published_people() -> pd.DataFrame:
    """Name keys and birth date of every player the site shows, from the Stats API person records."""
    with engine.connect() as conn:
        ids = sorted({int(i) for i in conn.execute(text(
            "SELECT player_id FROM player_values UNION SELECT player_id FROM prospect_values")).scalars()})
    rows = []
    for start in range(0, len(ids), PEOPLE_BATCH):
        chunk = ids[start:start + PEOPLE_BATCH]
        for person in _get(PEOPLE_URL, personIds=",".join(map(str, chunk))).json().get("people", []):
            if not person.get("birthDate"):
                continue
            names = {person.get("fullName"), person.get("nameFirstLast"),
                     f"{person.get('firstName', '')} {person.get('lastName', '')}",
                     f"{person.get('useName', '')} {person.get('useLastName') or person.get('lastName', '')}"}
            rows += [{"player_id": int(person["id"]), "born": person["birthDate"][:10], "name": key}
                     for key in {_name_key(n) for n in names} - {None}]
    return pd.DataFrame(rows).drop_duplicates()


def roster_pairs(espn: pd.DataFrame, people: pd.DataFrame) -> pd.DataFrame:
    """Pairs whose name and birth date match exactly one ESPN athlete and exactly one published player."""
    joined = espn.merge(people, on=["name", "born"])[["player_id", "espn_id"]].drop_duplicates()
    unique = ~joined["player_id"].duplicated(keep=False) & ~joined["espn_id"].duplicated(keep=False)
    return joined[unique].reset_index(drop=True)


def crosswalk(sfbb: pd.DataFrame, roster: pd.DataFrame) -> pd.DataFrame:
    """Roster pairs, then the SFBB pairs that name neither a roster-matched player nor a roster-matched ESPN id.

    Each source is already one-to-one, so the result is too."""
    overridden = sfbb[sfbb["player_id"].isin(roster["player_id"]) | sfbb["espn_id"].isin(roster["espn_id"])]
    overridden = overridden.merge(roster, how="left", indicator=True).query("_merge == 'left_only'")
    if len(overridden):
        log.info(f"roster matches override {len(overridden)} SFBB pairs:\n{overridden[['player_id', 'espn_id']]}")
    keep = ~sfbb["player_id"].isin(roster["player_id"]) & ~sfbb["espn_id"].isin(roster["espn_id"])
    return pd.concat([roster, sfbb[keep]]).sort_values("player_id").reset_index(drop=True)


def publish(pairs: pd.DataFrame) -> None:
    """Write only the rows that changed, so an unchanged map leaves the table and the site's cache alone."""
    if len(pairs) < MIN_ROWS:
        raise ValueError(f"refusing to publish {len(pairs)} player_espn_ids rows (under {MIN_ROWS})")
    with engine.connect() as conn:
        live = dict(conn.execute(text("SELECT player_id, espn_id FROM player_espn_ids")).all())
    new = dict(zip(pairs["player_id"].astype(int), pairs["espn_id"].astype(int)))
    upserts = {p: e for p, e in new.items() if live.get(p) != e}
    deletes = [p for p in live if p not in new]
    if not upserts and not deletes:
        log.info(f"player_espn_ids unchanged ({len(live)} rows); skipping the publish")
        return
    # One statement each: the site_revalidate trigger posts to the site once per statement.
    with engine.begin() as conn:
        if deletes:
            conn.execute(text("DELETE FROM player_espn_ids WHERE player_id = ANY(:ids)"), {"ids": deletes})
        if upserts:
            conn.execute(text("INSERT INTO player_espn_ids (player_id, espn_id) "
                              "SELECT * FROM unnest(CAST(:players AS bigint[]), CAST(:espn AS bigint[])) "
                              "ON CONFLICT (player_id) DO UPDATE SET espn_id = EXCLUDED.espn_id, updated_at = now()"),
                         {"players": list(upserts), "espn": list(upserts.values())})
    log.info(f"player_espn_ids: {len(upserts)} upserted, {len(deletes)} deleted, {len(new)} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    setup_logging()
    sfbb = sfbb_pairs()
    roster = roster_pairs(espn_roster(), published_people())
    pairs = crosswalk(sfbb, roster)
    log.info(f"{len(sfbb)} SFBB pairs, {len(roster)} roster pairs "
             f"({len(roster.merge(sfbb, how='left', indicator=True).query('_merge == \"left_only\"'))} new), "
             f"{len(pairs)} published")
    if args.no_write:
        log.info("not writing")
    else:
        publish(pairs)


if __name__ == "__main__":
    main()
