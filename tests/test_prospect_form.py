"""Form on the MLB prospect cards: a promotion inside the window, the event-type fallback where Statcast is missing,
and the whole-season null."""
from datetime import date, timedelta

import pandas as pd
import pytest

from v2.form import form
from v2.prospects.form import valued

AS_OF = date(2026, 12, 1)
PROMOTED = date(2026, 8, 1)
STATCAST_LEAGUE, FEED_LEAGUE = 1, 2  # Triple-A with Savant tracking, and a league read from the feed alone
STATCAST_RV = {"single": 0.5, "field_out": -0.3}


def _plays(batter: int, league: int, first_pk: int, start: date, events: list[str], games: int = 10) -> list[dict]:
    return [{"date": start + timedelta(days=i), "game_pk": first_pk + i, "at_bat_number": n + 1, "league_id": league,
             "batter": batter, "pitcher": 99, "event_type": e}
            for i in range(games) for n, e in enumerate(events)]


def test_promotion_fallback_and_whole_season_null():
    # Batter 1 hits at his league's average for 10 games (a single and an out), then is promoted to a league read
    # from the feed, where he singles twice a game. Batter 2 plays only those 10 games there, a single and an out each.
    plays = pd.DataFrame(
        _plays(1, STATCAST_LEAGUE, 100, PROMOTED - timedelta(days=20), ["single", "field_out"])
        + _plays(1, FEED_LEAGUE, 200, PROMOTED, ["single", "single"])
        + _plays(2, FEED_LEAGUE, 300, PROMOTED, ["single", "field_out"]))
    first = plays[plays["league_id"].eq(STATCAST_LEAGUE)]
    savant = first.assign(rv=first["event_type"].map(STATCAST_RV))[["game_pk", "at_bat_number", "batter", "rv"]]
    pas = valued(plays, savant)
    # The feed league's plays take each event's Statcast average: its average plate appearance is
    # (20 x 0.5 + 10 x 0.5 - 10 x 0.3) / 40 = 0.3, so batter 1's singles there are worth 0.5 - 0.3 = 0.2 each.
    assert pas.groupby("source").size().to_dict() == {"statcast": 20, "linear_weight": 40}
    out = form(pas, AS_OF, relievers=set()).set_index(["player_id", "role"])["form"]
    # Last 10 games (all after the promotion) at +0.2 against a season of (20 x 0 + 20 x 0.2) / 40 = 0.1.
    # Unadjusted, the jump in scoring from one league to the other would read twice as hot: 100 x (0.5 - 0.3) = 20.
    assert out[(1, "bat")] == pytest.approx(10.0)
    # Batter 2's 10 games are his whole season: no form.
    assert (2, "bat") not in out
