"""Form on the MLB player cards: last 10 games or 3 appearances against the season, anchored on the player's own games."""
from datetime import date, timedelta

import pandas as pd
import pytest

from v2.form import BATTER_GAMES, PITCHER_APPEARANCES, form

LAST_DAY = date(2026, 9, 27)
AS_OF = date(2026, 12, 1)  # the offseason: the window still reaches back to each player's last games


def _games(batter: int, pitcher: int, days: list[date], pa: int, rv: float, first_pk: int) -> list[dict]:
    return [{"date": d, "game_pk": first_pk + i, "batter": batter, "pitcher": pitcher, "rv": rv}
            for i, d in enumerate(days) for _ in range(pa)]


def _days(n: int, last: date) -> list[date]:
    return [last - timedelta(days=n - 1 - i) for i in range(n)]


def test_form_windows_offseason_anchor_and_pitcher_sign():
    rows = (
        # Batter 1 against pitcher 9: 10 early games at 0, then 10 at +0.1 ending with the season.
        _games(1, 9, _days(BATTER_GAMES, LAST_DAY - timedelta(days=40)), 4, 0.0, 100)
        + _games(1, 9, _days(BATTER_GAMES, LAST_DAY), 4, 0.1, 200)
        # Batter 2: exactly 10 games, so the window is his whole season. Pitcher 8 faces him in each.
        + _games(2, 8, _days(BATTER_GAMES, LAST_DAY), 4, 0.1, 300)
        # Pitcher 7: exactly 3 appearances, his whole season.
        + _games(3, 7, _days(PITCHER_APPEARANCES, LAST_DAY), 4, 0.1, 500)
        # A game dated on as_of itself is not yet part of the window.
        + _games(1, 9, [AS_OF], 4, 5.0, 400)
    )
    out = form(pd.DataFrame(rows), AS_OF).set_index(["player_id", "role"])["form"]
    # Batter 1: 100 x (0.1 - 0.05) = +5.0 runs per 100 PA.
    assert out[(1, "bat")] == pytest.approx(5.0)
    assert (2, "bat") not in out
    # Pitcher 9 pitched in all 20 of batter 1's games; his last 3 at +0.1 against a season of 0.05 is a cold
    # stretch for him: -5.0 per 100 batters faced.
    assert out[(9, "pit")] == pytest.approx(-5.0)
    # Pitcher 8 has 10 appearances, more than his 3, all at the same rate: form 0.
    assert out[(8, "pit")] == pytest.approx(0.0)
    assert (7, "pit") not in out
