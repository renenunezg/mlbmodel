"""Form on the MLB player cards: each role's game window against the season, anchored on the player's own games."""
from datetime import date, timedelta

import pandas as pd
import pytest

from v2.form import BATTER_GAMES, STARTER_APPEARANCES, form

LAST_DAY = date(2026, 9, 27)
AS_OF = date(2026, 12, 1)  # the offseason: the window still reaches back to each player's last games


def _games(batter: int, pitcher: int, days: list[date], pa: int, rv: float, first_pk: int) -> list[dict]:
    return [{"date": d, "game_pk": first_pk + i, "batter": batter, "pitcher": pitcher, "rv": rv}
            for i, d in enumerate(days) for _ in range(pa)]


def _days(n: int, last: date) -> list[date]:
    return [last - timedelta(days=n - 1 - i) for i in range(n)]


def test_form_windows_offseason_anchor_and_pitcher_sign():
    early, late = LAST_DAY - timedelta(days=40), LAST_DAY
    rows = (
        # Batter 1 against starter 9: 10 early games at 0, then 10 at +0.1 ending with the season.
        _games(1, 9, _days(BATTER_GAMES, early), 4, 0.0, 100) + _games(1, 9, _days(BATTER_GAMES, late), 4, 0.1, 200)
        # Batter 2: exactly 10 games, so the window is his whole season. Starter 8 faces him in each.
        + _games(2, 8, _days(BATTER_GAMES, late), 4, 0.1, 300)
        # Starter 7: exactly 3 appearances, his whole season.
        + _games(3, 7, _days(STARTER_APPEARANCES, late), 4, 0.1, 500)
        # Reliever 6: 6 early outings at 0, then 6 at +0.1 of 3 batters each. Five recent outings hold 15 batters,
        # so the window adds a sixth to reach 18 and a seventh (an early one) to reach 21.
        + _games(4, 6, _days(6, early), 3, 0.0, 600) + _games(4, 6, _days(6, late), 3, 0.1, 700)
        # Reliever 5: 5 outings of 5 batters reach 20 on their own, so a sixth stays out.
        + _games(5, 5, _days(6, late), 5, 0.1, 800)
        # A game dated on as_of itself is not yet part of the window.
        + _games(1, 9, [AS_OF], 4, 5.0, 400)
    )
    out = form(pd.DataFrame(rows), AS_OF, relievers={5, 6}).set_index(["player_id", "role"])["form"]
    # Batter 1: 100 x (0.1 - 0.05) = +5.0 runs per 100 PA.
    assert out[(1, "bat")] == pytest.approx(5.0)
    assert (2, "bat") not in out and (7, "pit") not in out
    # Starter 9 pitched in all 20 of batter 1's games; his last 3 at +0.1 against a season of 0.05 is a cold
    # stretch for him: -5.0 per 100 batters faced. Starter 8's 10 appearances at one rate: form 0.
    assert out[(9, "pit")] == pytest.approx(-5.0)
    assert out[(8, "pit")] == pytest.approx(0.0)
    # Reliever 6: window 18 batters at +0.1 and 3 at 0 (1.8 / 21) against a season of 0.05.
    assert out[(6, "pit")] == pytest.approx(round(-100 * (1.8 / 21 - 0.05), 1))
    # Reliever 5: 5 outings and 25 batters, all at one rate, and a sixth outing outside: form 0, not null.
    assert out[(5, "pit")] == pytest.approx(0.0)
