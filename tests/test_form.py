"""Form on the MLB player cards: the 14-day window, the minimum sample and the pitcher sign."""
from datetime import date, timedelta

import pandas as pd
import pytest

from v2.form import MIN_SAMPLE, WINDOW_DAYS, form

AS_OF = date(2026, 7, 31)
START = AS_OF - timedelta(days=WINDOW_DAYS)


def _pas(batter: int, pitcher: int, day: date, n: int, rv: float) -> list[dict]:
    return [{"date": day, "batter": batter, "pitcher": pitcher, "rv": rv} for _ in range(n)]


def test_form_window_minimum_and_pitcher_sign():
    rows = (
        # Batter 1 against pitcher 9: 40 PA at 0 before the window, 20 at +0.1 on its first day, and the as-of
        # day's games, which the window must not see.
        _pas(1, 9, START - timedelta(days=1), 40, 0.0) + _pas(1, 9, START, MIN_SAMPLE, 0.1)
        + _pas(1, 9, AS_OF, 50, 5.0)
        # Batter 2: one short of the minimum in the window.
        + _pas(2, 8, START - timedelta(days=5), 40, 0.0) + _pas(2, 8, AS_OF - timedelta(days=1), MIN_SAMPLE - 1, 0.1)
        # Batter 3: a call-up whose whole season is the window.
        + _pas(3, 8, START + timedelta(days=2), 30, 0.1)
    )
    out = form(pd.DataFrame(rows), AS_OF).set_index(["player_id", "role"])["form"]
    # 100 x (window 0.1 - season 2/60): +6.7 runs per 100 PA for the batter, -6.7 per 100 batters faced for his
    # pitcher, whose hot stretch for the hitters is a cold one for him.
    assert out[(1, "bat")] == pytest.approx(6.7)
    assert out[(9, "pit")] == pytest.approx(-6.7)
    assert (2, "bat") not in out and (3, "bat") not in out
