BEGIN;

-- Form on the MLB player cards, written by v2/form.py after the grades. The grade publish inserts the table's own
-- record type, so a row it writes starts with form null until the form step fills it.
ALTER TABLE mlb.player_values ADD COLUMN form numeric;
COMMENT ON COLUMN mlb.player_values.form IS
  'Batters: run value per 100 PA over his last 10 games minus his season rate. Pitchers: per 100 batters faced over his last 3 appearances, sign flipped so positive is hot. Latest regular season, anchored on his own games; null when he has no more games than the window.';

NOTIFY pgrst, 'reload schema';

COMMIT;
