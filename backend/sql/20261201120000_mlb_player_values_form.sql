BEGIN;

-- Form on the MLB player cards, written by v2/form.py after the grades. The grade publish inserts the table's own
-- record type, so a row it writes starts with form null until the form step fills it.
ALTER TABLE mlb.player_values ADD COLUMN form numeric;
COMMENT ON COLUMN mlb.player_values.form IS
  'Run value per 100 PA over a batter''s last 10 games minus his season rate. Pitchers per 100 batters faced, sign flipped so positive is hot: starters over their last 3 appearances, relievers over their last 5 or as many more as it takes to reach 20 batters faced. Latest regular season, anchored on his own games; null when the window would be his whole season.';

NOTIFY pgrst, 'reload schema';

COMMIT;
