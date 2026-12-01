BEGIN;

-- Form on the MLB player cards, written by v2/form.py after the grades. The grade publish inserts the table's own
-- record type, so a row it writes starts with form null until the form step fills it.
ALTER TABLE mlb.player_values ADD COLUMN form numeric;
COMMENT ON COLUMN mlb.player_values.form IS
  'Run value per 100 PA (pitchers: per 100 batters faced, sign flipped so positive is hot) over the 14 days before the run date minus the same rate for his regular season through the day before; null under 20 PA or BF in the window, with no season PA before it, or out of season.';

NOTIFY pgrst, 'reload schema';

COMMIT;
