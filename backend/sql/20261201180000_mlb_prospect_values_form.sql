BEGIN;

-- Form on the MLB prospect cards, computed by v2/prospects/form.py and published with the board by
-- v2/prospects/score.py (the publish truncates and reinserts, so a release without form in its columns writes null).
ALTER TABLE mlb.prospect_values ADD COLUMN form numeric;
COMMENT ON COLUMN mlb.prospect_values.form IS
  'Run value per 100 PA over a batter''s last 10 minor-league games minus his season rate. Pitchers per 100 batters faced, sign flipped so positive is hot: starters over their last 3 appearances, relievers over their last 5 or as many more as it takes to reach 20 batters faced. Regular season, Triple-A to rookie ball (no fall or winter leagues, no MLB games), anchored on his own latest games. Statcast run value at Triple-A and the Florida State League, the event''s average run value elsewhere, each plate appearance against its league''s average. Null when the window would be his whole season.';

NOTIFY pgrst, 'reload schema';

COMMIT;
