BEGIN;

-- MLB Stats API person id -> ESPN athlete id, written by v2.espn_ids (players.yml). The site serves MLB headshots
-- from ESPN's CDN by this id; a player with no row falls back to MLB's own photo.
CREATE TABLE mlb.player_espn_ids (
  player_id bigint PRIMARY KEY,
  espn_id bigint NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE mlb.player_espn_ids ENABLE ROW LEVEL SECURITY;
CREATE POLICY public_read ON mlb.player_espn_ids FOR SELECT TO anon, authenticated USING (true);
GRANT SELECT ON mlb.player_espn_ids TO anon, authenticated;
GRANT ALL ON mlb.player_espn_ids TO service_role;
CREATE TRIGGER site_revalidate AFTER INSERT OR DELETE OR UPDATE OR TRUNCATE ON mlb.player_espn_ids
  FOR EACH STATEMENT EXECUTE FUNCTION public.site_revalidate();

COMMIT;
