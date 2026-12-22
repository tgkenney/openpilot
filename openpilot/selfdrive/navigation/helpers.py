import time

NAV_OWN_MAPBOX_PARAM = 'NavOwnMapboxEnabled'
NAV_MAPBOX_TOKEN_PARAM = 'NavMapboxToken'
MAPBOX_API_HOST = 'https://api.mapbox.com'
NAV_TILES_URL_TEMPLATE = 'https://build.protomaps.com/{date}.pmtiles'


def own_mapbox_enabled(params) -> bool:
  """Whether navigation uses our own Mapbox token and a public Protomaps tile archive."""
  return bool(params.get_bool(NAV_OWN_MAPBOX_PARAM))


def mapbox_token(params) -> str | None:
  """The user's Mapbox token, if one is stored."""
  token = params.get(NAV_MAPBOX_TOKEN_PARAM)
  if isinstance(token, str):
    token = token.strip()
    if token:
      return token
  return None


def latest_gps_source(sm) -> str | None:
  """The service with the freshest usable GPS fix, or None."""
  now = time.monotonic()
  sources = [s for s in ('gpsLocation', 'gpsLocationExternal')
             if sm.valid[s] and sm[s].hasFix and 0 <= now - sm.recv_time[s] < 2]
  return max(sources, key=lambda s: sm.logMonoTime[s]) if sources else None
