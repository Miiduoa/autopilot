import time


def valid_coordinates(lon, lat) -> bool:
  return (type(lon) in (int, float) and type(lat) in (int, float) and
          -180. <= lon <= 180. and -90. <= lat <= 90.)


def latest_gps_source(sm) -> str | None:
  """The service with the freshest usable GPS fix, or None."""
  now = time.monotonic()
  sources = [s for s in ('gpsLocation', 'gpsLocationExternal')
             if sm.valid[s] and sm[s].hasFix and 0 <= now - sm.recv_time[s] < 2
             and valid_coordinates(sm[s].longitude, sm[s].latitude)]
  return max(sources, key=lambda s: sm.logMonoTime[s]) if sources else None
