"""Offline turn guidance on a synthetic eastbound approach. No vehicle or network I/O."""
from math import cos, isfinite, radians
from unittest.mock import MagicMock, patch

from openpilot.cereal import log
from openpilot.selfdrive.navigation import helpers, navd
from openpilot.selfdrive.navigation.route import METERS_PER_DEGREE


def _point(east: float, north: float = 0.) -> tuple[float, float]:
  return 121.5 + float(east) / (METERS_PER_DEGREE * cos(radians(25.))), 25. + north / METERS_PER_DEGREE


class JunctionNav:
  """Feed one GPS sample per simulated second. Only expose the current navInstruction."""

  def __init__(self, direction: str, turn_m: float):
    if direction not in ('left', 'right') or not isfinite(turn_m) or turn_m <= 0.:
      raise ValueError("Expected a left or right turn ahead of the origin")
    corner = _point(turn_m)
    lon, lat = _point(turn_m, 100. if direction == 'left' else -100.)
    self.params = {'NavDestination': {'longitude': lon, 'latitude': lat}}
    steps = [
      {'geometry': {'coordinates': [_point(0.), corner]}, 'distance': float(turn_m), 'duration': float(turn_m) / 10.,
       'bannerInstructions': [{'distanceAlongGeometry': 75., 'primary': {'type': 'turn', 'modifier': direction}}]},
      {'geometry': {'coordinates': [corner, (lon, lat)]}, 'distance': 100., 'duration': 10.,
       'bannerInstructions': [{'distanceAlongGeometry': 75., 'primary': {'type': 'arrive'}}]},
    ]
    self.http = MagicMock()
    self.http.get.return_value.status_code = 200
    self.http.get.return_value.json.return_value = {'routes': [{'legs': [{'steps': steps}]}]}
    self.engine: navd.RouteEngine | None = None
    self.distance_m: float | None = None

  def __enter__(self):
    if self.engine is not None:
      raise RuntimeError("JunctionNav is already in use")
    self.sm = MagicMock(frame=0)
    self.sm.valid = {'gpsLocation': False, 'gpsLocationExternal': True}
    self.pm = MagicMock()
    self.distance_m = None
    with patch.object(navd, 'os', environ={'MAPBOX_TOKEN': 'offline'}):
      self.engine = navd.RouteEngine(self.sm, self.pm, params=self.params)
    return self

  def __exit__(self, exc_type, exc_value, traceback):
    self.engine = None

  def step(self, t: float, east_m: float, *, outage: bool = False, north_m: float = 0.) -> str | None:
    """Return the published turn at this instant, clearing distance_m when guidance is unavailable.

    outage=True injects a deliberately stale 3-second-old sample with no backup GPS.
    It represents an unusable fix now, without modeling the exact onset of a dropout.
    """
    if self.engine is None:
      raise RuntimeError("Use JunctionNav as a context manager")
    self.distance_m = None
    now = 100. + float(t)
    received = now - 3. if outage else now
    self.sm.frame += 1
    self.sm.recv_time = {'gpsLocationExternal': received}
    self.sm.logMonoTime = {'gpsLocationExternal': int(received * 1e9)}
    lon, lat = _point(east_m, north_m)
    self.sm.__getitem__.return_value = log.GpsLocationData(hasFix=True, longitude=lon, latitude=lat, bearingDeg=90.)
    self.pm.reset_mock()
    # Limit the replacements to navd during this tick. Leave the simulator's clock and requests module intact.
    with patch.object(navd, 'requests', self.http), patch.object(navd, 'cloudlog') as logger, patch.object(helpers, 'time') as clock:
      clock.monotonic.return_value = now
      self.engine.update()
      if logger.exception.called:
        raise RuntimeError(f"Unexpected navd failure: {logger.exception.call_args}")
    msg, = [call.args[1] for call in self.pm.send.call_args_list if call.args[0] == 'navInstruction']
    if not msg.valid or msg.navInstruction.maneuverType != 'turn':
      return None
    self.distance_m = float(msg.navInstruction.maneuverDistance)
    return msg.navInstruction.maneuverModifier
