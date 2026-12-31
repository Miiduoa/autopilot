"""Desktop-only replay of KITTI OXTS fixes against a hypothetical right-angle route.

Every route uses only the first position and yaw. Its two driving steps mirror
the existing junction experiment. The other response shape appends a zero-length
arrival step. Neither is an online routing result. The recorded drive need not
follow the route or even have a road at the synthetic turn.

Feed the real RouteEngine fresh 1 Hz positions. End at the first new request
(reply NoRoute), removal of NavDestination, or exhaustion of fixes. The 10 Hz
path through that instant is used only to score visits to the destination.
"""
import argparse
import csv
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import zipfile

import numpy as np

from openpilot.cereal import log
from openpilot.selfdrive.navigation import helpers, navd
from openpilot.tools.corolla_sil import kitti_labels, kitti_motion
from openpilot.tools.corolla_sil.pedestrian_eval import verified

SCALE = 2 * np.pi * 6371008.8 / 360.
APPROACH, EXIT = 40., 60.
RADIUS = 25.  # frozen scoring radius, independent of changes to navd
CONTROLS = ("stop", "past", "straight")


def load(directory: Path) -> dict[int, np.ndarray]:
  """Nominal 10 Hz OXTS IMU fixes. Longitude and latitude in degrees, yaw in radians."""
  data = verified(directory / "data_tracking_oxts.zip", kitti_motion.OXTS_SHA)
  tracks = {}
  with zipfile.ZipFile(io.BytesIO(data)) as archive:
    for key, (n, _, _) in enumerate(kitti_labels._EXPECTED):
      with archive.open(f"training/oxts/{key:04d}.txt") as stream:
        raw = np.loadtxt(stream, ndmin=2)
      if raw.shape != (n, 30):
        raise ValueError("Incomplete KITTI OXTS sequence")
      tracks[key] = raw[:, [1, 0, 5]]
  return tracks


def _scale(latitude: float) -> np.ndarray:
  return SCALE * np.array([np.cos(np.deg2rad(latitude)), 1.])


def control(kind: str, direction: str) -> np.ndarray:
  """Idealized 10 m/s piecewise linear fixes for display tests, with an instantaneous turn."""
  if kind not in CONTROLS or direction not in ("left", "right"):
    raise ValueError("Invalid navigation control")
  distance = np.arange(151, dtype=float)
  turn = np.pi / 2 if direction == "left" else -np.pi / 2
  if kind == "straight":
    return np.column_stack((distance / SCALE, np.zeros((len(distance), 2))))
  forward = np.minimum(distance, APPROACH)
  after = distance - forward
  if kind == "stop":
    after = np.minimum(after, EXIT)
  return np.column_stack((forward / SCALE, np.sign(turn) * after / SCALE, np.where(after > 0., turn, 0.)))


def _step(start: np.ndarray, end: np.ndarray, length: float, dense: bool, kind: str, direction: str) -> dict:
  intervals = int(length / 5.) if dense and length else 1
  maneuver = {"type": kind, "location": start.tolist()}
  if kind == "turn":
    maneuver["modifier"] = direction
  banners = []
  if length:
    primary = {"text": "Destination", "type": "arrive"}
    if kind == "depart":
      primary = {"text": f"Turn {direction}", "type": "turn", "modifier": direction}
    banners.append({"distanceAlongGeometry": length, "primary": primary})
  return {"geometry": {"type": "LineString", "coordinates": np.linspace(start, end, intervals + 1).tolist()},
          "distance": length, "duration": length / 10., "maneuver": maneuver, "bannerInstructions": banners}


def route(origin: np.ndarray, direction: str, marker: bool, dense: bool) -> tuple[list[dict], np.ndarray]:
  """Consumed fields of a Directions response. Axes are signed forward and toward the planned turn."""
  position, yaw = origin[:2], origin[2]
  sign = 1. if direction == "left" else -1.
  forward = np.array([np.cos(yaw), np.sin(yaw)])
  across = sign * np.array([-forward[1], forward[0]])
  scale = _scale(position[1])
  corner = position + APPROACH * forward / scale
  goal = corner + EXIT * across / scale
  steps = [_step(position, corner, APPROACH, dense, "depart", direction), _step(corner, goal, EXIT, dense, "turn", direction)]
  if marker:
    steps.append(_step(goal, goal, 0., dense, "arrive", direction))
  return steps, np.stack((forward, across), axis=1) * scale[:, None]


def closest(path: np.ndarray) -> float:
  """Minimum distance to the origin over continuous line segments, including a stationary visit."""
  if len(path) == 1:
    return float(np.linalg.norm(path[0]))
  a, delta = path[:-1], np.diff(path, axis=0)
  t = -(a * delta).sum(axis=1) / np.maximum((delta * delta).sum(axis=1), 1e-20)
  return float(np.linalg.norm(a + np.clip(t, 0., 1.)[:, None] * delta, axis=1).min())


class _Params(dict):
  def remove(self, key):
    del self[key]


def replay(track: np.ndarray, direction: str, marker: bool, dense: bool) -> dict:
  """Track columns are longitude, latitude and yaw. A displayed arrive banner alone is not arrival."""
  # Local planar fixtures do not support polar routes or crossing the antimeridian.
  if (direction not in ("left", "right") or track.ndim != 2 or track.shape[1] != 3 or not len(track) or
      not np.isfinite(track).all() or np.any(np.abs(track) > [179.9, 85., np.pi])):
    raise ValueError("Expected a direction and finite KITTI longitude, latitude, yaw")
  steps, transform = route(track[0], direction, marker, dense)
  lon, lat = steps[-1]["geometry"]["coordinates"][-1]
  params = _Params(NavDestination={"longitude": lon, "latitude": lat})
  sm, pm = MagicMock(frame=0), MagicMock()
  sm.valid = {"gpsLocation": False, "gpsLocationExternal": True}
  response = MagicMock(status_code=200)
  response.json.side_effect = [{"code": "Ok", "routes": [{"legs": [{"steps": steps}]}]}, {"code": "NoRoute", "routes": []}]
  http = MagicMock()
  http.get.return_value = response
  clock = SimpleNamespace(monotonic=lambda: 0.)
  first_off = first_arrive = first_negative = reroute = removed = None
  negative_count = invalid = streak = longest = 0
  remaining = None
  kind = None
  with (patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}), patch.object(navd, "requests", http),
        patch.object(navd, "cloudlog") as logger, patch.object(helpers, "time", clock)):
    engine = navd.RouteEngine(sm, pm, params=params)
    for t, sample in enumerate(track[::10]):
      now = 100. + t
      clock.monotonic = lambda now=now: now
      sm.frame += 1
      sm.recv_time = {"gpsLocationExternal": now}
      sm.logMonoTime = {"gpsLocationExternal": int(now * 1e9)}
      sm.__getitem__.return_value = log.GpsLocationData(hasFix=True, longitude=float(sample[0]), latitude=float(sample[1]),
                                                        bearingDeg=float((90. - np.degrees(sample[2])) % 360.))
      pm.reset_mock()
      engine.update()
      if logger.exception.called or http.get.call_count not in (1, 2):
        raise RuntimeError(f"RouteEngine error or unexpected HTTP request count at {t}s")
      packet, = [call.args[1] for call in pm.send.call_args_list if call.args[0] == "navInstruction"]
      msg = packet.navInstruction
      if t == 0 and (not packet.valid or msg.maneuverType != "turn" or msg.maneuverModifier != direction):
        raise RuntimeError("Initial route or banner rejected")

      # Independent distances to the two finite legs and to the requested destination.
      x, y = (sample[:2] - track[0, :2]) @ transform
      goal = float(np.hypot(x - APPROACH, y - EXIT))
      off = float(min(np.hypot(x - np.clip(x, 0., APPROACH), y), np.hypot(x - APPROACH, y - np.clip(y, 0., EXIT))))
      streak = streak + 1 if off > RADIUS else 0
      longest = max(streak, longest)
      if streak and first_off is None:
        first_off = t
      kind = msg.maneuverType if packet.valid else None
      remaining = float(msg.distanceRemaining) if packet.valid else None
      invalid += int(not packet.valid)
      if kind == "arrive" and first_arrive is None:
        first_arrive = t
      if remaining is not None and remaining < -1e-5 and goal > RADIUS:
        negative_count += 1
        if first_negative is None:
          first_negative = t
      if http.get.call_count == 2:
        reroute = t
      if "NavDestination" not in params:
        removed = t
      if reroute is not None or removed is not None:
        break

  path = (track[:10 * t + 1, :2] - track[0, :2]) @ transform
  nearest = closest(path - [APPROACH, EXIT])
  return {"direction": direction, "marker": marker, "dense": dense, "end_s": t, "first_off_s": first_off,
          "max_off_streak": longest, "end_off_m": off, "arrive_banner_s": first_arrive, "first_negative_far_s": first_negative,
          "negative_far_ticks": negative_count, "invalid_ticks": invalid, "reroute_s": reroute, "removed_s": removed,
          "end_banner": kind, "end_remaining_m": remaining, "end_goal_m": goal, "min_goal_m": nearest,
          "removed_without_visit": removed is not None and nearest > RADIUS}


def cases(directory: Path):
  tracks = load(directory)
  for direction in ("left", "right"):
    for marker in (False, True):
      for dense in (False, True):
        for key, samples in tracks.items():
          yield {"source": "kitti", "seq": key, **replay(samples, direction, marker, dense)}
        for kind in CONTROLS:
          yield {"source": kind, "seq": None, **replay(control(kind, direction), direction, marker, dense)}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  with args.csv.open("w", newline="") as stream:
    writer = None
    for row in cases(args.directory):
      if writer is None:
        writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
      writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
  main()
