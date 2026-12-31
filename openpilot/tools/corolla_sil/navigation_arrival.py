"""Desktop replay of noisy end-of-route GPS positions with a withheld 10 Hz reference.

Single straight steps end near preselected KITTI fixes. No real map queries or
vehicle controls. These invented destinations and synthetic faults do not
establish the accuracy of the receiver, road geometry or successful navigation.
"""
import argparse
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from openpilot.cereal import log
from openpilot.selfdrive.navigation import helpers, navd
from openpilot.selfdrive.navigation.route import local_meters
from openpilot.tools.corolla_sil import nav_missed as nav
from openpilot.tools.corolla_sil import navigation_gap as gap
from openpilot.tools.corolla_sil.road_eval import write

MODES = ("clean", "switch", "skip", "stale", "jump", "switch_jump", "bias")
OFFSETS = (0, -8, 8)
ARMS = ("original", "guarded", "motion", "consistent")
LENGTH = 71


class MotionCheck(gap.ContinuousArrival):
  """Reject a single implausible position, then initialize again. Do not issue a predicted fix."""
  def __init__(self, sm, pm, params):
    super().__init__(sm, pm, params)
    self.good = []
    self.jumps = 0

  def observe(self, source: str) -> tuple[bool, bool]:
    ok, continuous = super().observe(source)
    if not ok or self.previous_source is None:
      self.good.clear()
    if not ok or not self.sm.updated[source]:
      return ok, continuous
    now = self.sm.recv_time[source]
    if self.good and not .5 <= now - self.good[-1][0] <= 1.5:
      self.good.clear()
    if len(self.good) == 2:
      (ta, a), (tb, b) = self.good
      expected = -local_meters(a, b) * ((now - tb) / (tb - ta))
      if np.linalg.norm(local_meters(self.last_position, b) - expected) > 5.:
        self.good.clear()
        self.jumps += 1
        return False, False
    self.good = (self.good + [(now, self.last_position)])[-2:]
    return True, continuous


class ConsistencyCheck(MotionCheck):
  """For arrival scoring only, compare actual fixes bracketing a discontinuity to the earlier velocity."""
  def __init__(self, sm, pm, params):
    super().__init__(sm, pm, params)
    self.accepted_fixes = []
    self.joins = 0

  def observe(self, source: str) -> tuple[bool, bool]:
    ok, continuous = super().observe(source)
    if not ok or not self.sm.updated[source] or len(self.accepted_fixes) < 2:
      return ok, continuous
    (ta, a, route_a), (tb, b, route_b) = self.accepted_fixes
    elapsed = self.sm.recv_time[source] - tb
    if (not continuous and .5 <= tb - ta <= 1.5 and .5 <= elapsed <= 2. and route_a is route_b is self.route
        and self.nav_destination == self.requested_destination()):
      expected = -local_meters(a, b) * (elapsed / (tb - ta))
      if np.linalg.norm(local_meters(self.last_position, b) - expected) <= 1.:
        self.previous_fix = b
        self.joins += 1
        return True, True
    return ok, continuous

  def send_instruction(self, *, gps_ok: bool = True):
    super().send_instruction(gps_ok=gps_ok)
    if gps_ok and self.accepted and self.previous_fix is not None:
      source = self.previous_source
      if source is not None and self.sm.updated[source]:
        row = (self.sm.recv_time[source], self.previous_fix, self.route)
        self.accepted_fixes = (self.accepted_fixes + [row])[-2:]


@dataclass(frozen=True)
class Observation:
  time: int
  stamp: int
  source: str
  location: tuple[float, float]
  bearing: float


def offset_point(sample, meters):
  lon, lat, yaw = sample
  left = np.array([-np.sin(yaw), np.cos(yaw)])
  return np.array([lon, lat]) + meters * left / nav._scale(lat)


def observations(segment: np.ndarray, mode: str):
  if mode not in MODES or segment.shape != (LENGTH, 3) or not np.isfinite(segment).all():
    raise ValueError("Expected a finite 7 s path and a known receiver setting")
  for t in range(8):
    if t == 3 and mode == "skip":
      continue
    stamp = 0 if t == 3 and mode == "stale" else t
    point = segment[10 * stamp]
    source = gap.INTERNAL if mode.startswith("switch") and t >= 3 else gap.EXTERNAL
    # Positive shifts go to the left in the instantaneous vehicle frame.
    shift = 8 if mode == "bias" or (mode.endswith("jump") and t == 3) else 0
    lon, lat = offset_point(point, shift)
    yield Observation(t, stamp, source, (float(lon), float(lat)), float((90. - np.degrees(point[2])) % 360.))


class _Receiver:
  def __init__(self):
    self.frame = 0
    self.valid = {}
    self.updated = {}
    self.recv_time = {}
    self.logMonoTime = {}
    self.fix = None

  def consume(self, obs):
    self.valid = {s: s == obs.source for s in (gap.INTERNAL, gap.EXTERNAL)}
    self.updated = self.valid.copy()
    self.recv_time = {obs.source: 100. + obs.time}
    self.logMonoTime = {obs.source: (20 + obs.stamp) * 1_000_000_000}
    lon, lat = obs.location
    self.fix = log.GpsLocationData(hasFix=True, longitude=lon, latitude=lat, bearingDeg=obs.bearing)

  def __getitem__(self, source):
    assert self.valid[source]
    return self.fix

  def update(self, _timeout):
    self.frame += 1


def replay(data: list[Observation], destination: np.ndarray, arm: str) -> dict:
  """The offline navigation engine sees only reported positions, route response and clocks."""
  if arm not in ARMS or not data or data[0].time != 0 or any(a.time >= b.time for a, b in pairwise(data)):
    raise ValueError("Unexpected policy or fix clock")
  sm = _Receiver()
  origin = np.array(data[0].location)
  goal = destination.tolist()
  step = {"geometry": {"coordinates": [origin.tolist(), goal]}, "distance": float(np.linalg.norm(local_meters(origin, destination))),
          "duration": 7., "bannerInstructions": []}
  params = gap._Params(NavDestination=dict(zip(("longitude", "latitude"), goal, strict=True)))
  sent = []
  requests = []

  def get(url, **kwargs):
    requests.append(url)
    return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"routes": [{"legs": [{"steps": [step]}]}]})

  def exception(*_args, **_kwargs):
    raise RuntimeError("Unexpected route error")

  logger = SimpleNamespace(warning=lambda *_: None, exception=exception)
  pm = SimpleNamespace(send=lambda topic, msg: sent.append((topic, msg.valid)))
  clock = SimpleNamespace(monotonic=lambda: sm.recv_time[next(iter(sm.recv_time))])
  visited = removed = None
  invalid = 0
  with (patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}), patch.object(helpers, "time", clock),
        patch.object(navd, "cloudlog", logger), patch.object(navd, "requests", SimpleNamespace(get=get))):
    policy = {"original": navd.RouteEngine, "guarded": gap.ContinuousArrival, "motion": MotionCheck, "consistent": ConsistencyCheck}[arm]
    engine = policy(sm, pm, params=params)
    for obs in data:
      sm.consume(obs)
      sent.clear()
      engine.update()
      valid, = [value for topic, value in sent if topic == "navInstruction"]
      invalid += int(not valid)
      if len(requests) != 1:
        raise ValueError("Unexpected route request count")
      if engine.visited_destination and visited is None:
        visited = obs.time
      if "NavDestination" not in params:
        removed = obs.time
        break
  return {"updates": sm.frame, "invalid": invalid, "rejected": getattr(engine, "rejected", 0), "jumps": getattr(engine, "jumps", 0),
          "joins": getattr(engine, "joins", 0), "visit_s": visited, "removed_s": removed}


def grade(segment: np.ndarray, destination: np.ndarray, result: dict) -> dict:
  """At each integer tick the withheld 10 Hz polyline must have approached within 5 m to count a visit."""
  path = (segment[:, :2] - destination) * nav._scale(destination[1])
  if len(path) != LENGTH:
    raise ValueError("Incomplete reference path")
  first = next((t for t in range(8) if nav.closest(path[:10*t+1]) <= 5.), None)
  departure = None if first is None else next((t for t in range(first + 1, 8) if np.linalg.norm(path[10*t]) > 25.), None)
  seen = result["visit_s"]
  removed = result["removed_s"]
  return {"min_m": round(nav.closest(path), 5), "arrival_ref_s": first, "departure_ref_s": departure,
          "early_visit": seen is not None and (first is None or seen < first), "missed_visit": first is not None and seen is None,
          "early_removal": removed is not None and (departure is None or removed < departure),
          "missed_removal": departure is not None and removed is None}


def starts(frames: int) -> tuple[int, ...]:
  if frames < LENGTH:
    raise ValueError("Short sequence")
  return (0, frames-LENGTH) if frames >= 2*LENGTH else (0,)


def cases(directory: Path):
  for key, track in nav.load(directory).items():
    for start in starts(len(track)):
      segment = track[start:start+LENGTH]
      for mode in MODES:
        data = list(observations(segment, mode))
        for offset in OFFSETS:
          dest = offset_point(segment[25], offset)
          for arm in ARMS:
            result = replay(data, dest, arm)
            yield {"seq": key, "start": start, "mode": mode, "offset": offset, "arm": arm, **result, **grade(segment, dest, result)}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected a CSV output")
  write(args.csv, list(cases(args.directory)))


if __name__ == "__main__":
  main()
