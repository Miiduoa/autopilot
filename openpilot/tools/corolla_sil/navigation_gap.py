"""Desktop-only synthetic replay of destination clearing across discontinuous GPS observations.

The ordinary RouteEngine and an isolated subclass receive the same messages.
The scorer separately considers a real pass and a parallel path with biased
fixes. Neither path nor the expected result is provided to either engine.
"""
import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from openpilot.cereal import log
from openpilot.selfdrive.navigation import helpers, navd
from openpilot.selfdrive.navigation.route import METERS_PER_DEGREE

INTERNAL, EXTERNAL = "gpsLocation", "gpsLocationExternal"
SCENARIOS = ("pass", "direct", "hold", "switch", "switch_direct", "old", "old_direct", "old_departure", "duplicate",
             "cached", "pause", "stamp_gap", "no_fix", "expired", "recover_direct", "recover_pass")


class ContinuousArrival(navd.RouteEngine):
  """Candidate for the offline comparison only. Keep the route, arrival and message code in RouteEngine."""

  def __init__(self, sm, pm, params):
    super().__init__(sm, pm, params)
    self.latest: dict[str, tuple[float, int]] = {}
    self.previous_source: str | None = None
    self.accepted = False
    self.rejected = 0

  def observe(self, source: str) -> tuple[bool, bool]:
    """Return usable fix, may join to previous fix. Never compare timestamps across clock domains."""
    received, stamp = self.sm.recv_time[source], self.sm.logMonoTime[source]
    last = self.latest.get(source)
    if last is not None:
      # A cached position inside the existing freshness window is not a new observation.
      if not self.sm.updated[source] and last == (received, stamp) and self.previous_source == source:
        return True, False
      if received <= last[0] or stamp <= last[1]:
        return False, False
    continuous = (last is not None and self.previous_source == source and
                  received - last[0] < 2. and stamp - last[1] < 2_000_000_000)
    self.latest[source] = received, stamp
    return True, continuous

  def recompute_route(self, gps_ok: bool):
    # Called by the inherited update after consuming the messages, before the route check.
    source = helpers.latest_gps_source(self.sm) if gps_ok else None
    self.accepted, continuous = self.observe(source) if source is not None else (False, False)
    self.rejected += int(source is not None and not self.accepted)
    self.previous_source = source if self.accepted else None
    if not continuous:
      self.previous_fix = None
    super().recompute_route(gps_ok=self.accepted)

  def send_instruction(self, *, gps_ok: bool = True):
    super().send_instruction(gps_ok=gps_ok and self.accepted)


@dataclass(frozen=True)
class Fix:
  now: int
  received: int
  stamp: int
  position: int  # reported meters south of the requested destination
  source: str = EXTERNAL
  has_fix: bool = True
  updated: bool = True


def scenario(name: str) -> tuple[list[int], list[Fix]]:
  """Times relative to independent receive and log origins. Only the fixes enter the replay."""
  if name not in SCENARIOS:
    raise ValueError("Unknown navigation fixture")
  path = [-40, -24, -8, 8, 24, 40]
  if name.endswith("direct"):
    path[3] = 0
  if name in ("hold", "old_departure"):
    path[3:] = [0, 0, 0]
  fixes = [Fix(i, i, i, position) for i, position in enumerate(path)]
  if name in ("switch", "switch_direct"):
    fixes[3:] = [replace(f, source=INTERNAL) for f in fixes[3:]]
  elif name in ("old", "old_direct"):
    fixes[3] = replace(fixes[3], stamp=-6)  # newly received, nine seconds behind the expected log time
  elif name == "old_departure":
    fixes[5] = replace(fixes[5], position=40, stamp=-4)
  elif name in ("duplicate", "cached"):
    fixes[3] = replace(fixes[2], now=3, received=3 if name == "duplicate" else 2, updated=name == "duplicate")
  elif name in ("pause", "stamp_gap"):
    shift = 5 if name == "pause" else 0
    fixes[3:] = [replace(f, now=f.now + shift, received=f.received + shift, stamp=f.stamp + 5) for f in fixes[3:]]
  elif name == "expired":
    # Poll two seconds after the last received fix, then resume with fresh packets.
    fixes[3] = replace(fixes[2], now=4, updated=False)
    fixes[4:] = [Fix(i, i, i, p) for i, p in enumerate(path[4:], 5)]
  elif name in ("no_fix", "recover_direct", "recover_pass"):
    i = {"no_fix": 3, "recover_direct": 2, "recover_pass": 1}[name]
    fixes[i] = replace(fixes[i], has_fix=False)
  return path, fixes


class _Params(dict):
  def remove(self, key):
    del self[key]


def replay(fixes: list[Fix], guarded: bool, log_origin: int = 20) -> dict:
  """One southbound final step. No sockets, real parameters, API tokens or external requests."""
  def point(south):
    return [121.5, float(25. - south / METERS_PER_DEGREE)]

  params = _Params(NavDestination={"longitude": 121.5, "latitude": 25.})
  step = {"geometry": {"coordinates": [point(-100), point(0)]}, "distance": 100., "duration": 10., "bannerInstructions": []}
  http = MagicMock()
  http.get.return_value.status_code = 200
  http.get.return_value.json.return_value = {"routes": [{"legs": [{"steps": [step]}]}]}
  sm, pm = MagicMock(frame=0), MagicMock()
  clock = SimpleNamespace(monotonic=lambda: 0.)
  visit = removed = None
  invalid = 0
  with (patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}), patch.object(navd, "requests", http),
        patch.object(navd, "cloudlog") as logger, patch.object(helpers, "time", clock)):
    engine = (ContinuousArrival if guarded else navd.RouteEngine)(sm, pm, params=params)
    for fix in fixes:
      clock.monotonic = lambda now=fix.now: 100. + now
      sm.frame += 1
      sm.valid = {s: s == fix.source for s in (INTERNAL, EXTERNAL)}
      sm.updated = {fix.source: fix.updated}
      sm.recv_time = {fix.source: 100. + fix.received}
      sm.logMonoTime = {fix.source: (log_origin + fix.stamp) * 1_000_000_000}
      lon, lat = point(fix.position)
      sm.__getitem__.return_value = log.GpsLocationData(hasFix=fix.has_fix, longitude=lon, latitude=lat, bearingDeg=180.)
      pm.reset_mock()
      engine.update()
      if logger.exception.called or http.get.call_count != 1:
        raise RuntimeError("Unexpected routing error or recomputation")
      instruction, = [call.args[1] for call in pm.send.call_args_list if call.args[0] == "navInstruction"]
      invalid += int(not instruction.valid)
      if visit is None and engine.visited_destination:
        visit = fix.now
      if "NavDestination" not in params:
        removed = fix.now
        break
  return {"updates": sm.frame, "invalid": invalid, "rejected": engine.rejected if isinstance(engine, ContinuousArrival) else 0,
          "visited_s": visit, "removed_s": removed}


def cases():
  for name in SCENARIOS:
    path, fixes = scenario(name)
    for guarded in (False, True):
      result = replay(fixes, guarded)
      # Both score labels use the identical run. The continuous path reaches station zero
      # in every fixture. Its closest distance is exactly the assumed parallel offset.
      for offset in (0, 8):
        expected = offset == 0 and path[-1] > 25
        removed = result["removed_s"] is not None
        yield {"scenario": name, "arm": "guarded" if guarded else "original", "offset_m": offset, **result,
               "expected_removal": expected, "extra_removal": removed and not expected, "missed_removal": expected and not removed}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected a CSV path")
  rows = list(cases())
  with args.csv.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  main()
