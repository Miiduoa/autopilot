"""Synthetic landmark checks on a rerouted approach, desktop only.

This experiment makes branch requests using a 1 Hz navInstruction, delayed
anonymous ranges and odometry. Physical road positions belong to the sensor
and scorer, never to the decision function.
"""
import argparse
from collections import deque
from dataclasses import dataclass
from itertools import product
from math import cos, degrees, hypot, sin
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openpilot.selfdrive.navigation import helpers, navd
from openpilot.selfdrive.navigation.route import local_meters
from openpilot.tools.corolla_sil import turn_fault as tf
from openpilot.tools.corolla_sil import turn_reroute as tr
from openpilot.tools.corolla_sil.junction_nav import _point
from openpilot.tools.corolla_sil.navigation_arrival import Observation, _Receiver
from openpilot.tools.corolla_sil.navigation_gap import EXTERNAL
from openpilot.tools.corolla_sil.road_eval import write

ORIGIN = 60.
# Eastward offsets of the mapped first turn and of every GPS position (m).
OFFSETS = {"clean": (0., 0.), "map": (4., 0.), "gps": (0., 4.), "common": (8., 8.), "earlier": (-8., 8.), "later": (4., -4.)}
SENSORS = ("normal", "delay", "gap", "blind", "ghost")
ARMS = ("nav", "verify", "local", "reserve")


@dataclass(frozen=True)
class Reading:
  capture: int  # 100 ms ticks
  odometer: float
  ranges: tuple[float, ...]


def observe(trip: tr.Trip, pose: tf.Pose, tick: int, distance: float, sensor: str) -> Reading:
  """A narrow forward field, no road identifiers, true depth, GPS or desired direction in the payload."""
  if tick < 0 or tick % 2 or sensor not in SENSORS:
    raise ValueError("Expected 5 Hz synthetic captures")
  x = trip.detour
  landmarks = [(x - 16., 0.), (x, 0.), (x, tr.GAP), (x, -tr.GAP)]
  if sensor == "ghost":
    landmarks.append((x + 8., 0.))
  ranges = []
  for east, north in landmarks:
    dx, dy = east - pose.x, north - pose.y
    ahead = dx * cos(pose.yaw) + dy * sin(pose.yaw)
    lateral = dy * cos(pose.yaw) - dx * sin(pose.yaw)
    if not 3. <= ahead <= 15. or abs(lateral) > 1.5 or sensor == "blind" or (sensor == "gap" and 9.5 <= ahead <= 13.5):
      continue
    jitter = (.18, -.08, .05, -.21)[tick // 2 % 4]
    ranges.append(round((ahead + jitter) * 2.) / 2.)
  return Reading(tick, distance, tuple(sorted(ranges)))


class Landmarks:
  """Consume only received packets. Consecutive means distinct 200 ms captures."""
  def __init__(self, latency: int):
    if latency not in (3, 13):
      raise ValueError("Unsupported delay")
    self.latency = latency
    self.queue: deque[Reading] = deque()
    self.received: deque[Reading] = deque(maxlen=2)

  def receive(self, tick, odometer) -> tuple[float, ...]:
    while self.queue and self.queue[0].capture + self.latency <= tick:
      self.received.append(self.queue.popleft())
    if len(self.received) != 2:
      return ()
    old, fresh = self.received
    if fresh.capture - old.capture != 2 or tick - fresh.capture > 15:
      return ()
    return tuple(r + fresh.odometer - odometer for r in fresh.ranges
                 if any(abs(r + fresh.odometer - p - old.odometer) <= 1. for p in old.ranges))


def decision(arm: str, mapped: float, ranges: tuple[float, ...], pending: int, speed: float) -> tuple[str, float | None]:
  """One 10 Hz decision, without any route point, truth trigger or branch identity."""
  if arm not in ARMS or pending < 0 or speed not in (3., 4.):
    raise ValueError("Invalid branch policy")
  if arm == "nav":
    return ("turn" if mapped <= 9. else "go"), None
  observed = min(ranges, key=lambda r: abs(r - mapped), default=None)
  if arm == "verify":
    if mapped > 9.:
      return "go", observed
    return ("turn" if observed is not None and abs(mapped - observed) <= 3. else "handoff"), observed
  if observed is not None and abs(mapped - observed) <= 5.:
    return ("turn" if observed <= 9. else "go"), observed
  if arm == "reserve":
    # Exploratory follow-up. Leave one decision interval in addition to
    # stopping distance. Treat discrepancies up to twice the match radius
    # as a possible conflict, not as evidence to shift the turn.
    threshold = tf.RADIUS + stop_distance(speed) + speed / 10.
    disputed = observed is not None and abs(mapped - observed) <= 10. and observed <= threshold
    return ("handoff" if mapped <= threshold or disputed else "go"), observed
  if mapped > 9.:
    return "go", observed
  return ("wait" if pending < 6 else "handoff"), observed


def stop_distance(speed: float) -> float:
  """Synthetic forward travel if a handoff request triggers a 0.4 s lag and 2 m/s² braking."""
  return .4 * speed + speed * speed / 4.


def branch(station: float, candidates: tuple[float, ...]) -> float | None:
  """World scoring only. Which, if any, turn can this request physically enter?"""
  return next((s for s in candidates if 6. <= s - station <= 12.), None)


def run(trip: tr.Trip, offset: str, sensor: str, arm: str) -> dict:
  if offset not in OFFSETS or sensor not in SENSORS or arm not in ARMS or trip.detour not in (108., 132.):
    raise ValueError("Invalid landmark trial")
  mapped_shift, gps_shift = OFFSETS[offset]
  corner = trip.detour
  second = corner + tr.GAP - 2. * tf.RADIUS + tf.ARC
  # The alternative route starts after leaving the unavailable junction.
  destination = trip.goal(trip.side)
  params = tf._Params(NavDestination={"longitude": destination[0], "latitude": destination[1]})
  sm = _Receiver()
  messages, calls = [], []
  pm = SimpleNamespace(send=lambda name, msg: messages.append(msg) if name == "navInstruction" else None)
  clock = SimpleNamespace(monotonic=lambda: 100. + tick / 10.)

  def get(url, **kwargs):
    origin, target = [tuple(map(float, pair.split(","))) for pair in url.rsplit("/", 1)[1].split(";")]
    if target != destination:
      raise ValueError("Destination changed")
    calls.append(tick)
    body = {"code": "NoRoute", "routes": []}
    if len(calls) == 1:
      start = float(local_meters(origin, _point(0.))[0])
      steps = tr.route(trip, start, corner + mapped_shift, trip.side)
      body = {"code": "Ok", "routes": [{"legs": [{"steps": steps}]}]}
    return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: body)

  detector = Landmarks(13 if sensor == "delay" else 3)
  speed = trip.speed
  end = int((corner + tr.LAST + tr.GAP - 4. * tf.RADIUS + 2. * tf.ARC - ORIGIN) * 10. / speed)
  first, other = "through", "through"
  selected = corner
  pending = wait_ticks = 0
  first_s = first_map = first_range = true_lead = margin = nearest = visit_gap = None
  visited = early = False
  result = "missed"
  shown, remaining, when = "invalid", None, 0
  with (patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}),
        patch.object(navd, "requests", SimpleNamespace(get=get, exceptions=navd.requests.exceptions)),
        patch.object(navd, "cloudlog") as logger, patch.object(helpers, "time", clock)):
    engine = navd.RouteEngine(sm, pm, params=params)
    for tick in range(end + 1):
      odometer = speed * tick / 10.
      s = ORIGIN + odometer
      current = tr.position(s, selected, first, other)
      gap = hypot(current.x - corner - tr.LAST, current.y - (tr.GAP if trip.side == "left" else -tr.GAP))
      if tick % 10 == 0:
        sm.consume(Observation(tick // 10, tick // 10, EXTERNAL, _point(current.x + gps_shift, current.y), (90. - degrees(current.yaw)) % 360.))
        messages.clear()
        engine.update()
        if logger.exception.called or len(messages) != 1 or "NavDestination" not in params:
          raise RuntimeError("RouteEngine failure or unexpected destination removal")
        _, shown, remaining = tf.choose(messages[0])
        when = tick
        if not visited and engine.visited_destination:
          visited, early = True, gap > 5.
          visit_gap = gap
      if result == "spur":
        # Proceed down the wrong dead-end until the bend has completed. No new choice is scored.
        if s >= selected - tf.RADIUS + tf.ARC + 4.:
          break
        continue
      if tick % 2 == 0:
        detector.queue.append(observe(trip, current, tick, odometer, sensor))
      confirmed = detector.receive(tick, odometer)
      # Repeated packets for the same direction cannot re-arm this pair of opposite turns.
      if shown not in ("left", "right") or remaining is None or shown == first or other != "through":
        pending = 0
        continue
      mapped = remaining - speed * (tick - when) / 10.
      action, measured = decision(arm, mapped, confirmed, pending, speed)
      pending = pending + 1 if action == "wait" else 0
      wait_ticks += int(action == "wait")
      if action in ("go", "wait"):
        continue
      initial = first == "through"
      lead = (corner if initial else second) - s
      if initial:
        first_s, first_map, first_range, true_lead = tick / 10., mapped, measured, lead
      if action == "handoff":
        # The experiment ends at the handoff. Do not assume the driver takes over.
        margin = lead - tf.RADIUS - stop_distance(speed)
        nearest = margin - 16. if initial and s <= corner - 16. else margin
        result = "handoff"
        break
      physical = branch(s, (corner - 16., corner) if initial else (second,))
      if physical is None:
        result = "no_opening"
        break
      if initial:
        first, selected = shown, physical
        if physical != corner:
          result = "spur"
      else:
        other = shown
    if gap <= 5.:
      result = "arrived"

  return {"side": trip.side, "x_m": corner, "speed": speed, "offset": offset, "sensor": sensor, "arm": arm,
          "first_s": first_s, "map_m": first_map, "local_m": first_range, "true_lead_m": true_lead, "wait_ticks": wait_ticks,
          "turn1": first, "turn2": other, "outcome": result, "stop_margin_m": margin, "next_margin_m": nearest,
          "end_s": tick / 10., "goal_m": gap, "visited": visited, "early": early, "visit_gap_m": visit_gap}


def cases():
  for side, corner, speed, bias, sensor, arm in product(("left", "right"), (108., 132.), (3., 4.), OFFSETS, SENSORS, ARMS):
    yield run(tr.Trip(side, corner, speed), bias, sensor, arm)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(cases()))


if __name__ == "__main__":
  main()
