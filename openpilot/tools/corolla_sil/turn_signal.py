"""Desktop-only test of turn-lamp association on the simulated detour.

Only turn arrows are modeled. Through movements and the second turn have no
signal restriction. No real camera, map service, controls or vehicle I/O.
"""
import argparse
from collections import deque
from dataclasses import dataclass
from itertools import product
from math import degrees, hypot, sqrt
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openpilot.selfdrive.navigation import helpers, navd
from openpilot.selfdrive.navigation.route import local_meters
from openpilot.tools.corolla_sil import turn_fault as tf
from openpilot.tools.corolla_sil import turn_landmark as tl
from openpilot.tools.corolla_sil import turn_reroute as tr
from openpilot.tools.corolla_sil import turn_sequence as ts
from openpilot.tools.corolla_sil.junction_nav import _point
from openpilot.tools.corolla_sil.navigation_arrival import Observation, _Receiver
from openpilot.tools.corolla_sil.navigation_gap import EXTERNAL
from openpilot.tools.corolla_sil.road_eval import write

ARMS = ("local", "map", "near", "pace", "tight", "watch")
ROADS = ("clean", "gps", "later", "earlier", "repeat")
CLOSURES = {"close": -.3, "plus05": .5, "plus15": 1.5, "plus25": 2.5}
SCENES = ("open", "go", "block", "release", "close", "missing", "merge", "swap", "false", "delay", "plus05", "plus15", "plus25")


def green(scene: str, lamp: int, time: float, nominal: float) -> bool:
  """The signal plan is fixed before a trial and never reacts to the chosen arm."""
  if scene not in SCENES or lamp not in (-1, 0, 1):
    raise ValueError("Unknown signal plan")
  if scene == "open":
    return True
  center = scene in ("go", "missing", "delay")
  if scene == "release":
    center = time >= nominal + 2. - 1e-9
  if scene in CLOSURES:
    center = time < nominal + CLOSURES[scene] - 1e-9
  return center if lamp == 0 else not center


@dataclass(frozen=True)
class Packet:
  capture: int
  # Estimated station of the corresponding junction in odometer coordinates, arrow state.
  lamps: tuple[tuple[float, bool], ...]


def observe(scene: str, trip: tr.Trip, tick: int, odometer: float) -> tuple[Packet, tuple[int, ...]]:
  """Straight approach only. Keep withheld emitter identities separate for scoring."""
  if tick < 0 or tick % 2 or scene not in SCENES:
    raise ValueError("Expected a 5 Hz capture")
  target = trip.detour - tl.ORIGIN
  nominal = (target - tf.RADIUS) / trip.speed
  rows = []
  for lamp, shift in ((-1, -16.), (0, 0.), (1, 12.)):
    ahead = target + shift - odometer
    if not 3. <= ahead <= 32. or (scene == "missing" and lamp == 0):
      continue
    jitter = (.28, -.12, -.31, .19)[tick // 2 % 4]
    bias = 0.
    if lamp == 1 and scene in ("swap", "merge"):
      bias = -12.
    if lamp == 0 and scene == "swap":
      bias = 12.
    station = odometer + round((ahead + jitter + bias) * 2.) / 2.
    state = green(scene, lamp, tick / 10., nominal) or (lamp == 0 and scene == "false")
    rows.append((station, state, lamp))
  rows.sort(key=lambda r: r[0])
  return Packet(tick, tuple((s, g) for s, g, _ in rows)), tuple(lamp for _, _, lamp in rows)


def permission(tick: int, packets: tuple[Packet, ...], station: float, by_map: bool, since: int = 0) -> tuple[int, int] | None:
  """Indices of the two supporting arrows, never their withheld identities."""
  if len(packets) != 2:
    return None
  a, b = packets
  if a.capture < since or b.capture - a.capture != 2 or not 0 <= tick - b.capture <= 5:
    return None
  chosen = []
  for packet in packets:
    candidates = [(abs(s - station), i) for i, (s, _) in enumerate(packet.lamps) if abs(s - station) <= (10. if by_map else 2.)]
    if not candidates or (not by_map and len(candidates) != 1):
      return None
    distance, i = min(candidates)
    if sum(abs(d - distance) <= 1e-9 for d, _ in candidates) != 1:
      return None
    if not packet.lamps[i][1]:
      return None
    chosen.append(i)
  if abs(a.lamps[chosen[0]][0] - b.lamps[chosen[1]][0]) > 1.:
    return None
  return chosen[0], chosen[1]


class Motion:
  """100 ms trapezoidal integration with a 400 ms queue and 2 m/s² ramps."""
  def __init__(self, speed: float):
    self.speed = speed
    self.distance = 0.
    self.queue = deque([speed] * 4)

  def advance(self, target: float) -> None:
    self.queue.append(target)
    desired = self.queue.popleft()
    speed = self.speed + max(-.2, min(.2, desired - self.speed))
    self.distance += .05 * (speed + self.speed)
    self.speed = round(speed, 8)


def entry_time(tick: int, remaining: float, initial: float, final: float) -> float | None:
  """First passage into the bend under constant acceleration during this tick."""
  if remaining < -1e-8 or remaining + 1e-8 >= .05 * (initial + final):
    return None
  if remaining <= 0.:
    return tick / 10.
  at_line = sqrt(max(0., initial**2 + 20. * (final - initial) * remaining))
  return tick / 10. + 2. * remaining / (initial + at_line)


class Gate:
  """Latch the chosen approach. Once asked to stop, require a full stop and two newer green captures."""
  def __init__(self, by_map: bool, delay: int):
    self.by_map = by_map
    self.delay = delay
    self.queue: deque[Packet] = deque()
    self.seen: deque[Packet] = deque(maxlen=2)
    self.station: float | None = None
    self.check: tuple[int, int] | None = None
    self.stop: int | None = None
    self.allow: int | None = None

  def receive(self, tick: int) -> None:
    while self.queue and self.queue[0].capture + self.delay <= tick:
      self.seen.append(self.queue.popleft())

  def act(self, tick: int, speed: float, station: float) -> str:
    if self.allow is not None:
      return "go"
    if self.station is None:
      self.station = station
    elif self.stop is None:
      if speed > 0.:
        return "brake"
      self.stop = tick
    self.check = permission(tick, tuple(self.seen), self.station, self.by_map, self.stop or 0)
    if self.check is not None:
      self.allow = tick
      return "go"
    return "handoff" if self.stop is not None and tick - self.stop >= 60 else "brake"


def run(trip: tr.Trip, road: str, scene: str, arm: str) -> dict:
  if road not in ROADS or scene not in SCENES or arm not in ARMS or trip.detour != 108.:
    raise ValueError("Unsupported arrow trial")
  offset, layout = ("earlier", "repeat") if road == "repeat" else (road, "normal")
  map_shift, gps_shift = tl.OFFSETS[offset]
  destination = trip.goal(trip.side)
  params = tf._Params(NavDestination={"longitude": destination[0], "latitude": destination[1]})
  sm = _Receiver()
  messages, calls = [], []
  pm = SimpleNamespace(send=lambda topic, msg: messages.append(msg) if topic == "navInstruction" else None)
  clock = SimpleNamespace(monotonic=lambda: 100. + tick / 10.)

  def get(url, **kwargs):
    origin, goal = [tuple(map(float, pair.split(","))) for pair in url.rsplit("/", 1)[1].split(";")]
    if goal != destination or kwargs["timeout"] != 10:
      raise ValueError("Unexpected route request")
    calls.append(tick)
    body = {"code": "NoRoute", "routes": []}
    if len(calls) == 1:
      start = float(local_meters(origin, _point(0.))[0])
      steps = tr.route(trip, start, trip.detour + map_shift, trip.side)
      body = {"code": "Ok", "routes": [{"legs": [{"steps": steps}]}]}
    return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: body)

  motion = Motion(trip.speed)
  detector, prior = tl.Landmarks(3), ts.Spacing(16., True)
  gate = Gate(arm == "map", 13 if scene == "delay" else 3)
  withheld = {}
  first = second = "through"
  selected = trip.detour
  nominal = (trip.detour - tl.ORIGIN - tf.RADIUS) / trip.speed
  length = trip.detour - tl.ORIGIN + tr.LAST + tr.GAP - 4. * tf.RADIUS + 2. * tf.ARC
  shown, remaining, fix_distance = "invalid", None, 0.
  chosen = mapped_at = local_at = association = entry = margin = wrong = withdrawn = None
  anchor, pending, slow = 0., 0, False
  result = "timeout"
  with (patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}),
        patch.object(navd, "requests", SimpleNamespace(get=get, exceptions=navd.requests.exceptions)),
        patch.object(navd, "cloudlog") as logger, patch.object(helpers, "time", clock)):
    engine = navd.RouteEngine(sm, pm, params=params)
    for tick in range(701):
      d = motion.distance
      s = tl.ORIGIN + d
      pose = tr.position(s, selected, first, second)
      if tick % 10 == 0:
        sm.consume(Observation(tick // 10, tick // 10, EXTERNAL, _point(pose.x + gps_shift, pose.y), (90. - degrees(pose.yaw)) % 360.))
        messages.clear()
        engine.update()
        if logger.exception.called or len(messages) != 1 or "NavDestination" not in params:
          raise RuntimeError("Unexpected navigation state")
        _, shown, remaining = tf.choose(messages[0])
        fix_distance = d
      if d >= length:
        gap = hypot(pose.x - trip.detour - tr.LAST, pose.y - (tr.GAP if trip.side == "left" else -tr.GAP))
        result = "arrived" if gap <= 5. else "missed"
        break
      if tick % 2 == 0:
        detector.queue.append(ts.sample(trip, pose, tick, d, layout))
        if gate.allow is None or (arm == "watch" and gate.stop is None and d + tf.RADIUS + 1. < anchor):
          packet, withheld[tick] = observe(scene, trip, tick, d)
          gate.queue.append(packet)
      gate.receive(tick)
      confirmed = detector.receive(tick, d)
      prior.update(d, confirmed)
      if remaining is not None and shown in ("left", "right") and shown != first and second == "through":
        mapped = remaining - (d - fix_distance)
        if first == "through":
          slow |= arm in ("pace", "watch") and mapped <= 22.
          if arm == "local":
            action, observed = tl.decision("local", mapped, confirmed, pending, trip.speed)
          else:
            action, observed = prior.decide("reserve", mapped, confirmed, 0, trip.speed)
          pending = pending + 1 if action == "wait" else 0
          if action == "handoff":
            result = "nav_help"
            break
          if action == "turn":
            assert observed is not None
            chosen, mapped_at, local_at = tick, mapped, observed
            anchor = d + (mapped if arm in ("map", "tight") else observed)
            # World response only. Neither the gate nor the selector sees the physical center.
            branch = tl.branch(s, (trip.detour - 16., trip.detour))
            if branch is None:
              result = "invalid"
              break
            selected, first = branch, shown
        elif gate.allow is not None:
          action, _ = tl.decision("reserve", mapped, confirmed, 0, trip.speed)
          if action == "handoff":
            result = "nav_help"
            break
          if action == "turn":
            next_center = selected + tr.GAP - 2. * tf.RADIUS + tf.ARC
            if tl.branch(s, (next_center,)) is None:
              result = "invalid"
              break
            second = shown
      target = 2. if slow and chosen is None else trip.speed
      # Post hoc rolling-entry check. End the check 1 m before the estimated
      # line. Do not use the true physical line or the withheld identities.
      if (arm == "watch" and gate.allow is not None and gate.stop is None and d + tf.RADIUS + 1. < anchor
          and permission(tick, tuple(gate.seen), anchor, False) is None):
        withdrawn, gate.allow, gate.check = tick, None, None
      if chosen is not None and gate.allow is None:
        response = gate.act(tick, motion.speed, anchor)
        if tick == gate.stop:
          margin = selected - tf.RADIUS - s
        if response == "handoff":
          result = "signal_help"
          break
        if response == "brake":
          target = 0.
        else:
          # Emitter IDs only enter the score after the gate's decision.
          assert gate.check is not None
          actual = tuple(withheld[p.capture][i] for p, i in zip(gate.seen, gate.check, strict=True))
          association = int(bool(association) or any(a != (0 if selected == trip.detour else -1) for a in actual))
      initial = motion.speed
      motion.advance(target)
      line = selected - tf.RADIUS - tl.ORIGIN
      if chosen is not None and entry is None:
        entry = entry_time(tick, line - d, initial, motion.speed)
        if entry is None:
          continue
        wrong = int(selected != trip.detour)
        if not green(scene, -wrong, entry, nominal):
          result = "red"
          break
        if gate.allow is None:
          result = "overrun"
          break
        if wrong:
          result = "spur"
          break
  return {"side": trip.side, "speed": trip.speed, "road": road, "scene": scene, "arm": arm, "outcome": result,
          "choice_s": seconds(chosen), "map_m": mapped_at, "local_m": local_at, "spur": wrong, "wrong_lamp": association,
          "stop_s": seconds(gate.stop), "margin_m": margin, "allow_s": seconds(gate.allow), "entry_s": entry, "withdraw_s": seconds(withdrawn)}


def seconds(tick: int | None) -> float | None:
  return None if tick is None else tick / 10.


def cases():
  for side, speed, road, scene, arm in product(("left", "right"), (3., 4.), ROADS, SCENES, ARMS):
    yield run(tr.Trip(side, 108., speed), road, scene, arm)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(cases()))


if __name__ == "__main__":
  main()
