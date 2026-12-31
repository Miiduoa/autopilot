"""Offline unverified distances after NoRoute. Never emit a navigation message or an arrival."""
import argparse
import csv
from dataclasses import dataclass, replace
from itertools import product
from math import atan2, ceil, degrees, hypot
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.navigation import helpers, navd
from openpilot.selfdrive.navigation.route import along_path, cumulative_distance, local_meters
from openpilot.tools.corolla_sil import circle_missed as cm
from openpilot.tools.corolla_sil import nav_circle as nc
from openpilot.tools.corolla_sil.junction_nav import _point
from openpilot.tools.corolla_sil.navigation_arrival import _Receiver
from openpilot.tools.corolla_sil.navigation_gap import EXTERNAL, _Params

SCENES = ("follow", "success", "retry", "down", "noise", "gap", "shift", "skew", "common", "shadow", "phantom",
          "ghost", "restore_ghost", "cancel")
METHODS = ("empty", "project", "match", "radial")
TTL = 40


@dataclass(frozen=True)
class Note:
  """Research output only. A number is always unverified, never a valid instruction."""
  unverified_m: float | None = None

  @property
  def state(self) -> str:
    return "unverified" if self.unverified_m is not None else "blank"


class Snapshot:
  """The last accepted arc and outgoing segment. No destination status is stored."""
  def __init__(self, goal: tuple, arc: np.ndarray, outgoing: np.ndarray, tick: int):
    self.goal = goal
    self.arc = arc.copy()
    self.length = float(cumulative_distance(arc)[-1])
    a = local_meters(arc[-1], arc[-2])
    b = local_meters(outgoing[1], outgoing[0])
    norm = hypot(*a) * hypot(*b)
    self.radial = norm > 1e-6 and abs(float(a @ b)) <= .35 * norm
    self.tick = tick
    self.last: tuple[int, float, int] | None = None
    self.discarded = False

  def hints(self, tick: int, goal: tuple | None, position: tuple | None) -> dict[str, Note]:
    notes = dict.fromkeys(METHODS, Note())
    if self.discarded or self.goal != goal or not 0 < tick - self.tick <= TTL:
      self.discarded = True
      return notes
    if position is None:
      self.last = None
      return notes
    along, off = along_path(self.arc, position)
    notes["project"] = Note(max(0., self.length - along))
    if off > 3.:
      self.last = None
      return notes
    streak = 1
    if self.last is not None:
      previous, distance, count = self.last
      if tick - previous == 1 and 1. <= along - distance <= 6.:
        streak += count
    self.last = tick, along, streak
    if streak >= 3:
      notes["match"] = notes["project"]
      if self.radial:
        notes["radial"] = notes["match"]
    return notes


def planned(trip: nc.Trip, scene: str) -> list[dict]:
  steps = cm.initial(trip, scene in ("shift", "common"))
  if scene in ("common", "skew"):
    origin, goal = steps[2]["geometry"]["coordinates"]
    x, y = local_meters(origin, cm.CENTER)
    # The common error keeps a radial exit despite its wrong position. The legitimate skew does not.
    bend = 10. if scene == "skew" else 0.
    via = _point(float(x + (14. * x - bend * y) / nc.RADIUS), float(y + (14. * y + bend * x) / nc.RADIUS))
    cm.set_path(steps[2], [origin, via, goal])
  return steps


def sample(trip: nc.Trip, scene: str, t: int, street: list) -> tuple[cm.Observation, bool]:
  past = t * trip.speed - nc.APPROACH - trip.target
  kind = {"follow": "follow", "noise": "miss_noise", "shadow": "long_shadow_down"}.get(scene, "miss")
  obs, _ = cm.sample(trip, kind, t)
  if scene == "skew" and past > nc.CIRCUMFERENCE:
    # Follow the valid bent departure after the second opportunity to leave.
    a, b, c = street
    first = hypot(*local_meters(b, a))
    s = past - nc.CIRCUMFERENCE
    if s > first:
      a, b, s = b, c, s - first
    x, y = local_meters(b, a)
    p = np.asarray(a) + min(1., s / hypot(x, y)) * (np.asarray(b) - a)
    obs = replace(obs, location=(float(p[0]), float(p[1])), bearing=degrees(atan2(x, y)) % 360.)
  return obs, scene == "gap" and 104. <= past <= 116.


@dataclass(frozen=True)
class Frame:
  t: int
  notes: dict[str, Note]


def replay(trip: nc.Trip, scene: str) -> tuple[dict, list[Frame]]:
  if (scene not in SCENES or trip.layout != "close" or trip.entry not in nc.ENTRIES
      or trip.side not in nc.SIDES or trip.speed not in nc.SPEEDS):
    raise ValueError("Unsupported fallback scenario")
  # A near and a distant counterexample can have identical simulated GPS prefixes.
  steps = planned(trip, scene)
  failures = 0 if scene in ("success", "follow") else 1 if scene in ("retry", "restore_ghost") else -1
  service = cm.Service(steps, failures)
  params = _Params(NavDestination={"longitude": service.goal[0], "latitude": service.goal[1]})
  sm = _Receiver()
  clock = SimpleNamespace(monotonic=lambda: sm.recv_time[EXTERNAL])
  packets = []
  pm = SimpleNamespace(send=lambda topic, msg: packets.append(msg) if topic == "navInstruction" else None)
  start = nc.APPROACH + trip.target
  follow = scene in ("follow", "shadow", "phantom")
  street = steps[2]["geometry"]["coordinates"]
  after = steps[2]["distance"] if scene == "skew" else nc.STREET
  end = ceil((start + (0. if follow else nc.CIRCUMFERENCE) + after + (36. if "ghost" in scene else 0.)) / trip.speed)
  snapshot = None
  frames: list[Frame] = []
  recovered = visited = removed = None
  cancelled = no_fix = old = 0

  with (patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}), patch.object(navd, "requests", service),
        patch.object(helpers, "time", clock), patch.object(navd, "cloudlog") as logger):
    engine = cm.Confirmed(sm, pm, params=params)
    for t in range(end + 1):
      if scene == "cancel" and t * trip.speed - start >= 68. and "NavDestination" in params:
        params.remove("NavDestination")
      obs, gap = sample(trip, scene, t, street)
      sm.consume(obs)
      sm[EXTERNAL].hasFix = not gap
      sm[EXTERNAL].speed = trip.speed + .2 * (-1) ** t
      service.tick = t
      previous = len(service.calls)
      engine.update()
      if logger.exception.called or len(packets) != t + 1 or not service.calls:
        raise RuntimeError(f"Unexpected engine failure at {scene} t={t}: {logger.exception.call_args}")
      packet = packets[-1]
      goal = engine.requested_destination()
      if len(service.calls) > previous:
        _, origin, route = service.calls[-1]
        if origin != obs.location or gap:
          raise RuntimeError("Request position mismatch")
        if route:
          if engine.route is not route:
            raise RuntimeError("Successful response not adopted")
          snapshot = None
          if previous and recovered is None:
            recovered = t
      if engine.visited_destination and visited is None:
        visited = t
      if goal is None and scene != "cancel":
        removed = t
        break
      if engine.route is not None:
        index = engine.step_idx
        paths = engine.route_geometry
        if (packet.valid and packet.navInstruction.maneuverType == nc.EXIT and goal is not None and
            index is not None and paths is not None and index + 1 < len(paths)):
          snapshot = Snapshot(goal, paths[index], paths[index + 1], t)
        elif packet.valid:
          snapshot = None
        continue

      if packet.valid or engine.visited_destination:
        raise RuntimeError("No route must stay invalid and must not mark arrival")
      pos = engine.last_position if helpers.latest_gps_source(sm) is not None else None
      notes = snapshot.hints(t, goal, pos) if snapshot else dict.fromkeys(METHODS, Note())
      if goal is None:
        cancelled += 1
      else:
        no_fix += int(pos is None)
        old += int(snapshot is not None and t - snapshot.tick > TTL)
        frames.append(Frame(t, notes))
      if (pos is None or goal is None) and any(note.unverified_m is not None for note in notes.values()):
        raise RuntimeError("Unexpected fallback on missing GPS or cancelled route")

  calls = service.calls[1:]
  def false_arrival(when):
    if when is None:
      return False
    past = when * trip.speed - start
    if scene == "skew" and past > nc.CIRCUMFERENCE:
      first = hypot(14., 10.)
      moved = past - nc.CIRCUMFERENCE
      if moved < first:
        return True  # Still at least 34 m short in the radial direction.
      return first + hypot(34., 10.) - moved > 5.
    kind = "ghost" if "ghost" in scene else "follow" if follow else "miss"
    return cm.closest(kind, past) > 5.

  return {"entry": trip.entry, "side": trip.side, "speed_mps": trip.speed, "scene": scene,
          "request_s": calls[0][0] if calls else None, "requests": len(calls), "no_route": sum(not steps for _, _, steps in calls),
          "restored_s": recovered, "cancel_ticks": cancelled, "invalid_ticks": len(frames), "no_fix": no_fix, "expired": old,
          "visited_s": visited, "removed_s": removed, "false_visit": int(false_arrival(visited)), "false_remove": int(false_arrival(removed))}, frames


def score(trip: nc.Trip, scene: str) -> dict:
  row, frames = replay(trip, scene)
  # Only after replay, compare with physical distance to the second planned exit.
  # On a successful departure or after passing that exit the old distance has no legitimate use.
  on_ring = scene not in ("follow", "shadow", "phantom")
  truth = [nc.APPROACH + trip.target + nc.CIRCUMFERENCE - frame.t * trip.speed if on_ring else -1. for frame in frames]
  row["near"] = sum(0. <= d <= 8. for d in truth)
  row["out"] = sum(d < 0. for d in truth)
  for method in METHODS:
    good = wrong = false_near = near_ok = missing = 0
    for frame, d in zip(frames, truth, strict=True):
      estimate = frame.notes[method].unverified_m
      if estimate is None:
        missing += 1
        continue
      if d >= 0. and abs(estimate - d) <= 3.:
        good += 1
      else:
        wrong += 1
      false_near += int(estimate <= 8. and not 0. <= d <= 8.)
      near_ok += int(estimate <= 8. and 0. <= d <= 8. and abs(estimate - d) <= 3.)
    row.update({f"{method}_good": good, f"{method}_wrong": wrong, f"{method}_missing": missing,
                f"{method}_false_near": false_near, f"{method}_near_ok": near_ok})
  return row


def cases():
  for entry, side, speed, scene in product(nc.ENTRIES, nc.SIDES, nc.SPEEDS, SCENES):
    yield score(nc.Trip(entry, side, "close", speed), scene)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  with args.csv.open("w", newline="") as f:
    writer = None
    for row in cases():
      if writer is None:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
      writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
  main()
