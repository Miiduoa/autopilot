"""Desktop roundabout guidance experiment. No live routing, driver or vehicle outputs."""
import argparse
import csv
from dataclasses import dataclass, replace
from itertools import pairwise, product
from math import ceil, cos, degrees, floor, hypot, pi, sin
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openpilot.selfdrive.navigation import helpers, navd
from openpilot.tools.corolla_sil.junction_nav import _point
from openpilot.tools.corolla_sil.navigation_arrival import Observation, _Receiver
from openpilot.tools.corolla_sil.navigation_gap import EXTERNAL

APPROACH, CIRCUMFERENCE, STREET = 40., 128., 48.
RADIUS = CIRCUMFERENCE / (2. * pi)
SIDES = {"right": 32, "left": 96}
ENTRIES = ("west", "east")
LAYOUTS = {"wide": (32, 64, 96), "close": (24, 32, 40, 64, 88, 96, 104)}
SPEEDS = (3.2, 4.)
FAULTS = ("clean", "noise", "jump", "lag", "bias", "gps_gap", "speed_jump", "linked", "wrong_text", "miss")
EXIT = "exit roundabout"


@dataclass(frozen=True)
class Trip:
  entry: str
  side: str
  layout: str
  speed: float

  @property
  def target(self):
    return SIDES[self.side]

  @property
  def number(self):
    return LAYOUTS[self.layout].index(self.target) + 1

  def gate(self, arc: float) -> int:
    """Last available 1 Hz sample 4 m before an exit. Only the fixture and scorer know the gates."""
    return floor((APPROACH + arc - 4.) / self.speed + 1e-9)

  def position(self, s: float, miss: bool = False):
    x, y, bearing = pose(s, None if miss else self.target)
    return (x, y, bearing) if self.entry == "west" else (-x, -y, (bearing + 180.) % 360.)


def pose(s: float, turn: int | None) -> tuple[float, float, float]:
  """East, north, heading clockwise from north. s=0 at entry. None continues around the ring."""
  if s < 0.:
    return s - RADIUS, 0., 90.
  arc = s if turn is None else min(turn, s)
  angle = pi + arc / RADIUS
  r = RADIUS + (s - arc)
  yaw = angle if s > arc else angle + pi / 2.
  return r * cos(angle), r * sin(angle), (90. - degrees(yaw)) % 360.


def route(trip: Trip, wrong_text: bool) -> list[dict]:
  """Directions subset. Maneuvers are at step starts, the banners refer to the next maneuver."""
  n = trip.number
  text = f"Exit {n + int(wrong_text)}"
  maneuvers = [{"type": "depart"}, {"type": "roundabout", "modifier": trip.side, "exit": n},
               {"type": EXIT, "modifier": "right"}, {"type": "arrive"}]
  banners = [{"type": "roundabout", "modifier": trip.side, "text": text}, {"type": EXIT, "modifier": "right", "text": text},
             {"type": "arrive", "text": "Destination"}]
  steps = []
  for i, offsets in enumerate(([-APPROACH, 0.], range(trip.target + 1), [trip.target, trip.target + STREET])):
    path = [trip.position(s)[:2] for s in offsets]
    coordinates = [_point(*p) for p in path]
    distance = sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in pairwise(path))
    steps.append({"distance": distance, "duration": distance / trip.speed, "geometry": {"type": "LineString", "coordinates": coordinates},
                  "maneuver": {**maneuvers[i], "location": coordinates[0]},
                  "bannerInstructions": [{"distanceAlongGeometry": distance, "primary": banners[i]}]})
  goal = steps[-1]["geometry"]["coordinates"][-1]
  steps.append({"distance": 0., "duration": 0., "geometry": {"type": "LineString", "coordinates": [goal, goal]},
                "maneuver": {**maneuvers[-1], "location": goal}, "bannerInstructions": []})
  return steps


@dataclass(frozen=True)
class Banner:
  kind: str
  modifier: str
  text: str
  meters: float


class Check:
  """One-second fixes. Only valid exit banners and measured GPS speed are inputs."""
  def __init__(self, guard: bool = False):
    self.guard = guard
    self.previous: Banner | None = None
    self.speed = 0.
    self.inconsistent = False
    self.passed = False

  def update(self, banner: Banner | None, speed: float) -> Banner | None:
    old = self.previous
    if banner is None or banner.kind != EXIT or not 0. <= speed <= 50.:
      self.previous = None
      return None
    if old is None or (old.modifier, old.text) != (banner.modifier, banner.text):
      self.inconsistent = self.passed = False
      self.previous, self.speed = banner, speed
      return banner
    if self.passed:
      return None
    if self.guard and abs(speed - self.speed) > 3.:
      # Unreliable speed. Retain this actual observation and restart on the next valid banner.
      self.previous = None
      return banner
    predicted = old.meters - (speed + self.speed) / 2.
    self.speed = speed
    if predicted < -3.:
      self.passed = True
      return None
    if abs(predicted - banner.meters) > 3.:
      self.previous = replace(banner, meters=predicted)
      if self.inconsistent:
        return None
      self.inconsistent = True
      return replace(banner, meters=max(0., predicted))
    self.inconsistent = False
    self.previous = banner
    return banner


def measurement(trip: Trip, fault: str, tick: int) -> tuple[Observation, float, bool]:
  s = tick * trip.speed - APPROACH
  early, gate = trip.gate(trip.target - 8), trip.gate(trip.target)
  error = 8. if (fault in ("jump", "linked") and tick == early) or (fault == "bias" and s >= 0.) else 0.
  if fault == "lag" and tick == gate:
    error = -8.
  x, y, bearing = trip.position(s + error, miss=fault == "miss")
  if fault == "noise":
    x += 1.5 * sin(1.7 * tick)
    y += 1.5 * cos(2.1 * tick)
  v = trip.speed + .2 * (-1) ** tick
  if fault in ("speed_jump", "linked") and tick == early:
    v += 16.
  return Observation(tick, tick, EXTERNAL, _point(x, y), bearing), v, fault == "gps_gap" and tick == gate


def replay(trip: Trip, fault: str) -> tuple[dict[str, list[Banner | None]], int | None, bool]:
  if trip.entry not in ENTRIES or trip.layout not in LAYOUTS or trip.side not in SIDES or trip.speed not in SPEEDS or fault not in FAULTS:
    raise ValueError("Unknown synthetic navigation case")
  steps = route(trip, fault == "wrong_text")
  lon, lat = steps[-1]["geometry"]["coordinates"][-1]
  params = {"NavDestination": {"longitude": lon, "latitude": lat}}
  calls = []
  packets = []

  def get(url, **kwargs):
    xy, goal = (tuple(map(float, pair.split(","))) for pair in url.rsplit("/", 1)[1].split(";"))
    if goal != (lon, lat) or kwargs["timeout"] != 10 or kwargs["params"]["banner_instructions"] != "true":
      raise RuntimeError("Unexpected route request")
    calls.append(xy)
    payload = {"code": "Ok", "routes": [{"legs": [{"steps": steps}]}]} if len(calls) == 1 else {"code": "NoRoute", "routes": []}
    return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: payload)

  def send(topic, packet):
    if topic == "navInstruction":
      msg = packet.navInstruction
      packets.append(Banner(msg.maneuverType, msg.maneuverModifier, msg.maneuverPrimaryText, float(msg.maneuverDistance)) if packet.valid else None)

  sm, pm = _Receiver(), SimpleNamespace(send=send)
  service = SimpleNamespace(get=get, exceptions=navd.requests.exceptions)
  clock = SimpleNamespace(monotonic=lambda: sm.recv_time[EXTERNAL])
  checks = {"check": Check(), "guard": Check(guard=True)}
  outputs: dict[str, list[Banner | None]] = {"raw": packets, "check": [], "guard": []}
  end = CIRCUMFERENCE + 12. if fault == "miss" else trip.target + STREET
  reroute = None
  with (patch.object(navd, "os", environ={"MAPBOX_TOKEN": "offline"}), patch.object(navd, "requests", service),
        patch.object(helpers, "time", clock), patch.object(navd, "cloudlog") as logger):
    engine = navd.RouteEngine(sm, pm, params=params)
    for tick in range(ceil((APPROACH + end) / trip.speed) + 1):
      obs, speed, gap = measurement(trip, fault, tick)
      sm.consume(obs)
      sm[EXTERNAL].speed = speed
      sm[EXTERNAL].hasFix = not gap
      engine.update()
      if len(packets) != tick + 1 or logger.exception.called or not calls or "NavDestination" not in params:
        raise RuntimeError("Unexpected route error, packet count or removed destination")
      for method, check in checks.items():
        outputs[method].append(check.update(packets[-1], sm[EXTERNAL].speed))
      if len(calls) > 1:
        if calls[-1] != obs.location or packets[-1] is not None:
          raise RuntimeError("Expected a request from the latest fix followed by NoRoute")
        reroute = tick
        break
  return outputs, reroute, engine.visited_destination


def cue(banner: Banner | None) -> bool:
  return banner is not None and banner.kind == EXIT and 0. <= banner.meters <= 8.


def score(trip: Trip, fault: str) -> dict:
  outputs, reroute, visited = replay(trip, fault)
  raw = outputs["raw"]
  exits = LAYOUTS[trip.layout]
  gate = trip.gate(trip.target)
  first = raw[0]
  if first is None or first.kind != "roundabout":
    raise RuntimeError("Missing entry banner")
  expected = f"Exit {trip.number}"
  true_distance = trip.target + APPROACH - gate * trip.speed
  later = [trip.gate(arc) for arc in exits if arc > trip.target and trip.gate(arc) < len(raw)] if fault == "miss" else []
  row = {"entry": trip.entry, "side": trip.side, "layout": trip.layout, "speed_mps": trip.speed, "fault": fault, "target": trip.number,
         "entry_side": first.modifier, "entry_text": first.text, "entry_m": first.meters, "gate_s": gate,
         "truth_m": true_distance, "reroute_s": reroute, "end_s": len(raw) - 1, "visited": int(visited), "later_gates": len(later)}
  for method, data in outputs.items():
    gate_msg = data[gate]
    numbers = [i for i, arc in enumerate(exits, 1) if arc <= trip.target and cue(data[trip.gate(arc)])]
    choice = numbers[0] if numbers else None
    exit_msg = gate_msg if gate_msg is not None and gate_msg.kind == EXIT else None
    distance = exit_msg.meters if exit_msg else None
    text_ok = bool(exit_msg and exit_msg.text == expected)
    post = sum(cue(data[tick]) for tick in later) if later else None
    prior = data[trip.gate(trip.target - 8)] if trip.layout == "close" else None
    row.update({f"{method}_first": choice, f"{method}_prior_m": prior.meters if prior and prior.kind == EXIT else None,
                f"{method}_gate_m": distance, f"{method}_gate_err_m": None if distance is None else distance - true_distance,
                f"{method}_gate_text": exit_msg.text if exit_msg else None,
                f"{method}_match": int(choice == trip.number and text_ok), f"{method}_later": post})
  return row


def cases():
  for entry, side, layout, speed, fault in product(ENTRIES, SIDES, LAYOUTS, SPEEDS, FAULTS):
    yield score(Trip(entry, side, layout, speed), fault)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  with args.csv.open("w", newline="") as stream:
    writer = None
    for row in cases():
      if writer is None:
        writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
      writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
  main()
