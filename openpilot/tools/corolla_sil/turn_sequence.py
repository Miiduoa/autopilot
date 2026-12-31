"""Causal first-turn spacing experiment for the desktop reroute simulation.

Replay the same RouteEngine, clocks and branch scorer. Only the anonymous
sensor and offline branch selection of turn_landmark are substituted. No
vehicle data, online route service, production hooks or parallel workers.
"""
import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_landmark as tl
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.turn_fault import RADIUS, Pose
from openpilot.tools.corolla_sil.turn_reroute import Trip

ARMS = ("local", "reserve", "anchor", "sequence", "veto")
PROFILES = (*tl.SENSORS, "hidden", "repeat", "bad_gap", "bad_ghost", "upstream", "bad_only")
BASE_DECISION = tl.decision
BASE_SENSOR = tl.observe
BASE_BRANCH = tl.branch


def sample(trip: Trip, pose: Pose, tick: int, distance: float, profile: str) -> tl.Reading:
  """Sensor simulator only. The additional failures affect the initial straight."""
  if profile not in PROFILES:
    raise ValueError("Invalid sequence profile")
  sensor = "ghost" if profile == "bad_ghost" else profile if profile in tl.SENSORS else "normal"
  reading = BASE_SENSOR(trip, pose, tick, distance, sensor)
  if pose.yaw != 0. or pose.y != 0.:
    return reading
  if profile == "hidden" and pose.x < trip.detour - 16.:
    # The spur leaves the field before the intended turn enters it (range <=15 m).
    return tl.Reading(tick, distance, ())
  if profile == "repeat" and pose.x < trip.detour - 32.:
    # An additional spur 16 m before the usual spur. Use the identical sensor.
    return BASE_SENSOR(trip, Pose(pose.x + 16., 0., 0.), tick, distance, sensor)
  if profile == "upstream" and 3. <= trip.detour - 8. - pose.x <= 15.:
    # Simulate a phantom 8 m before the real junction using the same quantization.
    extra = BASE_SENSOR(trip, Pose(pose.x + 8., 0., 0.), tick, distance, sensor)
    return tl.Reading(tick, distance, tuple(sorted((*reading.ranges, *extra.ranges))))
  if profile == "bad_only" and pose.x >= trip.detour - 16.:
    # The preceding spur is still detected. Replace the true first turn by a phantom.
    if 3. <= trip.detour + 8. - pose.x <= 15.:
      return BASE_SENSOR(trip, Pose(pose.x - 8., 0., 0.), tick, distance, sensor)
    return tl.Reading(tick, distance, ())
  return reading


@dataclass
class Evidence:
  predicted: float | None = None
  matched: bool = False


class Spacing:
  """Only delayed confirmations, odometry, a map interval and current maneuver distance."""
  def __init__(self, hint: float, require_current: bool, veto: bool = False):
    if not 10. <= hint <= 30.:
      raise ValueError("Unsupported spacing")
    self.hint = hint
    self.require_current = require_current
    self.veto = veto
    self.odometer = 0.
    self.stations: list[float] = []
    self.committed = False
    self.evidence = Evidence()

  def update(self, odometer: float, confirmed: tuple[float, ...]) -> None:
    if odometer < self.odometer:
      raise ValueError("Odometer moved backwards")
    self.odometer = odometer
    if self.committed:
      return
    for distance in confirmed:
      station = odometer + distance
      # Each input has already passed the two-capture check. Freeze the
      # first estimate rather than counting repeat ticks as more evidence.
      if all(abs(station - previous) > 1. for previous in self.stations):
        self.stations.append(station)

  def decide(self, arm: str, mapped: float, ranges: tuple[float, ...], pending: int, speed: float) -> tuple[str, float | None]:
    if self.committed:
      return BASE_DECISION("reserve", mapped, ranges, pending, speed)
    threshold = RADIUS + tl.stop_distance(speed) + speed / 10.
    # A passed landmark forecasts the next one. Do not choose among
    # ambiguous predecessors. Do not let an unobserved prior turn the car.
    candidates = [s + self.hint - self.odometer for s in self.stations
                  if s <= self.odometer and abs(s + self.hint - self.odometer - mapped) <= 9.]
    predicted = candidates[0] if len(candidates) == 1 else None
    observed = min(ranges, key=lambda r: abs(r - mapped), default=None)
    matches = [] if predicted is None else [r for r in ranges if abs(r - predicted) <= 1.]
    self.evidence = Evidence(predicted, len(matches) == 1)
    # Post hoc variant. A closer plausible junction may contradict the
    # interval. Ask for help at its own deadline even if the prior is absent.
    if self.veto:
      for r in ranges:
        if r <= threshold and abs(r - mapped) <= 9. and (predicted is None or r < predicted - 1.):
          return "handoff", r
    if predicted is None:
      return ("handoff" if mapped <= threshold else "go"), observed
    if self.require_current and len(matches) != 1:
      return ("handoff" if predicted <= threshold else "go"), observed
    target = matches[0] if self.require_current else predicted
    if target > 9.:
      return "go", observed
    self.committed = True
    return "turn", matches[0] if self.require_current else observed


def run(trip: Trip, offset: str, profile: str, arm: str) -> dict:
  if profile not in PROFILES or arm not in ARMS:
    raise ValueError("Invalid spacing trial")
  policy = Spacing(24. if profile in ("bad_gap", "bad_ghost", "bad_only") else 16., arm != "anchor", arm == "veto")

  class Receiver(tl.Landmarks):
    def receive(self, tick, odometer) -> tuple[float, ...]:
      confirmed = super().receive(tick, odometer)
      policy.update(odometer, confirmed)
      return confirmed

  def observe(trip, pose, tick, distance, sensor):
    return sample(trip, pose, tick, distance, profile)

  def branch(station, candidates):
    if profile == "repeat" and len(candidates) == 2:
      candidates = (candidates[0] - 16., *candidates)
    return BASE_BRANCH(station, candidates)

  baseline = arm if arm in ("local", "reserve") else "reserve"
  sensor = profile if profile in tl.SENSORS else "normal"
  with (patch.object(tl, "Landmarks", Receiver), patch.object(tl, "observe", observe),
        patch.object(tl, "branch", branch), patch.object(tl, "decision", BASE_DECISION if arm == baseline else policy.decide)):
    result = tl.run(trip, offset, sensor, baseline)
  # The extra junction has already been passed before any first-turn
  # decision here, so the original nearest-opening margin remains valid.
  if profile == "repeat" and result["true_lead_m"] is not None and result["true_lead_m"] >= 32.:
    raise RuntimeError("Check earlier spur in handoff geometry")
  return {**result, "sensor": profile, "arm": arm, "pred_m": policy.evidence.predicted, "match": policy.evidence.matched}


def paired(trip: Trip, offset: str, profile: str) -> dict:
  row = {"side": trip.side, "x_m": trip.detour, "speed": trip.speed, "offset": offset, "sensor": profile}
  for arm in ARMS:
    trial = run(trip, offset, profile, arm)
    row[arm] = trial["outcome"]
    row[arm + "_margin_m"] = trial["next_margin_m"]
    row[arm + "_early"] = int(trial["early"])
    if arm in ("sequence", "veto"):
      for key in ("first_s", "true_lead_m", "map_m", "pred_m", "local_m", "match", "turn1", "goal_m"):
        row[("veto_" if arm == "veto" else "") + key] = trial[key]
  return row


def cases():
  for side, corner, speed, bias, profile in product(("left", "right"), (108., 132.), (3., 4.), tl.OFFSETS, PROFILES):
    yield paired(Trip(side, corner, speed), bias, profile)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(cases()))


if __name__ == "__main__":
  main()
