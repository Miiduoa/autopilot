"""Offline lower bound on stopping distance after a synthetic observation.

Examine the first possible response time even if the existing controller
cannot reach the assumed deceleration envelope. Never issue control requests.
Flat grade, forward motion, no brake or gas pedal and no external braking.
"""
import argparse
from pathlib import Path
import math

from openpilot.tools.corolla_sil import moving_trace, recovery_single
from openpilot.tools.corolla_sil.moving_gate import BUMPER
from openpilot.tools.corolla_sil.moving_replay import PLANTS
from openpilot.tools.corolla_sil.plant import ACCEL_MIN, PlantParams

DT = .01


def lower_distance(speed: float, acceleration: float, plant: PlantParams) -> float:
  """Lower distance bound under the virtual brake response, starting *after* queued inputs.

  The most negative permitted steady response and the shortest time constant
  give a pointwise lower envelope. The fastest decay is the braking branch
  for both models. No control law, target update, or transmission is modeled.
  """
  limit = ACCEL_MIN * plant.gain
  if (not all(map(math.isfinite, (speed, acceleration, limit, plant.brake_tau, plant.gas_tau)))
      or not 0. <= speed <= 60. or limit >= 0. or acceleration < limit or not DT <= plant.brake_tau <= plant.gas_tau):
    raise ValueError("Invalid response for the flat-road envelope")
  distance = 0.
  for _ in range(6000):
    if speed == 0.:
      return distance
    acceleration += DT / plant.brake_tau * (limit - acceleration)
    following = max(0., speed + acceleration * DT)
    distance += .5 * (speed + following) * DT
    speed = following
  raise ValueError("No finite stop within the diagnostic horizon")


def estimate(kph: int, plant: str, frame: int, distance: float, base, saved: dict | None) -> dict:
  p = PLANTS[plant]
  delay = round(p.brake_delay / DT)
  if p.brake_delay != p.gas_delay or delay < 0 or not math.isclose(p.brake_delay, delay * DT):
    raise ValueError("Expected a common whole-tick input delay")
  c = base.cols
  receipt = 10 * frame
  if not 0 <= receipt < len(base.t) - delay or not math.isfinite(distance) or distance <= 0.:
    raise ValueError("Receipt outside trace or invalid depth")
  z = float(c["x"][receipt]) + distance
  if saved is not None:
    moving_trace.verify({"initial_z_m": z, "receipt_kph": float(c["v_true"][receipt])*3.6}, saved)
  # The baseline can be used up to the first gate admission, when the
  # trajectories still have identical positions and queued observations.
  entry = next((i for i in range(receipt, receipt+31, 10)
                if i + delay < len(base.t) and 0. < z - c["x"][i] <= 35.), None)
  if saved is not None:
    moving_trace.verify({"first_s": None if entry is None else entry / 100.}, saved)
  row = {"kph": kph, "plant": plant, "frame": frame, "range_m": distance,
         "first_s": None if entry is None else entry/100., "delay_s": p.brake_delay}
  for name, at in (("receipt", receipt), ("entry", entry)):
    values = dict.fromkeys(("speed", "available", "instant", "queued_m", "lower_m", "margin_m"))
    if at is not None:
      pending = at + delay
      v = float(c["v_true"][at])
      travel = float(c["x"][pending] - c["x"][at])
      available = z - float(c["x"][at]) - BUMPER - .30
      best = travel + lower_distance(float(c["v_true"][pending]), float(c["a_true"][pending]), p)
      values.update(speed=v, available=available, instant=v**2/(-2*ACCEL_MIN*p.gain),
                    queued_m=travel, lower_m=best, margin_m=available-best)
    row.update({name+"_"+key: value for key, value in values.items()})
  return row


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() in {(args.reports/f).resolve() for f in ("rebound_phase.csv", "recheck_control.csv")}:
    parser.error("Expected separate CSV output")
  base = {(kph, plant): recovery_single.baseline(kph, plant) for kph in (36, 54) for plant in PLANTS}
  rows = [estimate(*key, 10, 34., trace, None) for key, trace in base.items()]
  for (kph, plant, frame, distance), saved in recovery_single.scenarios(args.reports):
    rows.append(estimate(kph, plant, frame, distance, base[kph, plant], saved))
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
