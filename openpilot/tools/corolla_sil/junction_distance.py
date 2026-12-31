"""How far would a synthetic turn move if keyed to the last reported maneuver distance?

Replay the same longitudinal trace for all offsets. Compare navd distance
with projection onto the single straight approach; no road selection,
world-to-car localization or real steering is modeled.
"""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.selfdrive.navigation.route import local_meters, nearest_segment
from openpilot.tools.corolla_sil.junction import CASES, PLANTS, RADII, TURN, Case, geometry, inputs, replay
from openpilot.tools.corolla_sil.junction_nav import JunctionNav
from openpilot.tools.corolla_sil.junction_path import evaluate_path
from openpilot.tools.corolla_sil.route_turns import EXTRA_DELAY

OFFSETS = ((0., 0.), (-1., 0.), (-.5, 0.), (.5, 0.), (1., 0.), (0., 3.), (0., 6.), (0., 10.), (-.5, 6.))


def estimates(nav: JunctionNav, t: float, x: float, dx: float, dy: float) -> tuple[str, float, float]:
  direction = nav.step(t, x + dx, north_m=dy)
  engine = nav.engine
  if direction is None or nav.distance_m is None or engine is None or engine.route_geometry is None or engine.last_position is None:
    raise RuntimeError("Expected a usable route and GPS fix")
  segment = engine.route_geometry[0]
  if len(segment) != 2 or engine.step_idx != 0:
    raise ValueError("Projection study is limited to a single straight approach")
  line = local_meters(segment, segment[0])
  point = local_meters(engine.last_position, segment[0])
  _, u, _ = nearest_segment(line[:1], line[1:], point)
  projected = float((1. - u) * np.linalg.norm(line[1] - line[0]))
  return direction, nav.distance_m, projected


def shifted(direction: str, station: float) -> tuple[list[float], list[float]]:
  s, k = geometry(direction)
  return [0., *(value - s[1] + station for value in s[1:])], k


def evaluate(case: Case, direction: str, plant: str) -> list[dict]:
  obs = inputs(case, direction)
  loop, result = replay(obs, plant, "pace")
  t, x, v = result.t, result.cols["x"], result.cols["v_true"]
  reference = geometry(direction)
  lag = float(loop.CP.steerActuatorDelay)
  rows = []
  for dx, dy in OFFSETS:
    # Acquire the map at the origin. Apply a position error to each later
    # GPS update. The approach odometer (x) is assumed exact for this study.
    with JunctionNav(obs.route, TURN) as nav:
      nav.step(0., 0.)
      for at, _, _ in loop.fixes[1:-1]:
        nav.step(at, float(np.interp(at, t, x)) + dx, north_m=dy)
      at = loop.fixes[-1][0]
      odometer = float(np.interp(at, t, x))
      chosen, reported, projected = estimates(nav, at, odometer, dx, dy)
    if chosen != loop.evidence.last or odometer >= obs.line:
      raise RuntimeError("Approach replay changed the route or selected a fix too late")
    row = {"case": case.name, "intended": direction, "plant": plant, "east_error_m": dx, "north_error_m": dy,
           "last_fix_s": at, "travel_m": odometer, "reported_m": reported, "projected_m": projected}
    for method, distance in (("nav", reported), ("projection", projected)):
      start = odometer + distance
      if start - lag * max(v) <= obs.line:
        raise RuntimeError("Turn preview before the final approach fix")
      curve = shifted(chosen, start)
      row[method + "_error_m"] = start - TURN
      for extra, field in ((0., "_margin_m"), (EXTRA_DELAY, "_delayed_m")):
        path = evaluate_path(t, x, v, curve, reference, loop.CP.carFingerprint, lag + extra, lag)
        if not path.exited:
          raise RuntimeError("Incomplete curve")
        row[method + field] = path.margin_m
    rows.append(row)
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  with args.csv.open("w", newline="") as f:
    writer = None
    for case, direction, plant in product((c for c in CASES if c.name in ("green", "red")), RADII, PLANTS):
      for row in evaluate(case, direction, plant):
        if writer is None:
          writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
          writer.writeheader()
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
