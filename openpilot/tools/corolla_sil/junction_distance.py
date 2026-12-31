"""How far would a synthetic turn move if keyed to the last reported maneuver distance?

Replay the same longitudinal trace for all offsets. Compare the published
distance to east-only projection and the pre-1f17b71 radial calculation.
No road selection, world-to-car localization or real steering is modeled.
"""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.selfdrive.navigation.route import local_meters
from openpilot.tools.corolla_sil.junction import CASES, PLANTS, RADII, TURN, Case, geometry, inputs, replay
from openpilot.tools.corolla_sil.junction_nav import JunctionNav
from openpilot.tools.corolla_sil.junction_path import evaluate_path
from openpilot.tools.corolla_sil.route_turns import EXTRA_DELAY

OFFSETS = ((0., 0.), (-1., 0.), (-.5, 0.), (.5, 0.), (1., 0.), (0., 3.), (0., 6.), (0., 10.), (-.5, 6.))


def estimates(nav: JunctionNav, t: float, x: float, dx: float, dy: float) -> tuple[str, float, float, float]:
  """Return direction, current navInstruction, east-only projection and legacy radial distance."""
  direction = nav.step(t, x + dx, north_m=dy)
  engine = nav.engine
  if (direction is None or nav.distance_m is None or engine is None or engine.route is None or
      engine.route_geometry is None or engine.last_position is None):
    raise RuntimeError("Expected a usable route and GPS fix")
  segment = engine.route_geometry[0]
  if len(segment) != 2 or engine.step_idx != 0:
    raise ValueError("Projection study is limited to a single straight approach")
  line = local_meters(segment, segment[0])
  point = local_meters(engine.last_position, segment[0])
  length = float(line[1, 0])
  if length <= 0. or line[1, 1] != 0.:
    raise ValueError("Expected an eastbound segment")
  # The reference needs no navd segment search or progress calculation.
  projected = length - min(length, max(0., float(point[0])))
  # Original navd subtracted radial progress from the step length and
  # transmitted maneuverDistance as Float32. This comparator never drives navd.
  radial = float(np.float32(engine.route[0]["distance"] - np.linalg.norm(point)))
  return direction, nav.distance_m, projected, radial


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
      chosen, reported, projected, radial = estimates(nav, at, odometer, dx, dy)
    if chosen != loop.evidence.last or odometer >= obs.line:
      raise RuntimeError("Approach replay changed the route or selected a fix too late")
    row = {"case": case.name, "intended": direction, "plant": plant, "east_error_m": dx, "north_error_m": dy,
           "last_fix_s": at, "travel_m": odometer, "reported_m": reported, "projected_m": projected, "radial_m": radial}
    for method, distance in (("nav", reported), ("projection", projected), ("radial", radial)):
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


def historical(row: dict) -> dict:
  """Reconstruct the previous CSV schema without overwriting the published measurement."""
  old = {k: v for k, v in row.items() if not k.startswith("radial_")}
  old["reported_m"] = row["radial_m"]
  for field in ("error_m", "margin_m", "delayed_m"):
    old["nav_" + field] = row["radial_" + field]
  return old


def write(path: Path, rows: list[dict]) -> None:
  with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
      writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--historical-csv", type=Path, help="Reconstructed pre-1f17b71 radial results in the original schema")
  args = parser.parse_args()
  if args.historical_csv is not None and args.historical_csv.resolve() == args.csv.resolve():
    parser.error("Use distinct paths for current and historical output")
  trials = product((c for c in CASES if c.name in ("green", "red")), RADII, PLANTS)
  rows = [row for trial in trials for row in evaluate(*trial)]
  write(args.csv, rows)
  if args.historical_csv is not None:
    write(args.historical_csv, [historical(row) for row in rows])


if __name__ == "__main__":
  main()
