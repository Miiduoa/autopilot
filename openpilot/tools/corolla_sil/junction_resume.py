"""A red observation before the perceived line may still be relevant after passing it.

Offline, scripted right-turn study. The vehicle has no knowledge of the three
physical line hypotheses, actual light phase or hypothetical crossing actors.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import PARAM
from openpilot.tools.corolla_sil import junction, junction_margin as margin, moving_trace
from openpilot.tools.corolla_sil.junction_conflicts import ACTORS, RED_END
from openpilot.tools.corolla_sil.junction_nav import JunctionNav
from openpilot.tools.corolla_sil.recovery_single import check_prefix
from openpilot.tools.corolla_sil.sim import isolated_params

OBSERVED = 32.
STATIONS = (32., 34., 36.)
OBSERVATIONS: dict[str, tuple[tuple[float, junction.Observation], ...]] = {
  "late3": margin.LIGHTS["late3"],
  "lost": ((0., "green"), (3., "red"), (7., "unknown")),
  "late4": margin.LIGHTS["late4"],
  "late5": ((0., "green"), (5., "red"), (10., "green")),
  "green": margin.LIGHTS["green"],
}


class ContinueRed(junction.JunctionLoop):
  """Only continue a pre-existing red. Freeze the path as in the comparison."""
  def __init__(self, obs, plant, policy, nav):
    super().__init__(obs, plant, policy, nav)
    self.extra: list[float] = []
    self.release: float | None = None

  def _forecast(self, t: float, v: float, a: float, waiting: bool) -> tuple[float, bool]:
    x = self.car.plant.x
    if x >= self.obs.line and self.evidence.signal.red:
      if self.evidence.signal.update(t, self.obs.light(t)):
        self.extra.append(t)
        # Preserve the same saturated, synthetic stop forecast just past the
        # perceived line. Never supply a physical line or a moving actor.
        return junction.forecast(x, v, a, x + .5, True, self.evidence.last)
      self.release = t
    return super()._forecast(t, v, a, waiting)


def replay(obs, plant):
  with isolated_params(), JunctionNav(obs.route, junction.TURN) as nav:
    Params().put_bool(PARAM, True, block=True)
    loop = ContinueRed(obs, plant, "pace", nav)
    loop.sc.duration = margin.HORIZON+.01
    result = loop.run()
  junction.validate_replay(loop, result)
  return loop, result


def score(result, baseline, station):
  """Only the scoring pass uses physical geometry, including opposing traffic."""
  t, x, v = result.t, result.cols["x"], result.cols["v_true"]
  if station not in STATIONS or not np.array_equal(t, baseline.t) or not np.isclose(t[-1], margin.HORIZON):
    raise ValueError("Unexpected physical line or horizon")
  cross, speed = junction.at_station(t, x, v, station)
  stop = next((i for i in np.flatnonzero((v == 0.) & (t < RED_END))), None)
  start = None if stop is None else next((i for i in np.flatnonzero((v > 0.) & (t > t[stop]))), None)
  stats = {"line_m": station, "crossing_s": cross, "crossing_kph": speed, "before_green": cross is not None and cross < RED_END,
           "stop_s": None if stop is None else float(t[stop]), "stop_gap_m": None if stop is None else float(station-x[stop]),
           "restart_s": None if start is None else float(t[start]), "gap_at_end_m": float(station-x[-1]),
           "speed_at_end_kph": float(v[-1]*3.6)}
  use = t <= RED_END
  prior = baseline.cols
  for item in ACTORS:
    actor = replace(item, station=station + (item.station - junction.LINE))
    if actor.bounds[1] >= junction.TURN:
      raise ValueError("Crossing geometry requires a turning model")
    current, active = margin.hits(t[use], x[use], v[use], actor)
    _, old = margin.hits(t[use], prior["x"][use], prior["v_true"][use], actor)
    stats.update({actor.name+"_"+k: n for k, n in {"hits": len(active), "stopped": current["stationary_contacts"],
                  "added": len(active-old), "removed": len(old-active), "max_kph": current["max_ego_kph"]}.items()})
  return stats


def pair(args):
  case, plant = args
  obs = junction.Inputs("right", "right", OBSERVATIONS[case], (0, 0), OBSERVED)
  original, base = margin.replay(obs, plant, False)
  changed, result = replay(obs, plant)
  first = changed.extra[0] if changed.extra else None
  check_prefix(result, base, first)
  if original.fixes != changed.fixes or original.waits != changed.waits:
    raise ValueError("Pre-line evidence changed")
  observed, _ = junction.at_station(base.t, base.cols["x"], base.cols["v_true"], OBSERVED)
  if first is not None and (observed is None or first < observed-1e-10 or first-observed > .05+1e-10):
    raise ValueError("Hold did not start at the observation boundary")
  rows = []
  for method, trace in (("pace", base), ("continue", result)):
    for station in STATIONS:
      info = score(trace, base, station)
      if station == junction.LINE:
        overlap = margin.score(changed if method == "continue" else original, trace, base)
        if any(info[k] != overlap[k] for k in info.keys() & overlap.keys()):
          raise ValueError("Nominal scoring differs from the earlier protocol")
      rows.append({"observation": case, "plant": plant, "method": method, "observed_crossing_s": observed,
                   "continued_from_s": first if method == "continue" else None,
                   "released_s": changed.release if method == "continue" else None, **info})
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 4), default=1)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected CSV output")
  rows = []
  with ProcessPoolExecutor(args.jobs) as pool:
    for group in pool.map(pair, product(OBSERVATIONS, junction.PLANTS)):
      rows.extend(group)
      print(len(rows), group[0]["observation"], group[0]["plant"], flush=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
