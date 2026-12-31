"""PC-only right-turn stop-target sensitivity, with scripted observations.

Change the synthetic forecast while waiting. Keep the observation boundary,
navigation, signal memory, speed planner, virtual CAN and plant unchanged.
Score the same motion against either a red first phase or an empty green
approach. Hypothetical cross traffic affects neither motion nor observations.
"""
import argparse
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import PARAM
from openpilot.tools.corolla_sil import junction, junction_conflicts as conflicts
from openpilot.tools.corolla_sil.junction_nav import JunctionNav
from openpilot.tools.corolla_sil.signals import Observation
from openpilot.tools.corolla_sil.sim import Result, isolated_params

LIGHTS: dict[str, tuple[tuple[float, Observation], ...]] = {
  "red": junction.OBSERVATIONS["red_then_green"],
  "late3": ((0., "green"), (3., "red"), (10., "green")),
  "late4": ((0., "green"), (4., "red"), (10., "green")),
  "green": junction.OBSERVATIONS["clear_green"],
}
BIASES = {"red": (-4, 0, 4), "late3": (-4, 0, 4), "green": (0,), "late4": (4,)}
HORIZON = 18.  # include a sample at this instant
FOLLOW = 22.
BUFFER = 4.


def target(x: float, line: float) -> float:
  """Retain the braking branch until the observed line, even if the shifted target was passed."""
  # forecast() subtracts its original 3 m stop offset and floors the remaining
  # braking distance at 0.5 m. Keep the target ahead inside that saturated zone.
  return min(line, max(line - BUFFER, x + .5))


class Earlier(junction.JunctionLoop):
  def _forecast(self, t: float, v: float, a: float, waiting: bool) -> tuple[float, bool]:
    if not waiting:
      return super()._forecast(t, v, a, waiting)
    x = self.car.plant.x
    return junction.forecast(x, v, a, target(x, self.obs.line), True, self.evidence.last)


def replay(obs: junction.Inputs, plant: str, earlier: bool, *, horizon: float = HORIZON) -> tuple[junction.JunctionLoop, Result]:
  if not earlier:
    return junction.replay(obs, plant, "pace", duration=horizon + .01)
  with isolated_params(), JunctionNav(obs.route, junction.TURN) as nav:
    Params().put_bool(PARAM, True, block=True)
    loop = Earlier(obs, plant, "pace", nav)
    loop.sc.duration = horizon + .01
    result = loop.run()
  junction.validate_replay(loop, result)
  return loop, result


def hits(t, x, v, actor):
  """Indices of separate crossing hypotheses with contact. Do not sum people across hypotheses."""
  stats = conflicts.encounter(t, x, v, actor)
  span = conflicts.interval(t, x, actor)
  selected = {i for i, c in enumerate(conflicts.CENTERS) if span is not None and
              max(span[0], c - actor.half_time) <= min(span[1], c + actor.half_time) + 1e-10}
  if len(selected) != stats["contacts"]:
    raise ValueError("Inconsistent crossing count")
  return stats, selected


def score(loop, result: Result, baseline: Result) -> dict:
  t, x, v = result.t, result.cols["x"], result.cols["v_true"]
  if not np.array_equal(t, baseline.t) or not np.isclose(t[-1], HORIZON):
    raise ValueError("Incomplete or mismatched clocks")
  red = t <= conflicts.RED_END
  if max(a.bounds[1] for a in conflicts.ACTORS) + loop.CP.steerActuatorDelay * v[red].max() >= junction.TURN:
    raise ValueError("A conflict could involve a rotating vehicle")
  cross, kph = junction.at_station(t, x, v, junction.LINE)
  stopped = np.flatnonzero(red & (v == 0.) & (x < junction.TURN))
  stop = int(stopped[0]) if stopped.size else None
  restart = np.flatnonzero((v > 0.) & (t > t[stop])) if stop is not None else np.array([])
  prior = baseline.cols
  shared = (x < junction.LINE) & (prior["x"] < junction.LINE)
  before = (x < junction.LINE) & (v > .3)
  row = {
    "crossing_s": cross, "crossing_kph": kph, "before_green": cross is not None and cross < conflicts.RED_END,
    "stop_s": float(t[stop]) if stop is not None else None, "stop_gap_m": float(junction.LINE - x[stop]) if stop is not None else None,
    "restart_s": float(t[restart[0]]) if restart.size else None,
    "peak_decel": float((-result.cols["a_true"][before]).max(initial=0.)),
    "speed_loss_kph": 3.6 * float((prior["v_true"] - v)[shared].max(initial=0.)),
    "speed_gain_kph": 3.6 * float((v - prior["v_true"])[shared].max(initial=0.)),
    "identical_motion": all(np.array_equal(prior[k], result.cols[k]) for k in ("x", "v_true", "a_true")),
  }
  for actor in conflicts.ACTORS:
    current, active = hits(t[red], x[red], v[red], actor)
    _, old = hits(t[red], prior["x"][red], prior["v_true"][red], actor)
    values = {"hits": len(active), "added": len(active - old), "removed": len(old - active),
              "stopped": current["stationary_contacts"], "max_kph": current["max_ego_kph"]}
    row.update({f"{actor.name}_{k}": val for k, val in values.items()})
  return row


def pairs():
  for name, biases in BIASES.items():
    for bias, plant in product(biases, junction.PLANTS):
      obs = junction.Inputs("right", "right", LIGHTS[name], (0, 0), junction.LINE + bias)
      loop, reference = replay(obs, plant, False)
      identity = {"observation": name, "bias_m": bias, "plant": plant}
      yield {**identity, "margin_m": 0, **score(loop, reference, reference)}
      earlier, result = replay(obs, plant, True)
      yield {**identity, "margin_m": BUFFER, **score(earlier, result, reference)}


def formatted(row: dict) -> dict:
  return {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}


def follow_up(path: Path):
  """Extend pairs with any censored crossing. Recompute every saved short-window metric."""
  with path.open(newline="") as stream:
    saved = list(csv.DictReader(stream))
  keys = ("observation", "bias_m", "plant", "margin_m")
  prior = {tuple(r[k] for k in keys): r for r in saved}
  expected = {(name, str(b), p, str(m)) for name, biases in BIASES.items()
              for b, p, m in product(biases, junction.PLANTS, (0, BUFFER))}
  if len(prior) != len(saved) or set(prior) != expected:
    raise ValueError("Expected the complete paired study")
  cases = sorted({key[:3] for key, r in prior.items() if not r["crossing_s"]})
  if not cases:
    raise ValueError("No censored crossings to extend")
  for name, bias, plant in cases:
    obs = junction.Inputs("right", "right", LIGHTS[name], (0, 0), junction.LINE + int(bias))
    baseline = None
    for distance in (0, BUFFER):
      loop, result = replay(obs, plant, bool(distance), horizon=FOLLOW)
      n = round(HORIZON * 100) + 1
      short = replace(result, t=result.t[:n], cols={k: v[:n] for k, v in result.cols.items()}, sources=result.sources[:n])
      if baseline is None:
        baseline = short
      summary = formatted(score(loop, short, baseline))
      previous = prior[name, bias, plant, str(distance)]
      if any(previous[k] != ("" if v is None else str(v)) for k, v in summary.items()):
        raise ValueError("Extended trajectory disagrees with the original window")
      x, v = result.cols["x"], result.cols["v_true"]
      cross, speed = junction.at_station(result.t, x, v, junction.LINE)
      yield {**{k: previous[k] for k in keys}, "horizon_s": FOLLOW, "gap_at_18_m": float(junction.LINE - x[n-1]),
             "kph_at_18": 3.6 * float(v[n-1]), "crossing_s": cross, "crossing_kph": speed}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--follow", type=Path, help="Extend censored pairs from the original CSV")
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or (args.follow is not None and args.csv.resolve() == args.follow.resolve()):
    parser.error("Expected separate CSV output")
  rows = pairs() if args.follow is None else follow_up(args.follow)
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  with args.csv.open("w", newline="") as f:
    writer = None
    for i, row in enumerate(rows, 1):
      if writer is None:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
      writer.writerow(formatted(row))
      f.flush()
      print(i, row["observation"], row["bias_m"], row["plant"], row["margin_m"], row["crossing_s"], flush=True)


if __name__ == "__main__":
  main()
