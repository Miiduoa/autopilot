"""Offline rear-gap sensitivity for the empty-road recheck_control runs.

The follower starts at the simulated Corolla's speed and copies its delayed
true speed, limited by acceleration and braking. No gap feedback, sensor error,
steering, or intervention in the SIL. The choices below are stress cases, not
fitted drivers or recommendations. The two smallest gaps are extreme tailgating.
Each distinct alert run is paired with its own plant/speed no-alert control.
"""
import argparse
import csv
from itertools import pairwise, product
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import recheck_control as rc
from openpilot.tools.corolla_sil.moving_trace import verify
from openpilot.tools.corolla_sil.road_eval import write

REFERENCE = Path(__file__).resolve().parents[3] / "docs/altis/research/recheck_control.csv"
DT = .01
REACTIONS = (.5, 1.5)  # s
BRAKES = (.75, 2.5)  # m/s², gentle speed matching vs a stronger response
ACCEL = 1.5  # m/s²
EPS = 1e-12  # m


def follow(lead: np.ndarray, reaction_s: float, brake: float) -> np.ndarray:
  """100 Hz delayed speed follower. Prehistory holds the initial speed.

  At each tick i the target for the *end* of the interval is lead[i+1-delay].
  Thus an uncapped ramp starting at t=0 starts on the follower at reaction_s.
  Delay is at least one sample, so this uses nothing beyond the current tick.
  """
  if (lead.ndim != 1 or not len(lead) or not np.isfinite(lead).all() or (lead < 0.).any() or
      not math.isfinite(brake) or brake <= 0. or not math.isfinite(reaction_s)):
    raise ValueError("Expected nonnegative speeds and a positive brake limit")
  delay = round(reaction_s / DT)
  if delay < 1 or abs(delay * DT - reaction_s) > 1e-10:
    raise ValueError("Reaction must be a positive whole number of ticks")
  rear = np.empty(len(lead))
  rear[0] = lead[0]
  for i in range(1, len(lead)):
    target = lead[max(0, i - delay)]
    rear[i] = min(rear[i - 1] + ACCEL * DT, max(rear[i - 1] - brake * DT, target))
  return rear


def measure(lead: np.ndarray, rear: np.ndarray, gap_m: float) -> dict:
  """Minimum bumper gap through first touch. Speeds vary linearly within a tick.

  The initial gap already excludes vehicle lengths. Relative travel is the
  integral of lead speed minus follower speed, as in the SIL trapezoid rule.
  A contact truncates this arm at zero gap, without simulating the collision.
  """
  if (lead.ndim != 1 or not len(lead) or rear.shape != lead.shape or not math.isfinite(gap_m) or gap_m <= 0. or
      not np.isfinite(lead).all() or not np.isfinite(rear).all() or (lead < 0.).any() or (rear < 0.).any()):
    raise ValueError("Expected paired, nonnegative speed records and a positive bumper gap")
  relative = lead.astype(float) - rear
  best, time, gap = gap_m, 0., gap_m
  hit = closing = None
  for i, (v0, v1) in enumerate(pairwise(relative)):
    a = (v1 - v0) / DT
    end = gap + (v0 + v1) * (.5 * DT)
    if v0 < 0. < v1:
      t = -v0 / a
      low = gap + .5 * v0 * t
    else:
      t, low = DT, end  # start already checked
    if low <= EPS:
      # First root of gap + v0*t + a*t²/2 on this interval. Use the
      # extremum itself at a numerical tangency and avoid cancellation.
      if low < -EPS:
        speed = math.sqrt(max(0., v0 * v0 - 2. * a * gap))
        t = 2. * gap / (speed - v0) if v0 < 0. else -(speed + v0) / a
      best, time = 0., float(i * DT + t)
      hit, closing = time, 3.6 * max(0., float(-v0 - a * t))
      break
    if low < best:
      best, time = float(low), float(i * DT + t)
    gap = end
  return {"min_gap_m": best, "loss_m": gap_m - best, "min_s": time,
          "contact": hit is not None, "contact_s": hit, "closing_kph": closing}


def repeat(kph: int, plant: str, saved: list[dict]) -> tuple[list[dict], dict[str, np.ndarray]]:
  """Observe the unrounded speed at the scoring boundary of the original single-worker run."""
  speeds: dict[str, np.ndarray] = {}
  original = rc.metrics

  def capture(trace: rc.Trace, baseline: rc.Trace, z: float) -> dict:
    if trace.run not in speeds:
      v = trace.result.cols["v_true"]
      t = np.arange(10 * rc.END + 1) * DT
      if (not np.array_equal(trace.result.t, t) or v[0] != kph / 3.6 or
          not np.allclose(np.diff(trace.result.cols["x"]), (v[:-1] + v[1:]) * (.5 * DT), rtol=0., atol=1e-12)):
        raise ValueError("Unexpected SIL timing, initial speed or distance integration")
      speeds[trace.run] = v.copy()
    return original(trace, baseline, z)

  # rc.run normally discards the traces. Only wrap its post-processing callback.
  with patch.object(rc, "metrics", capture):
    rows = rc.run(kph, plant)
  for row, reference in zip(rows, saved, strict=True):
    if row.keys() != reference.keys():
      raise ValueError("Missing control fields")
    verify(row, reference)
  return rows, speeds


def pairs(rows: list[dict], speeds: dict[str, np.ndarray]) -> list[dict]:
  """Each run is counted once per setting, even when receipt and recheck agree."""
  alerts = {r["run"]: r for r in rows if r["active_ticks"]}
  baseline, = {r["run"] for r in rows if r["method"] == "none"}
  if set(speeds) != set(alerts) | {baseline} or baseline in alerts:
    raise ValueError("Expected a single no-alert control and distinct alert runs")
  control = speeds[baseline]
  out = []
  for delay, brake in product(REACTIONS, BRAKES):
    followers = {run: follow(v, delay, brake) for run, v in speeds.items()}
    for gap in (.5, 1., 5., 1.5 * float(control[0])):
      ref = measure(control, followers[baseline], gap)
      for run, row in alerts.items():
        actual = measure(speeds[run], followers[run], gap)
        out.append({
          "run": run, "ref_run": baseline, "plant": row["plant"], "initial_kph": row["initial_kph"],
          "range_m": row["range_m"], "first_s": row["first_s"], "active_ticks": row["active_ticks"],
          "reaction_s": delay, "brake_limit": brake, "accel_limit": ACCEL, "initial_gap_m": gap,
          **actual, **{"ref_" + k: v for k, v in ref.items()}, "extra_loss_m": actual["loss_m"] - ref["loss_m"],
        })
  return out


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", required=True, type=Path)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == REFERENCE.resolve():
    parser.error("Expected a separate CSV output")
  with REFERENCE.open(newline="") as f:
    saved = list(csv.DictReader(f))
  result = []
  n = len(rc.RANGES) * len(rc.METHODS)
  tasks = list(product(rc.SPEEDS, rc.replay.PLANTS))
  if len(saved) != n * len(tasks):
    raise ValueError("Incomplete control matrix")
  for i, (kph, plant) in enumerate(tasks):
    rows, speeds = repeat(kph, plant, saved[n * i:n * (i + 1)])
    print(kph, plant, len(speeds), "runs verified against", len(rows), "control rows", flush=True)
    result.extend(pairs(rows, speeds))
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, result)


if __name__ == "__main__":
  main()
