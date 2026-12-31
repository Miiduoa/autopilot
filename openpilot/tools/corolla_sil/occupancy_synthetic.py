"""Continuous crossing-time sensitivity for the synthetic passed-line experiment.

Every branch runs on an empty straight road. Each subsequent score introduces
exactly one pedestrian, freezes the empty-road trajectory and ends on first
touch. Only pedestrian entries from 0 to 6 s count toward interval lengths.
"""
import argparse
import csv
from dataclasses import dataclass
from itertools import pairwise
import math
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_replay, bound_synthetic as bs, crossing_replay, moving_replay, moving_trace
from openpilot.tools.corolla_sil.crowd_score import score
from openpilot.tools.corolla_sil.moving_gate import BUMPER

PRIOR = Path(__file__).resolve().parents[3] / "docs/altis/research/bound_synthetic.csv"
SPEEDS = (.5, .95, 1., 1.5, 2.5, 4.)  # m/s, including the transition from clipped to full intervals
END = bs.rc.END / 10.


@dataclass(frozen=True)
class Passage:
  front: float  # first longitudinal overlap of the two rectangles
  rear: float   # last longitudinal overlap

  def __post_init__(self):
    if not 0. <= self.front < self.rear <= END:
      raise ValueError("Expected a complete passage within the replay")

  def window(self, speed: float) -> tuple[float, float]:
    """Lateral overlap lasts 2.40/speed seconds from entry. Touch at either endpoint counts."""
    if not math.isfinite(speed) or speed <= 0.:
      raise ValueError("Expected positive finite lateral speed")
    return self.front - 2.4 / speed, self.rear


def passage(result) -> Passage:
  front = result.cols["x"] + BUMPER
  if result.t.shape != (601,) or not np.allclose(result.t, np.arange(601) / 100., atol=1e-10, rtol=0.):
    raise ValueError("Expected the full six-second 100 Hz replay")
  low, high = bs.overlap(result.t, front)  # the previous 1.50 m/s case also checks monotone traversal
  return Passage(low + 2.4 / 1.5, high)


def durations(ref: Passage, restored: Passage, speed: float) -> dict:
  """Lengths in seconds of sets of entry times, not contact durations or probabilities."""
  a, b = ref.window(speed)
  c, d = restored.window(speed)
  start, other = max(0., a), max(0., c)
  common = max(0., min(b, d) - max(start, other))
  return {"lateral_mps": speed, "lateral_duration_s": 2.4 / speed,
          "ref_front_s": ref.front, "ref_rear_s": b, "ref_raw_start_s": a, "ref_start_s": start, "ref_width_s": b - start,
          "restore_front_s": restored.front, "restore_rear_s": d, "restore_raw_start_s": c, "restore_start_s": other,
          "restore_width_s": d - other, "both_s": common, "removed_s": b - start - common,
          "added_s": d - other - common, "net_s": (d - other) - (b - start)}


def check(result, span: Passage, speed: float, entry: float, sign: int) -> None:
  """Compare the analytic first touch with the independent swept-rectangle scorer in both directions."""
  low, high = span.window(speed)
  person = bs.rc.standing(bs.NEAR)
  person[:, 6] = sign * (1.2 + speed * (entry - person[:, 0] / 10.))
  measured = score(person, result, -BUMPER)
  if not low <= entry <= high:
    if measured["contact"]:
      raise ValueError("Unexpected first contact outside the analytic interval")
    return
  when = max(entry, span.front)
  kind = "corner" if entry in (low, span.front, high) else "front" if entry < span.front else "side"
  if (measured["contact_type"] != kind or abs(measured["contact_s"] - when) > 1e-9 or
      abs(measured["impact_kph"] - 3.6 * np.interp(when, result.t, result.cols["v_true"])) > 1e-8):
    raise ValueError("First touch disagrees with analytic time, geometry or speed")


def paired(before, after, speed: float) -> dict:
  a, b = passage(before), passage(after)
  edges = {0., END, a.front, b.front, *a.window(speed), *b.window(speed)}
  # Include raw, possibly negative entries solely to test the unclipped limits.
  # Every geometry boundary, 100 microseconds to either side and one interior
  # point per partition are checked against both arms of the comparison.
  boundaries = sorted(edges)
  probes = {t + delta for t in edges for delta in (-.0001, 0., .0001)}
  probes.update((left + right) / 2. for left, right in pairwise(boundaries))
  for entry in sorted(probes):
    for sign in (-1, 1):
      check(before, a, speed, entry, sign)
      check(after, b, speed, entry, sign)
  return {**durations(a, b, speed), "entry_probes": len(probes), "oracle_checks": len(probes) * 4}


def run(plant: str, saved: list[dict]) -> list[dict]:
  """Two runs per plant. Only the original and restored expanded histories are compared."""
  poses = np.repeat(np.eye(4)[None], bs.rc.END + 1, axis=0)
  empty = np.empty((0, 11))
  scene = moving_replay.Window(-1, 0, bs.rc.END, 10., poses, empty, empty)
  trial = crossing_replay.Trial(scene, plant, bs.plan(None), bs.plan("passed"), {}, {})
  ref = moving_replay.execute(scene, trial.new, plant)
  restored = bound_replay.compare(trial, ref, "restore")
  for policy, metrics, result, changes in (("reference", ref[0], ref[1], []), ("restore", restored[0], restored[1], restored[4])):
    if metrics["contact"] or metrics["end_s"] != END:
      raise ValueError("Expected a full empty-world replay")
    prior, = [r for r in saved if (r["plant"], r["case"], r["policy"]) == (plant, "passed", policy)]
    moving_trace.verify({**bs.worlds(result), "changed_ticks": len(changes), "empty_decel": metrics["peak_decel"],
                         "waiting_ticks": metrics["waiting_ticks"], "empty_x_m": float(result.cols["x"][-1])}, prior)
  return [{"plant": plant, **paired(ref[1], restored[1], speed)} for speed in SPEEDS]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == PRIOR.resolve():
    parser.error("Expected separate CSV output")
  with PRIOR.open(newline="") as stream:
    saved = list(csv.DictReader(stream))
  moving_trace.write(args.csv, [row for plant in ("nominal", "slow") for row in run(plant, saved)])


if __name__ == "__main__":
  main()
