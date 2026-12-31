"""Measure where an apparent improvement reverses in the synthetic release comparison."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import moving_trace, recovery_probe as probe, recovery_single
from openpilot.tools.corolla_sil.crowd_score import score
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.rebound import delta_budget, first


def cases(rows: list[dict]):
  """Post-hoc diagnostic. Include every regression plus the initial 38.50 m example on both plants."""
  for i in range(0, len(rows), 3):
    before, _, after = rows[i:i+3]
    if float(after["impact_kph"]) > float(before["impact_kph"]) or (
        before["kph"] == "54" and before["range_m"] == "38.5" and before["frame"] == "10"):
      yield before, after


def metrics(original, changed, end: float) -> dict:
  t = original.t
  a, b = original.cols, changed.cols
  if not np.array_equal(t, changed.t) or not np.array_equal(a["acc_sent"], b["acc_sent"]):
    raise ValueError("Misaligned clock or transmissions")
  mask = t <= end + 1e-10
  dv = b["v_true"] - a["v_true"]
  da = b["a_true"] - a["a_true"]
  neg, pos = delta_budget(t, dv, da, end)
  common = float(np.interp(end, t, dv)) * 3.6
  if not math.isclose(neg + pos, common, abs_tol=1e-8):
    raise ValueError("Unexplained velocity difference")
  row = {}
  for k in ("probe_cruise", "a_target", "pcm_cmd", "a_true", "v_true"):
    use = mask.copy()
    if k in ("probe_cruise", "a_target"):
      use &= np.arange(len(t)) % 5 == 0
    if k == "pcm_cmd":
      use &= a["acc_sent"] == 1.
    diff = b[k] - a[k]
    row[k+"_lower_s"] = first(use & (diff < -1e-6))
    row[k+"_higher_s"] = first(use & (diff > 1e-6))
  return {**row, "negative_kph": neg, "positive_kph": pos, "common_kph": common,
          "min_diff_kph": 3.6 * float(dv[mask].min()), "max_diff_kph": 3.6 * float(dv[mask].max())}


def run(before: dict, after: dict, base) -> dict:
  kph, plant, frame = int(before["kph"]), before["plant"], int(before["frame"])
  distance = float(before["range_m"])
  scene = recovery_single.scene_for(kph)
  z = float(base.cols["x"][10*frame]) + distance
  depths: list[tuple[float, ...]] = [()] * (scene.end+1)
  depths[frame] = (z,)
  plan = Virtual(tuple(depths), False, recheck=True)
  person = np.zeros((scene.end+1, 11))
  person[:, 0] = np.arange(scene.end+1)
  person[:, 1], person[:, 8] = 1, z
  key = {"kph": kph, "plant": plant, "frame": frame, "range_m": distance}
  traces, scores = [], []
  for duration, saved in ((0, before), (60, after)):
    _, result, _ = probe.trial(scene, plan, plant, duration)
    hit = score(person, result, -BUMPER)
    moving_trace.verify({**key, "duration_s": duration/20., "contact_s": hit["contact_s"], "impact_kph": hit["impact_kph"],
                         **probe.count(result, float(result.t[-1]))}, saved)
    traces.append(result)
    scores.append(hit)
  end = min(r["contact_s"] for r in scores)
  diff = scores[1]["impact_kph"] - scores[0]["impact_kph"]
  effects = metrics(traces[0], traces[1], end)
  return {**key, "impact_diff_kph": diff, "earlier_contact_s": end, **effects,
          "end_time_effect_kph": diff - effects["common_kph"]}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--previous", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == args.previous.resolve():
    parser.error("Use a separate CSV output")
  with args.previous.open(newline="") as f:
    rows = list(csv.DictReader(f))
  if len(rows) != 168:
    raise ValueError("Expected all three arms")
  baselines: dict = {}
  output = []
  for before, after in cases(rows):
    key = int(before["kph"]), before["plant"]
    if key not in baselines:
      baselines[key] = recovery_single.baseline(*key)
    output.append(run(before, after, baselines[key]))
  moving_trace.write(args.csv, output)


if __name__ == "__main__":
  main()
