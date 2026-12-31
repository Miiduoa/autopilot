"""Re-score the fixed 192 delayed-report windows after a desktop cruise recovery intervention.

Keep the prior recheck option on for both arms. The comparison has no
access to the scored persons. Verify every previous metric before writing.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_pedestrian, moving_recheck, moving_trace, recheck_response
from openpilot.tools.corolla_sil import recovery_probe as probe
from openpilot.tools.corolla_sil.moving_gate import Virtual
from openpilot.tools.corolla_sil.moving_replay import Window
from openpilot.tools.corolla_sil.recovery_single import check_prefix

DURATION = 60


def evaluated(scene: Window, plan: Virtual, plant: str, duration: int) -> tuple[dict, dict]:
  metrics, result, decisions = probe.trial(scene, plan, plant, duration)
  extra = moving_recheck.audit(plan, result.cols["x"], decisions, metrics["end_s"])
  details = probe.count(result, metrics["end_s"])
  full = probe.count(result, float(result.t[-1]))
  gps = recheck_response.separation(scene.gps_gt, result, metrics["gps_contact"])
  fields = {
    **details, "all_reductions": full["changed_ticks"], "first_full_s": full["first_reduction_s"],
    **recheck_response.deceleration(result, metrics["end_s"]),
    **recheck_response.separation(scene.gt, result, metrics["contact"]),
    **{"gps_" + k: v for k, v in gps.items()},
  }
  return {**metrics, **extra}, {"fields": fields, "result": result}


def paired(scene: Window, plan: Virtual, plant: str, saved: dict) -> tuple[dict, dict]:
  metrics, new = evaluated(scene, plan, plant, DURATION)
  # If the proposal never changed a cruise candidate (even after first
  # contact), all outputs must reproduce the old run exactly. Otherwise
  # do an independent full original replay and check the common prefix.
  again = bool(new["fields"]["all_reductions"])
  old: dict
  if again:
    previous, old = evaluated(scene, plan, plant, 0)
    check_prefix(new["result"], old["result"], new["fields"]["first_full_s"])
  else:
    previous = metrics
    old = {"fields": {**new["fields"], "probe_ticks": 0}, "result": new["result"]}
  moving_trace.verify(previous, saved)
  same_speed = np.array_equal(new["result"].cols["v_true"], old["result"].cols["v_true"])
  key = {k: saved[k] for k in ("run", "source", "method", "hold")}
  common = {**key, "separate_baseline": again, "same_speed_trace": same_speed}
  return ({**common, "duration_s": 0, **previous, **old["fields"]},
          {**common, "duration_s": DURATION//20, **metrics, **new["fields"]})


def tasks(directory: Path, cache: Path, reports: Path):
  with (reports / "moving_recheck.csv").open(newline="") as f:
    baseline = list(csv.DictReader(f))
  if len(baseline) != 192:
    raise ValueError("Incomplete delayed replay report")
  cases = camera_pedestrian.cases(directory, cache, reports / "moving_selection.csv")
  for i, ((scene, plan, plant, names), saved) in enumerate(zip(cases, baseline, strict=True)):
    source, method, hold = names[0]
    moving_trace.verify({"run": i, "source": source, "method": method, "hold": hold,
                         "seq": scene.key, "start": scene.start, "end": scene.end, "plant": plant}, saved)
    yield scene, replace(plan, recheck=True), plant, saved


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() in {(args.reports / f).resolve() for f in ("moving_recheck.csv", "moving_selection.csv")}:
    parser.error("Expected separate CSV output")
  work = list(tasks(args.directory, args.cache, args.reports))
  with ProcessPoolExecutor(args.jobs) as pool:
    results = []
    for pair in pool.map(paired, *zip(*work, strict=True)):
      results.extend(pair)
      print(len(results)//2, pair[1]["separate_baseline"], pair[1]["changed_ticks"], flush=True)
  moving_trace.write(args.csv, results)


if __name__ == "__main__":
  main()
