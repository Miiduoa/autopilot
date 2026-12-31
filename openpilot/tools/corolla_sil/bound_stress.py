"""Re-run the 17 additional warning windows and check competing stop lines in the same simulated vehicles."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

from openpilot.tools.corolla_sil import bound_replay, bound_selection, camera_pedestrian, crossing_replay, crossing_stress
from openpilot.tools.corolla_sil import moving_trace
from openpilot.tools.corolla_sil.recovery_single import check_prefix


def run(case: crossing_stress.Stress, previous: list[dict]) -> list[dict]:
  original, scene, plans, cache = crossing_stress.evaluate(case)
  for row, prior in zip(original, previous, strict=True):
    moving_trace.verify(row, prior)
  old = plans["original"]
  metrics, baseline, _ = cache[old]
  rows = []
  for mode in ("confirmed", "extended"):
    new = plans[mode]
    inputs = crossing_replay.Trial(scene, case.plant, old, new, {}, {})
    for policy in bound_selection.POLICIES:
      info, result, _, pairs, changed = bound_replay.compare(inputs, cache[new], policy)
      camera_pedestrian.startup(result.cols["can_valid"], result.cols["enabled"])
      check_prefix(result, baseline, (crossing_stress.WARM + crossing_stress.LAG) / 10.)
      end = min(info["end_s"], metrics["end_s"])
      before = [i for i in changed if i/20. <= end + 1e-10]
      restored = sum(pairs[i][1].line is None for i in before)
      rows.append({"seq": case.scene.key, "start": case.scene.start, "plant": case.plant, "negative": case.negative,
                   "mode": mode, "policy": policy, "first_s": None if not changed else changed[0]/20., "restored": restored,
                   "nearer": len(before) - restored, "contact_id": info["contact_id"], "gps_contact": info["gps_contact"],
                   "stop_s": info["stop_s"], "wait_s": info["wait_s"], "restarts": info["restarts"],
                   **crossing_stress.speed_metrics(baseline, result, end)})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--previous", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == args.previous.resolve():
    parser.error("Expected a separate CSV output")
  with args.previous.open(newline="") as f:
    previous = list(csv.DictReader(f))
  _, work = crossing_stress.trials(args.directory)
  if len(previous) != len(work)*4 or len(work) != 34:
    raise ValueError("Incomplete stress comparison")
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = []
    for trial in pool.map(run, work, [previous[i:i+4] for i in range(0, len(previous), 4)]):
      rows.extend(trial)
      print(len(rows)//4, trial[0]["seq"], trial[0]["start"], flush=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
