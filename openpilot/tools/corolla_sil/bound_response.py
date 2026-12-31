"""When does restoring an expired-by-replacement target affect the virtual car?

Measure command and body responses in the three retrospective lost-line cases.
Matching to labeled pedestrians is neither needed nor used for selection.
"""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_owners, bound_replay, camera_pedestrian, moving_trace


def changes(first, second, start: int, end: float) -> dict:
  """Return first changes on a common 100 Hz clock, cut at the earlier contact by either reconstruction."""
  if not np.array_equal(first.t, second.t) or not 0 <= start < len(first.t) or not first.t[start] <= end <= first.t[-1] + 1e-9:
    raise ValueError("Expected a common interval after the first intervention")
  info = {}
  for k in ("a_target", "accel_cmd", "pcm_cmd", "a_true", "v_true"):
    a, b = first.cols[k], second.cols[k]
    if not (np.isfinite(a).all() and np.isfinite(b).all() and a.shape == b.shape == first.t.shape):
      raise ValueError("Incomplete response trace")
    diff = np.abs(a - b) > 1e-6
    if np.any(diff[:start]):
      raise ValueError("Response preceded intervention")
    changed = np.flatnonzero(diff & (first.t <= end + 1e-10))
    tick = int(changed[0]) if len(changed) else None
    if k == "pcm_cmd" and tick is not None and not (first.cols["acc_sent"][tick] and second.cols["acc_sent"][tick]):
      raise ValueError("Changed command without ACC reception")
    info[k+"_s"] = None if tick is None else tick / 100.
    info[k+"_before"] = None if tick is None else float(a[tick])
    info[k+"_after"] = None if tick is None else float(b[tick])
    info[k+"_ticks"] = len(changed)
  return info


def run(case: bound_replay.Case):
  ref = bound_replay.reference(case)
  before, first, log = ref
  after, second, decisions, pairs, changed = bound_replay.compare(case.trial, ref, "restore")
  camera_pedestrian.startup(second.cols["can_valid"], second.cols["enabled"])
  end = min(x for m in (before, after) for x in (m["end_s"], m["gps_contact_s"]) if x is not None)
  acted = [i for i in changed if i/20. <= end + 1e-10]
  if not acted or any(pairs[i][1].line is not None for i in acted):
    raise ValueError("Expected a missing forward bound")
  tick = acted[0]
  return {"run": case.saved["run"], "mode": case.mode, "plant": case.trial.plant, "first_s": tick/20.,
          "end_s": end, "restored_ticks": len(acted), "model_before": log[tick].acceleration,
          "model_after": decisions[tick].acceleration, **changes(first, second, tick*5, end),
          "impact_kph": after["impact_kph"], "gps_impact_kph": after["gps_impact_kph"]}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, default=bound_owners.REPORTS)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() in {(args.reports / name).resolve() for name in bound_owners.FILES.values()}:
    parser.error("Expected a new CSV")
  rows = []
  for inputs in bound_owners.affected_scenes(args.directory, args.cache, args.reports):
    trial, _ = bound_owners.build_trial(*inputs)
    rows.append(run(bound_replay.Case(inputs[-1], trial, trial.saved)))
    print(rows[-1]["run"], rows[-1]["mode"], flush=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
