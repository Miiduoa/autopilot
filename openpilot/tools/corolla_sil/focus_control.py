"""No pedestrian reports in the same desktop simulator. Offline controls for deceleration audits."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_replay, focus_drift, focus_replay, kitti_labels, kitti_motion, moving_replay, moving_trace
from openpilot.tools.corolla_sil.moving_gate import Virtual

WINDOWS = moving_replay.WINDOWS + focus_replay.CONTROLS


def reference(scene, plant):
  plan = Virtual(((),)*(scene.end-scene.start+1), False, stopped_hold=12, recheck=True)
  trial = crossing_replay.Trial(scene, plant, plan, plan, {}, {})
  metrics, result, log = crossing_replay.execute(trial, plan)
  if metrics["wait_s"] is not None or any(d.candidates or d.line is not None for d in log):
    raise ValueError("Unexpected report in empty stream")
  fields = ("seq", "start", "end", "plant", "initial_kph", "peak_decel", "stop_s", "contact_s", "contact_id", "impact_kph",
            "gap_m", "nearest_s", "nearest_id", "contact_mask", "gps_contact_s", "gps_impact_kph",
            "gps_gap_m", "gps_nearest_s", "gps_nearest_id", "gps_contact_mask")
  delta = focus_drift.displacement(scene, result)
  end = min(v for v in (metrics["end_s"], metrics["gps_contact_s"]) if v is not None)
  keep = result.t <= end+1e-10
  return {**{k: metrics[k] for k in fields}, "observations": len(scene.gt), "common_end_s": end,
          "min_kph": float(3.6*np.min(result.cols["v_true"][keep])), "max_kph": float(3.6*np.max(result.cols["v_true"][keep])),
          "max_abs_m": float(np.max(np.abs(delta[keep[::10]]))), "prefix_2m_s": focus_drift.prefix(delta, 2.)/10.}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  labels = kitti_labels.load(args.directory)
  motions = kitti_motion.load(args.directory, keys=sorted({k for k, _, _ in WINDOWS}))
  rows = []
  for key, start, end in WINDOWS:
    scene = moving_replay.window(key, start, end, labels[key].people, motions[key])
    for plant in ("nominal", "slow"):
      rows.append(reference(scene, plant))
      print(key, start, plant, rows[-1]["gap_m"], rows[-1]["gps_gap_m"], flush=True)
  moving_trace.write(args.out/"focus_control.csv", rows)


if __name__ == "__main__":
  main()
