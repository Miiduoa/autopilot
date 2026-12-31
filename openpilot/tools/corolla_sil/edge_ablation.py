"""Isolate the first added warning in KITTI 0019, frames 155-225. Offline only."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_other, crossing_replay, edge_support, factor_replay, kitti_labels
from openpilot.tools.corolla_sil import kitti_motion, kitti_moving, moving_eval, moving_projection, moving_replay, moving_trace
from openpilot.tools.corolla_sil.moving_gate import Virtual
from openpilot.tools.corolla_sil.recovery_single import check_prefix

START, END = 155, 225
MODES = ("prior", "first_only", "others", "all")


def split(frames, base, full):
  """Factor the added warnings into the very first one and all later ones."""
  if not (frames.shape == base.shape == full.shape and frames.ndim == 1) or np.any(base & ~full):
    raise ValueError("Invalid nested decisions")
  added = np.flatnonzero(full & ~base & (frames >= START) & (frames <= END-max(factor_replay.DELAYS)))
  if len(added) < 2:
    raise ValueError("Expected multiple new reports")
  earliest = added[frames[added] == frames[added].min()]
  if len(earliest) != 1:
    raise ValueError("Ambiguous first addition")
  index = int(earliest[0])
  only, others = base.copy(), full.copy()
  only[index], others[index] = True, False
  return index, (base, only, others, full)


def run(directory, cache):
  seq = kitti_labels.load(directory)[19]
  motion = kitti_motion.load(directory, keys=[19])[19]
  obs = kitti_moving.track(cache, 19, "square")
  cloud = moving_projection.points(seq.p2, obs)
  check = edge_support.predict(cloud, motion, seq.p2, START)
  pred = check.base.reference
  index, masks = split(cloud[:, 0], check.base.selected, check.selected)
  frame, uid = map(int, cloud[index, :2])
  scene = moving_replay.window(19, START, END, seq.people, motion)
  rows = []
  for i, plant in enumerate(("nominal", "slow")):
    for j, delay in enumerate(factor_replay.DELAYS):
      tick = frame-START+delay
      logs = {}
      for mode, mask in zip(MODES, masks, strict=True):
        schedule = factor_replay.deliver(cloud[:, 0], mask, pred.z, START, END, delay)
        plan = Virtual(schedule, False, stopped_hold=12, recheck=True)
        trial = crossing_replay.Trial(scene, plant, plan, plan, {}, {})
        metrics, result, decisions = crossing_replay.execute(trial, plan)
        logs[mode] = result
        if mode != "prior":
          check_prefix(result, logs["prior"], tick/10.)
        row = {"run": 90+3*i+j, "plant": plant, "delay_s": delay/10., "mode": mode, "frame": frame, "track": uid,
               "x_m": pred.x[index], "depth_m": pred.z[index], "vx": pred.vx[index], "slope": pred.slope[index],
               "taller": check.taller[index], "shorter": check.shorter[index],
               "receipt_s": tick/10., "target_m": decisions[2*tick].line, "boxes": sum(map(len, schedule))}
        fields = ("wait_s", "stop_s", "peak_decel", "contact_s", "impact_kph", "gap_m", "gps_contact_s",
                  "gps_impact_kph", "gps_gap_m", "gps_nearest_id")
        rows.append({**row, **{k: metrics[k] for k in fields}})
        print(row["run"], mode, metrics["gps_impact_kph"], flush=True)
  # Match images to people for diagnosis only, after all replays.
  person = int(moving_eval.owners(seq, obs)[index])
  entry = crossing_other.first_inside(seq, motion, crossing_other.EXTENDED)
  steps, = entry[(seq.people[:, 0] == frame) & (seq.people[:, 1] == person)]
  return [{**r, "person": person, "entry_steps": int(steps)} for r in rows]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected CSV")
  moving_trace.write(args.csv, run(args.directory, args.cache))


if __name__ == "__main__":
  main()
