"""Factorial removal of additional anonymous tracks in a recorded rear-end counterexample. Offline only."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_other, edge_rear, focus_drift, focus_pair, focus_replay, kitti_labels, kitti_motion
from openpilot.tools.corolla_sil import moving_eval, moving_replay, moving_trace

KEY, START, END, DELAY = 13, 279, 339, 5


def partition(b, mask):
  inside = mask & (b.frames >= START) & (b.frames+DELAY <= END)
  tracks = np.unique(b.tracks[inside])
  if len(tracks) != 4:
    raise ValueError("Expected four supplemental track IDs")
  bits = np.zeros(len(inside), dtype=int)
  for j, track in enumerate(tracks):
    bits[inside & (b.tracks == track)] = 1 << j
  return bits


def prepare(directory, extra):
  seq = kitti_labels.load(directory)[KEY]
  motion = kitti_motion.load(directory, keys=[KEY])[KEY]
  scene = moving_replay.window(KEY, START, END, seq.people, motion)
  wide, center = focus_replay.streams(KEY, extra, extra)
  a, _ = focus_pair.track(wide, seq.frames, seq.p2)
  b, obs = focus_pair.track(center, seq.frames, seq.p2)
  flags = focus_pair.select(a, b, motion, seq.p2, START)
  bits = partition(b, flags.new)
  plans = []
  for mask in range(16):
    selection = replace(flags, focus=(bits & mask) != 0)
    plans.append(focus_pair.schedules(a, b, selection, START, END, DELAY)["extra"])
  standard = focus_pair.schedules(a, b, flags, START, END, DELAY)
  if plans[0] != standard["prior"] or plans[-1] != standard["extra"] or plans[-1] != standard["confirmed"]:
    raise ValueError("Partition missed a report")
  # Assign real identities and entry times only after all schedules are fixed.
  owners = moving_eval.owners(seq, obs)
  entry = {(int(t), int(p)): dt for (t, p), dt in zip(seq.people[:, :2], crossing_other.first_inside(seq, motion, 32), strict=True)}
  packets = []
  for i in np.flatnonzero(bits):
    t, p = int(b.frames[i]), int(owners[i])
    packets.append({"frame": t, "receipt_s": (t+DELAY-START)/10., "bit": int(bits[i]), "track": int(b.tracks[i]),
                    "score": float(b.score[i]), "depth_m": float(flags.focus_z[i]), "owner": p, "entry": entry.get((t, p))})
  return scene, plans, packets


def run(scene, plans, plant):
  rows = []
  for mask, plan in enumerate(plans):
    case = focus_replay.Case(f"c13_279_{plant}_5", plant, DELAY, scene, {"prior": plan}, None)
    _, (metrics, result, _) = focus_replay.simulation(case, "prior", None)
    if metrics["contact"] or metrics["gps_contact"] or result.t[-1] != 6.:
      raise ValueError("Cannot compare full rear observations after a pedestrian contact")
    speed = result.cols["v_true"]
    delta = focus_drift.displacement(scene, result)
    row = {"run": case.name, "mask": mask, "added": sum(map(len, plan))-sum(map(len, plans[0])),
           **{k: metrics[k] for k in ("wait_s", "decel_s", "peak_decel", "gap_m", "gps_gap_m", "stop_s", "restarts", "terminal_stop")},
           "min_kph": float(speed.min()*3.6), "end_kph": float(speed[-1]*3.6),
           "prefix_2m_s": focus_drift.prefix(delta, 2.)/10., "max_abs_m": float(np.max(np.abs(delta)))}
    for delay in (1., 1.5, 2.):
      rear = edge_rear.score(speed, delay, 2.5)
      row.update({f"d{int(10*delay)}_"+k: v for k, v in rear.items()})
    rows.append(row)
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--extra", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  scene, plans, packets = prepare(args.directory, args.extra)
  rows = []
  for plant in ("nominal", "slow"):
    rows.extend(run(scene, plans, plant))
    print(plant, len(rows), flush=True)
  moving_trace.write(args.out/"focus_packets.csv", packets)
  moving_trace.write(args.out/"focus_rear.csv", rows)


if __name__ == "__main__":
  main()
