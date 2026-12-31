"""Diagnose the gap between first matched delivery and a projected lateral crossing.

Deduplicate retrospective sensitivity cases by clip, source and person.
No label-based estimate goes to a forecast used by a simulated controller.
"""
import argparse
from collections import defaultdict
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_forecast as cf
from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_moving, kitti_regionlets, moving_eval, moving_trace
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_gate import swept_observations
from openpilot.tools.corolla_sil.moving_projection import apply, points, track_velocity


def groups(previous: list[dict]) -> dict:
  selected = defaultdict(list)
  for r in previous:
    if (r["receipt_outcome"], r["swept_outcome"]) == ("0", "S"):
      key = int(r["seq"]), int(r["start"]), int(r["end"]), int(r["person"]), r["source"]
      selected[key].append(r)
  return selected


def summarize(key, rows, seq, motion, obs) -> tuple[dict, list[dict]]:
  k, start, end, person, source = key
  captures = points(seq.p2, obs)
  frames, tracks = captures[:, :2].astype(int).T
  pred = cf.forecast(captures, motion, start)
  indices = swept_observations(captures, motion, start, end)[1]
  if not np.array_equal(indices, np.flatnonzero(pred.original & (frames + LAG <= end))):
    raise ValueError("Original prediction mismatch")
  owner = moving_eval.owners(seq, obs)
  matched = np.flatnonzero((owner == person) & (frames >= start) & (frames + LAG <= end))
  first = int(frames[matched[0]])
  ordinary = int(frames[matched[pred.original[matched]][0]])
  proposed = int(frames[matched[pred.proposed[matched]][0]])
  for r in rows:
    shift = LAG + int(r["method"].split("_")[-1])
    moving_trace.verify({"capture_s": (first-start)/10., "receipt_s": (first-start+shift)/10.,
                         "swept_s": (ordinary-start+shift)/10., "candidate_s": (ordinary-start+shift)/10.}, r)

  # Score against a separate calculation using label positions and identities,
  # preserving pre-window track history and using only past samples at each frame.
  gt = seq.people[seq.people[:, 1] == person]
  truth = gt[:, [0, 1, 6, 7, 8]].copy()
  truth[:, 1] += 1
  bench = cf.forecast(truth, motion, start)
  gps = cf.forecast(truth, replace(motion, integrated=motion.gps), start)
  lookup = {int(t): j for j, t in enumerate(truth[:, 0])}

  def reference_time(mask):
    hits = truth[mask & (truth[:, 0] + LAG <= end), 0]
    return int(hits[0]) if len(hits) else None

  v = track_velocity(frames, tracks, apply(motion.integrated[frames], captures[:, 2:]))
  vx = v @ np.linalg.inv(motion.integrated[start])[0, :3]
  history = list(cf.histories(frames, tracks))
  pairs = {int(frames[i]): int(i) for i in matched}
  count = dropped = longest = gaps = switches = 0
  prev = None
  detail = []
  prefix = {"seq": k, "start": start, "source": source, "person": person}
  for frame in range(first, ordinary+1):
    t = lookup[frame]
    i = pairs.get(frame)
    record = {**prefix, "frame": frame, "occlusion": int(gt[t, 10]), "matched": i is not None,
              "reference_vx": float(bench.vx[t])}
    fields = dict.fromkeys(("track", "count", "foreign", "unmatched", "x_m", "x_error_m", "z_error_m",
                            "vx_raw", "vx", "slope", "original", "proposed"))
    if i is None:
      dropped += 1
      gaps += int(dropped == 1)
      longest = max(longest, dropped)
    else:
      count += 1
      dropped = 0
      switches += int(prev is not None and prev != tracks[i])
      prev = int(tracks[i])
      ids = owner[list(history[i])]
      fields.update(track=prev, count=len(ids), foreign=int(((ids >= 0) & (ids != person)).sum()), unmatched=int((ids < 0).sum()),
                    x_m=float(pred.x[i]), x_error_m=float(pred.x[i]-bench.x[t]), z_error_m=float(pred.z[i]-bench.z[t]),
                    vx_raw=float(vx[i]), vx=float(pred.vx[i]), slope=float(pred.slope[i]),
                    original=bool(pred.original[i]), proposed=bool(pred.proposed[i]))
    detail.append({**record, **fields})
  summary = {**prefix, "runs": len({r["run"] for r in rows}), "integrated": sum(r["pose"] == "integrated" for r in rows),
             "gps": sum(r["pose"] == "gps" for r in rows), "first": first, "original": ordinary, "proposed": proposed,
             "reference": reference_time(bench.original), "reference_gps": reference_time(gps.original),
             "reference_extended": reference_time(bench.proposed), "matched": count, "missing": len(detail)-count,
             "gap_runs": gaps, "longest": longest, "track_changes": switches}
  return summary, detail


def run(directory: Path, cache: Path, previous: Path) -> tuple[list[dict], list[dict]]:
  with previous.open(newline="") as f:
    selected = groups(list(csv.DictReader(f)))
  if len(selected) != 6 or sum(map(len, selected.values())) != 32:
    raise ValueError("Incomplete timing audit")
  data = kitti_labels.load(directory)
  motion = kitti_motion.load(directory)
  raw = kitti_regionlets.load(directory)
  observations = {}
  summaries, details = [], []
  for key, rows in sorted(selected.items()):
    k, _, _, _, name = key
    if (k, name) not in observations:
      observations[k, name] = moving_eval.reference(data[k], raw[k]) if name == "regionlets" else kitti_moving.track(cache, k, name)
    report, trace = summarize(key, rows, data[k], motion[k], observations[k, name])
    summaries.append(report)
    details.extend(trace)
  return summaries, details


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--previous", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  outputs = [args.out / ("crossing_" + name + ".csv") for name in ("delay", "frames")]
  if args.previous.resolve() in {f.resolve() for f in outputs}:
    parser.error("Expected separate CSV outputs")
  args.out.mkdir(parents=True, exist_ok=True)
  for path, rows in zip(outputs, run(args.directory, args.cache, args.previous), strict=True):
    moving_trace.write(path, rows)


if __name__ == "__main__":
  main()
