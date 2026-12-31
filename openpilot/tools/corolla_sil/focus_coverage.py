"""Compare fixed-scale image detectors against the same labeled person at capture time."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_other, edge_sources, focus_image, focus_new, focus_pair, focus_replay
from openpilot.tools.corolla_sil import kitti_detect, kitti_labels, kitti_motion, moving_eval, moving_trace

KEYS = (4, 13, 14, 15, 16, 17, 19)
METHODS = ("prior", "extra", "confirmed")


def matches(stream, people, mask):
  selected = np.flatnonzero(mask & (people >= 0))
  keys = {(int(stream.frames[i]), int(people[i])) for i in selected}
  if len(keys) != len(selected):
    raise ValueError("Repeated within-source assignment")
  return keys


def summarize(key, seq, motion, wide, center):
  a, obs_a = focus_pair.track(wide, seq.frames, seq.p2)
  b, obs_b = focus_pair.track(center, seq.frames, seq.p2)
  flags = focus_pair.select(a, b, motion, seq.p2)
  # Matching and future entries are used only after the warnings have been fixed.
  x, y = moving_eval.owners(seq, obs_a), moving_eval.owners(seq, obs_b)
  label = {(int(t), int(pid)): (edge_sources.bucket(motion.speed[int(t)]), edge_sources.category(step))
           for (t, pid), step in zip(seq.people[:, :2], crossing_other.first_inside(seq, motion, 32), strict=True)}
  original = flags.prior & (flags.primary_z <= 35.)
  old = matches(a, x, original)
  observed = matches(a, x, np.ones(len(x), dtype=bool))
  new_observed = matches(b, y, np.ones(len(y), dtype=bool)) - observed
  prefix = {"seq": key, "frames": seq.frames, "labels": len(label), "raw_square": len(wide), "raw_focus": len(center),
            "tracked_square": len(x), "tracked_focus": len(y), "observed": len(observed), "new_observed": len(new_observed)}
  counts = []
  groups = []
  for name, add in zip(METHODS, (np.zeros(len(y), dtype=bool), flags.new, flags.confirmed), strict=True):
    included = add & (flags.focus_z <= 35.)
    new = matches(b, y, included)
    both = new | old
    if not both <= label.keys():
      raise ValueError("Incorrectly associated person")
    alerted = np.union1d(a.frames[original], b.frames[included])
    unknown = int((original & (x < 0)).sum() + (included & (y < 0)).sum())
    offered = int(original.sum()+included.sum())
    if len(both)+len(new & old)+unknown != offered:
      raise ValueError("Warning count mismatch")
    inside = {frame for (frame, _), (_, status) in label.items() if status in ("present", "soon", "later")}
    frame_hits = {f for f, p in both if label[f, p][1] in ("present", "soon", "later")}
    totals = Counter(label.values())
    hits = Counter(label[k] for k in both)
    coverage = Counter(label[k] for k in observed)
    supplement = Counter(label[k] for k in new_observed)
    counts.append({**prefix, "mode": name, "warnings": offered, "unmatched": unknown, "repeat": len(new & old),
                   "warned_frames": len(alerted), "positive_frames": len(inside), "hit_frames": len(frame_hits),
                   "other_frames": len(set(alerted)-inside),
                   **{g: sum(hits[s, g] for s in edge_sources.BUCKETS) for g in edge_sources.GROUPS}})
    for s in edge_sources.BUCKETS:
      for g in edge_sources.GROUPS:
        groups.append({"seq": key, "mode": name, "speed": s, "entry": g, "labels": totals[s, g],
                       "tracked_square": coverage[s, g], "extra_tracked": supplement[s, g], "warned": hits[s, g]})
  return counts, groups


def sparse_check(small, focus, extra):
  """Check both proposals on every overlapping frame, including order and confidence."""
  sample = focus_image.SAMPLES[13]
  a, b = focus_replay.streams(13, extra, extra)
  for partial, full in ((focus_image.cached(focus, 13), b), (kitti_detect.cached(small, 13, "square"), a)):
    np.testing.assert_array_equal(full[np.isin(full[:, 0], sample.frames)], partial)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--small-cache", type=Path, required=True)
  parser.add_argument("--focus", type=Path, required=True)
  parser.add_argument("--extra", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  sparse_check(args.small_cache, args.focus, args.extra)
  data = kitti_labels.load(args.directory)
  motions = kitti_motion.load(args.directory, keys=KEYS)
  rows, groups = [], []
  for k in KEYS:
    if k in focus_new.SAMPLES:
      wide, center = focus_replay.streams(k, args.extra, args.extra)
    else:
      wide, center = focus_replay.streams(k, args.small_cache if k in (16, 17) else args.cache, args.focus)
    summary, counts = summarize(k, data[k], motions[k], wide, center)
    rows.extend(summary)
    groups.extend(counts)
    print(k, summary[0]["observed"], summary[0]["new_observed"], flush=True)
  moving_trace.write(args.out/"focus_coverage.csv", rows)
  moving_trace.write(args.out/"focus_groups.csv", groups)


if __name__ == "__main__":
  main()
