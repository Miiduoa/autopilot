"""Same labeled person and capture, different detector pipelines. No controller or multi-detector fusion."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_other, edge_support, kitti_labels, kitti_motion, kitti_moving, kitti_regionlets
from openpilot.tools.corolla_sil import kitti_tracks, moving_eval, moving_projection, moving_trace

KEYS = (15, 16, 17, 19)
SOURCES = ("regionlets", "square", "faster")
GROUPS = ("present", "soon", "later", "outside", "short")
BUCKETS = ("below_half", "below_five", "moving")


def category(steps):
  """Indexed at a capture frame. A short unoccupied track is unknown."""
  if not -2 <= steps <= crossing_other.EXTENDED:
    raise ValueError("Invalid first-entry offset")
  if steps < 0:
    return "short" if steps == crossing_other.UNKNOWN else "outside"
  return ("present" if steps == 0 else "soon") if steps <= crossing_other.HORIZON else "later"


def bucket(speed):
  if not np.isfinite(speed) or speed < 0:
    raise ValueError("Expected a nonnegative speed")
  return BUCKETS[int(speed >= .5) + int(speed >= 5.)]


def summarize(seq, motion, observations, decision, points, first):
  # Match only after all anonymous decisions for this source have been fixed.
  owner = moving_eval.owners(seq, observations)
  original = decision.base.selected & (points[:, 4] <= 35.)
  current = decision.selected & (points[:, 4] <= 35.)
  if np.any(original & ~current):
    raise ValueError("Unexpected loss")
  states = {}
  unpaired = []
  for i in np.flatnonzero(current):
    frame = int(points[i, 0])
    if owner[i] < 0:
      unpaired.append((frame, bool(original[i])))
      continue
    key = frame, int(owner[i])
    if key in states:
      raise ValueError("Duplicate match")
    states[key] = 1 if original[i] else 2
  rows = Counter()
  for (frame, pid), value in states.items():
    rows[bucket(motion.speed[frame]), category(first[frame, pid]), value] += 1
  for frame, old in unpaired:
    rows[bucket(motion.speed[frame]), "unmatched", 1 if old else 2] += 1
  if sum(rows.values()) != int(current.sum()):
    raise ValueError("Unequal warning counts")
  return states, rows


def overlap(first, speed, states):
  """Tabulate by bit set. A label appearing in multiple systems is counted once."""
  if len(states) != len(SOURCES) or any(set(d) - first.keys() for d in states):
    raise ValueError("Unknown label or source")
  counts = Counter()
  for key, steps in first.items():
    values = [d.get(key, 0) for d in states]
    if any(k not in (0, 1, 2) for k in values):
      raise ValueError("Invalid detection state")
    base, extra = (sum(1 << i for i, k in enumerate(values) if k == value) for value in (1, 2))
    counts[bucket(speed[key[0]]), category(steps), base, extra] += 1
  return counts


def study(directory, cache, small_cache):
  data = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, keys=list(KEYS))
  archive = kitti_regionlets.load(directory)
  by_source, joint = [], []
  for key in KEYS:
    seq, motion = data[key], motions[key]
    first = {(int(r[0]), int(r[1])): int(s) for r, s in
             zip(seq.people, crossing_other.first_inside(seq, motion, crossing_other.EXTENDED), strict=True)}
    states = []
    for name in SOURCES:
      if name == "regionlets":
        obs = moving_eval.reference(seq, archive[key])
      elif key in kitti_tracks.FRAMES:
        obs = kitti_tracks.track(small_cache, key, name, "guarded")
      else:
        obs = kitti_moving.track(cache, key, name)
      points = moving_projection.points(seq.p2, obs)
      decision = edge_support.predict(points, motion, seq.p2)
      assigned, counts = summarize(seq, motion, obs, decision, points, first)
      states.append(assigned)
      for group in BUCKETS:
        for grade in (*GROUPS, "unmatched"):
          by_source.append({"seq": key, "source": name, "speed": group, "group": grade,
                            "base": counts[group, grade, 1], "added": counts[group, grade, 2]})
    for (group, grade, old, added), n in sorted(overlap(first, motion.speed, states).items()):
      joint.append({"seq": key, "speed": group, "group": grade, "prior_mask": old, "added_mask": added, "labels": n})
  return by_source, joint


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--small-cache", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  by_source, joint = study(args.directory, args.cache, args.small_cache)
  moving_trace.write(args.out / "edge_sources.csv", by_source)
  moving_trace.write(args.out / "edge_joint.csv", joint)


if __name__ == "__main__":
  main()
