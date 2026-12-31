"""Quantify the gap between synthetic cuboid visibility and existing RGB detections at recorded poses."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import focus_coverage, focus_new, focus_pair, focus_replay, kitti_detect, kitti_labels
from openpilot.tools.corolla_sil import kitti_motion, moving_eval, moving_trace, video_eval, view_camera
from openpilot.tools.corolla_sil.crossing_other import first_inside

GROUPS = ("all", "clear", "occluded", "unknown", "entry", "moving_entry")


def real(seq, raw):
  stream, obs = focus_pair.track(raw, seq.frames, seq.p2)
  owner = moving_eval.owners(seq, obs)
  return focus_coverage.matches(stream, owner, np.ones(len(owner), dtype=bool))


def matched(seq, frames, pixels):
  if len(frames) != seq.frames:
    raise ValueError("Incomplete camera history")
  indices = np.searchsorted(seq.people[:, 0], np.arange(seq.frames+1))
  hits = np.zeros(len(seq.people), dtype=bool)
  count = 0
  for i, sample in enumerate(frames):
    b = sample.boxes
    keep = b[b[:, 3]-b[:, 1] >= pixels]
    area = slice(indices[i], indices[i+1])
    count += len(keep)
    hits[area] = video_eval.associate(keep, np.ones(len(keep)), np.arange(1, len(keep)+1), seq.people[area, 2:6]) > 0
  return hits, count-int(hits.sum())


def groups(seq, motion):
  inside = first_inside(seq, motion, 32) >= 0
  code = seq.people[:, 10]
  return (np.ones(len(code), dtype=bool), code == 0., (code == 1.) | (code == 2.), code == 3., inside,
          inside & (motion.speed[seq.people[:, 0].astype(int)] >= 5.))


def evaluate(key, seq, motion, rgb, images):
  masks = groups(seq, motion)
  real_hits = np.array([(int(t), int(p)) in rgb for t, p in seq.people[:, :2]], dtype=bool)
  if real_hits.sum() != len(rgb):
    raise ValueError("Unknown frame or identity")
  rows = []
  for pixels in (64, 40):
    synth, unmatched = matched(seq, images, pixels)
    for name, mask in zip(GROUPS, masks, strict=True):
      rows.append({"seq": key, "pixels": pixels, "group": name, "labels": int(mask.sum()),
                   "rgb": int((real_hits & mask).sum()), "projection": int((synth & mask).sum()),
                   "both": int((real_hits & synth & mask).sum()), "rgb_only": int((real_hits & ~synth & mask).sum()),
                   "projection_only": int((~real_hits & synth & mask).sum()), "neither": int((~real_hits & ~synth & mask).sum()),
                   "unmatched_projected": unmatched if name == "all" else None})
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  for name in ("cache", "small-cache", "focus", "extra", "out"):
    parser.add_argument("--"+name, type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  data = kitti_labels.load(args.directory)
  motions = kitti_motion.load(args.directory, keys=focus_coverage.KEYS)
  rows = []
  for key in focus_coverage.KEYS:
    seq = data[key]
    sample = kitti_detect.SAMPLES[key] if key in (16, 17) else view_camera.SAMPLES[key]
    if key in focus_new.SAMPLES:
      a, b = focus_replay.streams(key, args.extra, args.extra)
    else:
      a, b = focus_replay.streams(key, args.small_cache if key in (16, 17) else args.cache, args.focus)
    rgb = real(seq, a) | real(seq, b)
    camera = view_camera.Camera(seq.p2, sample.width, sample.height)
    images = [camera.observe(frame, np.eye(4), 40) for frame in view_camera.frames(args.directory, key, seq)]
    rows.extend(evaluate(key, seq, motions[key], rgb, images))
    print(key, len(images), len(rgb), flush=True)
  moving_trace.write(args.out/"view_overlap.csv", rows)


if __name__ == "__main__":
  main()
