"""Offline CPU inference and anonymous tracking for full KITTI sequences 0015 and 0019.

Use a separate directory from the sparse image samples. In particular, the two
0019 byte ranges share their first byte and filenames but differ in length and SHA.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil.kitti_detect import Sample, cached, extract
from openpilot.tools.corolla_sil.kitti_tracks import FPS, SOURCES, track_detections
from openpilot.tools.corolla_sil.video_tracker import Tracker

SAMPLES = {
  15: Sample(666932857, 955201718, "739ad8b912aea3a27bb03e64b3da70d320399261307248baf60dfea0e759a3d6", 1224, 370, tuple(range(376))),
  19: Sample(1090491298, 1955047094, "4b67441736ae48a9dfc3df6fbe9117f0b095244118cb33a738f6dcbe7fd35cc3", 1238, 374, tuple(range(1059))),
}


def track(cache: Path, key: int, source: str, method: str = "guarded") -> list[np.ndarray]:
  """One [track_id, x0, y0, x1, y1, score] array per frame. No labels or poses required."""
  if key not in SAMPLES or source not in SOURCES:
    raise ValueError("Expected complete KITTI 0015 or 0019 and a supported source")
  sample = SAMPLES[key]
  tracker = Tracker(method, FPS)
  return track_detections(tracker, cached(cache, key, source, sample=sample), len(sample.frames))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("weights", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  modes = parser.add_mutually_exclusive_group(required=True)
  modes.add_argument("--square", action="store_true", help="five overlapping square windows with SSDLite")
  modes.add_argument("--faster", action="store_true", help="full-image Faster R-CNN MobileNetV3")
  parser.add_argument("--jobs", type=int, default=1)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  source = "square" if args.square else "faster"
  # Check both destinations before scheduling any writes to avoid replacing the sparse 0019 cache.
  for key, sample in SAMPLES.items():
    if (args.out / f"{key:04d}-{source}.npz").exists():
      cached(args.out, key, source, sample=sample)
  with ProcessPoolExecutor(args.jobs) as pool:
    jobs = [pool.submit(extract, key, sample=sample, directory=args.directory, weights=args.weights,
                        out=args.out, square=args.square, faster=args.faster) for key, sample in SAMPLES.items()]
    for job in jobs:
      print(job.result(), flush=True)


if __name__ == "__main__":
  main()
