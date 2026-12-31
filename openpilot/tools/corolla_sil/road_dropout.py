"""Paired offline camera failure tests on short KITTI Tracking recordings.

The clean model stream is a reference for drift, not ground truth. Each
10 Hz input is repeated twice to exercise the 20 Hz recurrent interface.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import io
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.tools.corolla_sil import kitti_detect, kitti_labels, kitti_motion, kitti_moving
from openpilot.tools.corolla_sil.pedestrian_eval import verified
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.road_model import advance, pack, planes, session_for, warp

ONSETS = {15: (30, 110, 190, 270, 350), 19: (155, 350, 580, 750, 900)}
ARMS = ("clean", "black", "freeze", "no_wide", "reset")
PRIOR, FAULT, RECOVERY = 20, 5, 15  # original frames
LENGTH = PRIOR + FAULT + RECOVERY


def sample_health(current: np.ndarray, previous: np.ndarray | None) -> str:
  """Diagnostic only, on the source clock *before* intentional duplication."""
  if current.shape != (2, 6, 128, 256) or current.dtype != np.uint8:
    raise ValueError("Malformed source")
  if any(view[:4].min() == view[:4].max() for view in current):
    return "flat"
  if previous is not None and any(np.array_equal(a, b) for a, b in zip(current, previous, strict=True)):
    return "repeat"
  return "ok"


def altered(images: np.ndarray, i: int, arm: str) -> np.ndarray:
  """The freeze is the last pre-fault image, never the next or current clean one."""
  if arm not in ARMS or not 0 <= i < LENGTH:
    raise ValueError("Unknown input or time")
  if not PRIOR <= i < PRIOR + FAULT or arm == "clean":
    return images[i]
  if arm == "freeze":
    return images[PRIOR - 1]
  if arm == "reset":
    raise ValueError("The reset branch is evaluated only after the outage")
  result = images[i].copy()
  start = 1 if arm == "no_wide" else 0
  result[start:, :4] = 16
  result[start:, 4:] = 128
  return result


def observe(output) -> tuple[float, float, float]:
  lines, _, probs = output
  left, right = (float(np.interp(20., ModelConstants.X_IDXS, line)) for line in lines[1:3])
  return (left + right) * .5, right - left, float(min(probs[1:3]))


def compare(session, images: np.ndarray, key: int, onset: int, speed: float) -> list[dict]:
  if images.shape != (LENGTH, 2, 6, 128, 256) or images.dtype != np.uint8:
    raise ValueError("Incomplete clip")
  # All branches use the same pre-fault frames and model state.
  initial = None
  prior_flags = 0
  for i in range(PRIOR):
    prior_flags += int(sample_health(images[i], images[i - 1] if i else None) != "ok")
    for _ in range(2):
      _, initial = advance(session, images[i], initial)
  clean: dict[int, tuple[float, float, float]] = {}
  rows = []
  for arm in ARMS:
    reset = arm == "reset"
    state = None if reset else initial
    previous = None if reset else images[PRIOR - 1]
    for j in range(PRIOR + (FAULT if reset else 0), LENGTH):
      src = altered(images, j, arm)
      health = sample_health(src, previous)
      previous = src
      for sub in (0, 1):
        tick = (j - PRIOR) * 2 + sub
        output, state = advance(session, src, state)
        mid, width, prob = observe(output)
        if arm == "clean":
          clean[tick] = mid, width, prob
        ref, ref_width, ref_prob = clean[tick]
        rows.append({
          "seq": key, "onset": onset, "initial_kph": speed * 3.6, "prior_flagged": prior_flags,
          "arm": arm, "tick": tick, "source_frame": onset + tick // 2, "health": health,
          "center_m": mid, "width_m": width, "p_min": prob, "both": prob >= .5,
          "ref_both": ref_prob >= .5, "delta_m": mid - ref, "delta_width_m": width - ref_width,
          "drift": abs(mid - ref) >= .5,
        })
  return rows


def views(frames: dict[int, memoryview], indices, p2: np.ndarray):
  """No road-plane calibration on these recordings. Warp with camera intrinsics only."""
  matrices = [warp(p2, np.eye(4), "identity", v) for v in (0, 1)]
  for frame in indices:
    with Image.open(io.BytesIO(frames[frame]), formats=("PNG",)) as image:
      source = planes(np.asarray(image.convert("RGB")))
    yield np.stack([pack(source, m)[0] for m in matrices])


def sequences(directory: Path, parts: Path):
  motion = kitti_motion.load(directory, keys=ONSETS)
  with zipfile.ZipFile(io.BytesIO(verified(directory / "data_tracking_calib.zip", kitti_labels.CALIB_SHA))) as calib:
    for key in ONSETS:
      p2 = kitti_labels._projection(calib.read(f"training/calib/{key:04d}.txt").decode("ascii"))
      sample = kitti_moving.SAMPLES[key]
      frames = kitti_detect.images(verified(parts / f"{key:04d}.part", sample.digest), key, sample=sample)
      yield key, frames, p2, motion[key].speed
      del frames


def tasks(directory: Path, parts: Path):
  for key, frames, p2, speed in sequences(directory, parts):
    for onset in ONSETS[key]:
      indices = range(onset - PRIOR, onset + FAULT + RECOVERY)
      yield np.stack(list(views(frames, indices, p2))), key, onset, float(speed[onset])
    del frames


_session = None


def initialize(model: Path) -> None:
  global _session
  _session = session_for(model)


def run(inputs: tuple) -> list[dict]:
  if _session is None:
    raise RuntimeError("Missing ONNX session")
  return compare(_session, *inputs)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("model", type=Path)
  parser.add_argument("--parts", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=3)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == args.model.resolve():
    parser.error("Use a separate .csv output")
  rows = []
  with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(args.model,)) as pool:
    for batch in pool.map(run, tasks(args.directory, args.parts)):
      rows.extend(batch)
      print(batch[0]["seq"], batch[0]["onset"], len(batch), flush=True)
  write(args.csv, rows)


if __name__ == "__main__":
  main()
