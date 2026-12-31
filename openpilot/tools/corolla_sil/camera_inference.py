"""Compare pinned ONNX predictions under stereo latency. Clean runs are not ground truth."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_stereo, road_dropout as rd
from openpilot.tools.corolla_sil.road_eval import write

ARMS = ("clean", "delay3", "wide3", "both3", "patch")
AFTER = 5


def source(images: np.ndarray, j: int, arm: str) -> np.ndarray:
  """Local frame j, with faults injected in the 5 source frames following warm-up."""
  if arm not in ARMS or not 0 <= j < len(images):
    raise ValueError("Unexpected input")
  active = rd.PRIOR <= j < rd.PRIOR + rd.FAULT
  main = j - 3 if active and arm in ("delay3", "both3") else j
  wide = j - 3 if active and arm in ("wide3", "both3") else j
  views = np.stack((images[main, 0], images[wide, 2]))
  if active and arm == "patch":
    views[0, :4, 64:] = 16
    views[0, 4:, 64:] = 128
  return views


def replay(session, images: np.ndarray, seq: int, onset: int) -> list[dict]:
  if images.shape != (rd.PRIOR + rd.FAULT + AFTER, *camera_stereo.SHAPE) or images.dtype != np.uint8:
    raise ValueError("Incomplete clip")
  initial = None
  for j in range(rd.PRIOR):
    pair = source(images, j, "clean")
    for _ in range(2):
      _, initial = rd.advance(session, pair, initial)
  ref = {}
  rows = []
  for arm in ARMS:
    state = initial
    for step in range(rd.FAULT + AFTER):
      pair = source(images, step + rd.PRIOR, arm)
      for sub in (0, 1):
        output, state = rd.advance(session, pair, state)
        mid, width, p = rd.observe(output)
        tick = 2 * step + sub
        if arm == "clean":
          ref[tick] = mid, p
        other, other_p = ref[tick]
        rows.append({"seq": seq, "onset": onset, "arm": arm, "tick": tick, "frame": onset + step,
                     "center_m": mid, "width_m": width, "p_min": p, "both": p >= .5, "ref_both": other_p >= .5,
                     "delta_m": mid - other, "drift": abs(mid - other) >= .5})
  return rows


def tasks(directory: Path):
  for key, starts in rd.ONSETS.items():
    images = camera_stereo.load(directory, key)
    for start in starts:
      yield images[start - rd.PRIOR:start + rd.FAULT + AFTER], key, start
    del images


def run(item: tuple) -> list[dict]:
  if rd._session is None:
    raise RuntimeError("Missing ONNX session")
  return replay(rd._session, *item)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("model", type=Path)
  parser.add_argument("--jobs", type=int, default=3)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.jobs < 1 or args.csv.suffix != ".csv" or args.csv.resolve() == args.model.resolve():
    parser.error("Expected positive workers and a separate CSV output")
  rows = []
  with ProcessPoolExecutor(args.jobs, initializer=rd.initialize, initargs=(args.model,)) as pool:
    for batch in pool.map(run, tasks(args.directory)):
      rows.extend(batch)
      print(batch[0]["seq"], batch[0]["onset"], len(batch), flush=True)
  write(args.csv, rows)


if __name__ == "__main__":
  main()
