"""Offline KITTI Tracking spatial contrast checks on a single source frame at a time.

The two model views come from one camera. Counts are locations in a resampled
view, not independent sensors or proof of an obstruction. No history is used.
"""
import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import road_dropout as rd
from openpilot.tools.corolla_sil import road_health as rh
from openpilot.tools.corolla_sil.road_eval import write

OCCLUSIONS = ("black", "patch", "wide_top", "aligned32", "shifted32", "stripe16", "gray3", "gray6", "veil")
CONTROLS = ("low_light", "overexpose", "low_texture")
ARMS = OCCLUSIONS + CONTROLS
LIMIT = 8


def inspect(current: np.ndarray) -> dict:
  """Either view can flag. Compare complete 32 and 64 px squares with a common 32 px stride."""
  # Use only the existing whole-view spatial branch. Do not supply a previous frame.
  span = rh.inspect(current, None)["min_span"]
  # Packed luma consists of four interleaved parity planes, each half resolution.
  # All four planes and a 16x16 sample region make one aligned 32x32 pixel tile.
  y = current[:, :4].reshape(2, 4, 8, 16, 16, 16)
  lo, hi = y.min(axis=(1, 3, 5)), y.max(axis=(1, 3, 5))
  small = np.count_nonzero(hi - lo <= LIMIT, axis=(1, 2))
  # Require the *joint* span to qualify, even if neighboring squares are individually flat.
  windows = np.lib.stride_tricks.sliding_window_view
  top = windows(hi, (2, 2), axis=(1, 2)).max(axis=(-1, -2))
  bottom = windows(lo, (2, 2), axis=(1, 2)).min(axis=(-1, -2))
  large = np.count_nonzero(top - bottom <= LIMIT, axis=(1, 2))
  return {"min_span": span, "narrow32": int(small[0]), "wide32": int(small[1]),
          "narrow64": int(large[0]), "wide64": int(large[1]),
          "whole": span <= LIMIT, "tile32": bool(small.any()), "tile64": bool(large.any())}


def inject(source: np.ndarray, arm: str, rng: np.random.Generator) -> np.ndarray:
  """Intervene on packed model inputs. The three non-obstruction controls affect luma only."""
  if arm not in ARMS:
    raise ValueError("Unknown intervention")
  image = source.copy()
  if arm in CONTROLS:
    y = image[:, :4, 64:] if arm == "low_texture" else image[:, :4]
    value = y.astype(np.int16)
    if arm == "low_light":
      y[:] = 16 + (value - 16) // 8
    elif arm == "overexpose":
      y[:] = np.minimum(value + 110, 235)
    else:
      y[:] = 128 + (value - 128) // 16
    return image

  # Coordinates below are in 2x2 packed samples of the 512x256 model views.
  if arm == "black":
    area = image
  elif arm == "wide_top":
    area = image[1:, :, :32, :]
  elif arm in ("aligned32", "shifted32"):
    shift = 8 if arm == "shifted32" else 0
    area = image[:1, :, 64 + shift:80 + shift, 128 + shift:144 + shift]
  elif arm == "stripe16":
    area = image[:1, :, :, 124:132]
  elif arm in ("gray3", "gray6"):
    area = image[:1, :, 53:101, 91:155]  # 128x96 pixels, origin (182, 106)
  else:
    area = image[:1, :, 64:, :]  # identical extent to road_health.patch
  if arm == "veil":
    # 7/8 neutral gray overlay, preserving some original contrast.
    area[:] = 128 + (area.astype(np.int16) - 128) // 8
  else:
    area[:, 4:] = 128
    y = area[:, :4]
    if arm in ("gray3", "gray6"):
      amplitude = 3 if arm == "gray3" else 6
      y[:] = 128 + rng.integers(-amplitude, amplitude + 1, size=y.shape, dtype=np.int16)
    else:
      y[:] = 16
  return image


def evaluate(key: int, stream, count: int, onsets: tuple[int, ...]) -> list[dict]:
  """Pair every intervention with the clean source and its first unmodified recovery frame."""
  if any(t < 0 or t + rd.FAULT >= count for t in onsets) or any(b - a <= rd.FAULT for a, b in pairwise(onsets)):
    raise ValueError("Invalid windows")
  windows = {t + j: (t, j) for t in onsets for j in range(rd.FAULT + 1)}
  rows = []
  for frame, image in zip(range(count), stream, strict=True):
    meta = {"seq": key, "frame": frame}
    rows.append({**meta, "arm": "clean", "onset": "", "step": "", **inspect(image)})
    if frame not in windows:
      continue
    start, step = windows[frame]
    for arm in ARMS:
      src = image if step == rd.FAULT else inject(image, arm, np.random.default_rng([key, frame]))
      rows.append({**meta, "arm": arm, "onset": start, "step": step, **inspect(src)})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--parts", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected a .csv output")
  rows = []
  for key, frames, p2, speed in rd.sequences(args.directory, args.parts):
    stream = rd.views(frames, range(len(speed)), p2)
    rows.extend(evaluate(key, stream, len(speed), rd.ONSETS[key]))
    del frames
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, rows)
  print(len(rows), "source-frame checks")


if __name__ == "__main__":
  main()
