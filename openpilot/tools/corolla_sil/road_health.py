"""Offline camera integrity screens on unmodified and fault-injected KITTI Tracking inputs.

Inspect pixels on the original source clock. None of these heuristics validates
capture time or sensor independence, or authorizes control.
"""
import argparse
from collections import deque
from itertools import pairwise
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import road_dropout as rd
from openpilot.tools.corolla_sil.road_eval import write

FAULTS = ("freeze", "black", "no_wide", "dither1", "dither3", "dark_noise", "delay3", "patch")
LIMITS = (1, 2, 4)


def inspect(current: np.ndarray, previous: np.ndarray | None) -> dict:
  """Either view may trigger. Count the 99.9% nearest-rank quantile on each view separately."""
  health = rd.sample_health(current, previous)
  y = current[:, :4].reshape(2, -1)
  span = int(np.ptp(y, axis=1).min())
  change = None
  if previous is not None:
    difference = np.abs(y.astype(np.int16) - previous[:, :4].reshape(2, -1))
    index = y.shape[1] - 1 - y.shape[1] // 1000
    change = int(np.partition(difference, index, axis=1)[:, index].min())
  alerts = {f"limit_{k}": health != "ok" or span <= 8 or (change is not None and change <= k) for k in LIMITS}
  return {"exact": health, "min_span": span, "min_change": change, **alerts}


def inject(history: deque, held: np.ndarray, arm: str, rng: np.random.Generator) -> np.ndarray:
  """history ends at the current, unmodified source time. Never read a future image."""
  if arm not in FAULTS or len(history) < 4:
    raise ValueError("Expected known fault with three previous images")
  if arm == "freeze":
    return held
  if arm.startswith("dither"):
    image = held.copy()
  else:
    image = history[-1].copy()
  if arm in ("black", "dark_noise", "no_wide"):
    first = 1 if arm == "no_wide" else 0
    image[first:, :4], image[first:, 4:] = 16, 128
  if arm in ("dither1", "dither3", "dark_noise"):
    amplitude = 1 if arm == "dither1" else 3
    y = image[:, :4]
    noise = rng.integers(-amplitude, amplitude + 1, size=y.shape, dtype=np.int16)
    y[:] = np.clip(y + noise, 0, 255)
  if arm == "delay3":
    image[0] = history[-4][0]  # narrow only, approximately 300 ms late
  if arm == "patch":
    image[0, :4, 64:] = 16
    image[0, 4:, 64:] = 128
  return image


def evaluate(key: int, stream, speed: np.ndarray, onsets: tuple[int, ...]) -> list[dict]:
  # Also record the first clean frame after every injection to catch spurious carryover flags.
  if any(t < 3 or t + rd.FAULT >= len(speed) for t in onsets) or any(b - a <= rd.FAULT for a, b in pairwise(onsets)):
    raise ValueError("Invalid or overlapping windows")
  rows = []
  history: deque = deque(maxlen=4)
  windows = {t + j: (t, j) for t in onsets for j in range(rd.FAULT + 1)}
  previous: dict[str, np.ndarray] = {}
  held = None
  for frame, (current, v) in enumerate(zip(stream, speed, strict=True)):
    history.append(current)
    meta = {"seq": key, "frame": frame, "speed_mps": float(v)}
    prior = history[-2] if frame else None
    rows.append({**meta, "arm": "clean", "onset": "", "step": "", **inspect(current, prior)})
    if frame in windows:
      start, step = windows[frame]
      if step == 0:
        held = history[-2]
        previous = dict.fromkeys(FAULTS, held)
      if held is None:
        raise ValueError("Missing pre-fault frame")
      for i, arm in enumerate(FAULTS):
        rng = np.random.default_rng([key, frame, i])
        src = current if step == rd.FAULT else inject(history, held, arm, rng)
        rows.append({**meta, "arm": arm, "onset": start, "step": step, **inspect(src, previous[arm])})
        previous[arm] = src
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
    views = rd.views(frames, range(len(speed)), p2)
    rows.extend(evaluate(key, views, speed, rd.ONSETS[key]))
    del frames
  write(args.csv, rows)
  print(len(rows), "source-frame checks")


if __name__ == "__main__":
  main()
