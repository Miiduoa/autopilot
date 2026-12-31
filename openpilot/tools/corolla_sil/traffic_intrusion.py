"""Exploratory side-traffic forecast, tested solely with recorded US-101 tracks and virtual CAN."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil.lane_intent import replay
from openpilot.tools.corolla_sil.ngsim import load
from openpilot.tools.corolla_sil.traffic import FT, LENGTH, Case, events, prepare

WIDTH = 11.6 * FT  # approximate lane spacing, not a surveyed map
HORIZON = 2.


def intersects(position: np.ndarray, velocity: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
  """Is there a common time in [0, HORIZON] satisfying both axis constraints?"""
  moving = velocity != 0.
  a = np.divide(low - position, velocity, where=moving, out=np.full_like(position, -np.inf, dtype=float))
  b = np.divide(high - position, velocity, where=moving, out=np.full_like(position, np.inf, dtype=float))
  stationary_outside = ~moving & ((position < low) | (position > high))
  enter = np.maximum(0., np.minimum(a, b).max(axis=1))
  leave = np.minimum(HORIZON, np.maximum(a, b).min(axis=1))
  return ~stationary_outside.any(axis=1) & (enter <= leave + 1e-9)


def intrusion(data: np.ndarray, i: int, others: np.ndarray, target: int) -> bool:
  """Other vehicle front centers use absolute cross-road X, longitudinal Y relative to ego.

  Look back five 10 Hz frames on each continuous track. Never use the future
  lane, future position, or differenced velocity field from the recording.
  """
  ids = others[data[others, 0] != data[i, 0]]
  if not len(ids):
    return False
  # A new track without 0.5 s of history gets zero relative speed.
  prev = np.maximum(0, ids - 5)
  known = (ids >= 5) & (data[prev, 0] == data[ids, 0])
  center = (target - .5) * WIDTH
  position = data[ids, 4:6] * FT - [center, data[i, 5] * FT]
  prior = data[prev, 4:6] * FT - [center, data[i - 5, 5] * FT]
  velocity = np.where(known[:, None], (position - prior) / .5, 0.)
  edge = (WIDTH + data[ids, 9] * FT) / 2.
  low = np.column_stack((-edge, np.full(len(ids), -LENGTH - 4.)))
  high = np.column_stack((edge, 2. + data[ids, 8] * FT))
  return bool(intersects(position, velocity, low, high).any())


def inputs(data: np.ndarray) -> list[tuple[Case, tuple[bool, ...]]]:
  order = np.argsort(data[:, 1], kind="stable")
  frames = data[order, 1].astype(int)
  offsets = np.searchsorted(frames, np.arange(frames[-1] + 2))
  trials = []
  for number, event in enumerate(events(data), 1):
    case = prepare(data, order, offsets, event, number)
    warnings = []
    for i in range(event.anchor - 20, event.anchor + 1):
      frame = int(data[i, 1])
      warnings.append(intrusion(data, i, order[offsets[frame]:offsets[frame + 1]], event.target))
    # Additional evidence can only add synthetic warnings relative to projected.
    signal = tuple(active or warnings[k // 2] for k, active in enumerate(case.signals["projected"]))
    trials.append((case, signal))
  return trials


def run(trial: tuple[Case, tuple[bool, ...]]) -> dict:
  case, signal = trial
  result = replay(case.speed, case.direction, signal)
  return {"case": case.number, "warning_at_nudge": signal[10], "request_s": result.request_s,
          "late_warning_s": result.late_bsm_s, "persisted": result.persisted, "overlap_frames": result.overlap_frames}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=1)
  args = parser.parse_args()
  trials = inputs(load(args.path))
  with ProcessPoolExecutor(args.jobs) as pool, args.csv.open("w", newline="") as f:
    writer = None
    for result in pool.map(run, trials):
      if writer is None:
        writer = csv.DictWriter(f, fieldnames=list(result), lineterminator="\n")
        writer.writeheader()
      writer.writerow(result)
      f.flush()


if __name__ == "__main__":
  main()
