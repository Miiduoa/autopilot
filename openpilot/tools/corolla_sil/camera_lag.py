"""Source-clock delay probes on real KITTI pairs and two views from one source.

Each check only sees the inputs available through the scored time. A replay
of old pixels and a stream delayed since startup are different faults.
"""
import argparse
from collections import deque
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_stereo, kitti_motion, road_dropout as rd
from openpilot.tools.corolla_sil.road_eval import write

STARTS = {**rd.ONSETS, 16: (30, 90, 150), 17: (30, 75, 120)}
HISTORY = 4
WINDOW = 6
RECOVERY = 10
BURSTS = ("clean", "delay3", "wide3", "both3", "noise2", "noise4", "delay1")
ONGOING = {"clean": (0, 0), "delay1": (1, 0), "delay3": (3, 0), "wide3": (0, 3), "both3": (3, 3)}


def overlap(images: np.ndarray, stereo: bool) -> np.ndarray:
  """Aligned rays under the input intrinsics. Does not cancel binocular disparity.

  At half resolution narrow even luma samples span the lower central
  128x256 pixels of the wide model input: x'=128+x/2, y'=128+y/2.
  """
  if images.shape != camera_stereo.SHAPE or images.dtype != np.uint8:
    raise ValueError("Expected a three-view camera sample")
  wide = images[2 if stereo else 1, :4, 64:, 64:192]
  full = wide.reshape(2, 2, 64, 128).transpose(2, 1, 3, 0).reshape(128, 256)
  return np.stack((images[0, 0], full))


def comparison(blocks: np.ndarray) -> tuple[int, float, float]:
  """Local score for each direction and delay. Positive lag denotes older narrow pixels."""
  if blocks.shape != (WINDOW + HISTORY, 2, 8, 8):
    raise ValueError("Incomplete motion history")

  def score(left: np.ndarray, right: np.ndarray) -> float:
    # Subtract each tile's temporal average to discount static texture.
    a = left - left.mean(axis=0)
    b = right - right.mean(axis=0)
    norm = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / norm) if norm else 0.

  scores = {0: score(blocks[-WINDOW:, 0], blocks[-WINDOW:, 1])}
  for lag in range(1, HISTORY + 1):
    scores[lag] = score(blocks[-WINDOW:, 0], blocks[-WINDOW-lag:-lag, 1])
    scores[-lag] = score(blocks[-WINDOW-lag:-lag, 0], blocks[-WINDOW:, 1])
  best = max(scores, key=scores.__getitem__)
  return best, scores[best], scores[0]


class Monitor:
  """Local luma recurrence and temporal correlation diagnostics, no camera metadata."""
  def __init__(self):
    self.images: deque[np.ndarray] = deque(maxlen=HISTORY)
    self.changes: deque[np.ndarray] = deque(maxlen=WINDOW + HISTORY)
    self.hold = 0

  def step(self, pair: np.ndarray) -> dict:
    if pair.shape != (2, 128, 256) or pair.dtype != np.uint8:
      raise ValueError("Unexpected luma pair")
    current = pair.astype(np.int16)
    repeat = 0
    for distance, previous in enumerate(reversed(self.images), 1):
      diff = np.abs(current - previous)
      if distance == 1:
        self.changes.append(diff.reshape(2, 8, 16, 8, 32).mean(axis=(2, 4)))
      if repeat == 0 and diff.max(axis=(1, 2)).min() <= 2:
        repeat = distance
    self.images.append(current)
    self.hold = 3 if repeat else max(0, self.hold - 1)
    lag, best, base = 0, 0., 0.
    ready = len(self.changes) == WINDOW + HISTORY
    if ready:
      lag, best, base = comparison(np.stack(self.changes))
    return {"repeat": repeat, "recent": self.hold > 0, "ready": ready, "lag": lag, "score": best, "zero": base,
            "correlated": bool(ready and lag != 0 and best >= .6 and best - base >= .15)}


def burst(views: np.ndarray, key: int, start: int, arm: str) -> list[dict]:
  if arm not in BURSTS or start < rd.PRIOR or start + rd.FAULT + RECOVERY > len(views):
    raise ValueError("Invalid burst")
  monitor = Monitor()
  rows = []
  for i in range(start - rd.PRIOR, start + rd.FAULT + RECOVERY):
    pair = views[i]
    if start <= i < start + rd.FAULT:
      left, right = ONGOING.get(arm, (3, 0))
      pair = np.stack((views[i - left, 0], views[i - right, 1]))
      if arm.startswith("noise"):
        rng = np.random.default_rng([key, i])
        k = int(arm[-1])
        noise = rng.integers(-k, k + 1, size=pair[0].shape, dtype=np.int16)
        pair[0] = np.clip(pair[0] + noise, 0, 255)
    stats = monitor.step(pair)
    if i >= start:
      rows.append(stats)
  return rows


def sustained(views: np.ndarray, arm: str) -> list[dict]:
  """Trim the same three source frames for every arm. No duplication at onset."""
  left, right = ONGOING[arm]
  monitor = Monitor()
  rows = []
  for t in range(3, len(views)):
    pair = np.stack((views[t - left, 0], views[t - right, 1]))
    row = monitor.step(pair)
    if row["ready"]:
      rows.append({"frame": t, **row})
  return rows


def describe(rows: list[dict], lag: int) -> dict:
  flags = [r for r in rows if r["correlated"]]
  return {
    "frames": len(rows), "repeats": sum(bool(r["repeat"]) for r in rows),
    "recent": sum(r["recent"] for r in rows), "alerts": len(flags),
    "correct_lag": sum(r["lag"] == lag for r in flags),
    "first_alert": flags[0]["frame"] if flags else None,
    "largest_gain": max((r["score"] - r["zero"] for r in rows), default=None),
  }


def logs(key: int, stereo: bool, views: np.ndarray, speeds: np.ndarray) -> tuple[list[dict], list[dict]]:
  if views.shape != (len(speeds), 2, 128, 256) or views.dtype != np.uint8 or not np.isfinite(speeds).all():
    raise ValueError("Missing or malformed paired stream")
  clips, streams = [], []
  meta = {"seq": key, "stereo": stereo}
  for start in STARTS[key]:
    for arm in BURSTS:
      rows = burst(views, key, start, arm)
      for phase, segment in (("fault", rows[:rd.FAULT]), ("recovery", rows[rd.FAULT:])):
        # Each character corresponds to one source frame, including leading zeros.
        clips.append({
          **meta, "onset": start, "arm": arm, "phase": phase, "initial_mps": float(speeds[start]),
          "repeat": "".join(str(r["repeat"]) for r in segment),
          "recent": "".join(str(int(r["recent"])) for r in segment),
          "lag_alert": " ".join(str(r["lag"] if r["correlated"] else 0) for r in segment),
        })
  for arm, (left, right) in ONGOING.items():
    rows = sustained(views, arm)
    for still in (False, True):
      group = [r for r in rows if bool(speeds[r["frame"]] < .1) == still]
      streams.append({**meta, "arm": arm, "near_stop": still, **describe(group, left - right)})
  return clips, streams


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  motion = kitti_motion.load(args.directory, STARTS)
  clips, streams = [], []
  for key in STARTS:
    samples = camera_stereo.load(args.cache, key)
    for stereo in (False, True):
      views = np.stack([overlap(sample, stereo) for sample in samples])
      checks, counts = logs(key, stereo, views, motion[key].speed)
      clips.extend(checks)
      streams.extend(counts)
      print(key, stereo, len(checks), len(counts), flush=True)
    del samples
  args.out.mkdir(exist_ok=True, parents=True)
  write(args.out / "camera_bursts.csv", clips)
  write(args.out / "camera_lag.csv", streams)


if __name__ == "__main__":
  main()
