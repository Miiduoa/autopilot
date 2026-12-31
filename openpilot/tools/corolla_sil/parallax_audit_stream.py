"""Desktop-only stereo stream. Fault schedule and physical right indices stay outside the selector."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import parallax_audit_images as images, parallax_grid as pg, parallax_misses, pixel_depth as pd

RULES = ("blind", "reject", "stamp", "motion")


@dataclass(frozen=True)
class Selection:
  left: int
  repeated: bool = False


class Selector:
  """Choose a buffered left exposure using only current packet metadata or a causal pixel estimate."""
  def __init__(self, rule):
    if rule not in RULES:
      raise ValueError("Unknown policy")
    self.rule = rule
    self.time = self.previous = -1

  def step(self, right_stamp, estimate):
    self.time += 1
    t = self.time
    if right_stamp is None:
      return Selection(-1)
    if type(right_stamp) is not int or not max(0, t-1) <= right_stamp <= t:
      raise ValueError("Expected a current or previous exposure stamp")
    if self.rule == "reject" and right_stamp != t:
      return Selection(-1)
    left = right_stamp if self.rule == "stamp" else t-int(self.rule == "motion" and estimate == -1)
    if left < 0:
      raise ValueError("No previous left exposure")
    if left <= self.previous:
      return Selection(-1, True)
    self.previous = left
    return Selection(left)


def plan(right, estimates, rule):
  selector = Selector(rule)
  selected = []
  for t, (r, estimate) in enumerate(zip(right, estimates, strict=True)):
    if r != t and r != t-1:
      raise ValueError("Unexpected exposure timing")
    # Only two controls receive authentic stamps; otherwise old pixels are relabeled current.
    stamp = None if r < 0 else int(r) if rule in ("reject", "stamp") else t
    selected.append(selector.step(stamp, int(estimate)))
  return np.array([r.left for r in selected]), sum(r.repeated for r in selected)


def payload(packed, key):
  if packed[f"left{key}"].item() != pd.LEFT[key].digest or packed[f"right{key}"].item() != pd.RIGHT[key][2]:
    raise ValueError("Different camera source")
  lag, ids, reverse = (packed[k+str(key)] for k in ("lag", "ids", "reverse"))
  n = len(pd.LEFT[key].frames)
  if (lag.dtype != np.int8 or lag.shape != (len(images.CASES), n) or lag[:, :images.LENGTH].any()
      or np.any((lag < -4) | (lag > 4))):
    raise ValueError("Incomplete comparator")
  expected = set()
  for case, estimates in zip(images.CASES, lag, strict=True):
    expected.update(np.flatnonzero((estimates == -1) & (images.offsets(n, case) == np.arange(n))))
  if (not np.issubdtype(ids.dtype, np.integer) or not np.array_equal(ids, sorted(expected))
      or reverse.shape != (len(expected), len(pg.X), len(pd.Z)) or reverse.dtype != np.float32
      or not np.isfinite(reverse).all() or np.any(reverse < 0)):
    raise ValueError("Missing or malformed reverse grids")
  return lag, dict(zip(ids, reverse, strict=True))


def observe(left, right, grids, reverse, poses):
  """Replay once per accepted left exposure, using an empty observation for any skipped exposure."""
  if len(left) != len(poses) or grids.shape != (2, len(left), len(pg.X), len(pd.Z)):
    raise ValueError("Different exposure lengths")
  predictor = parallax_misses.Predictor()
  blank = np.zeros_like(grids[0, 0])
  for t, (l, r) in enumerate(zip(left, right, strict=True)):
    if l == -1:
      yield None, False
      continue
    if not 0 <= l <= t or not 0 <= r <= t or min(l, r) < t-1 or l < predictor.tracker.t:
      raise ValueError("Out-of-order pair or future frame")
    while predictor.tracker.t < l:
      predictor.step(blank, poses[predictor.tracker.t])
    grid = grids[l-r, l] if l >= r else reverse[t]
    yield predictor.step(grid, poses[l]), bool((grid[pg.MIDDLE] >= pd.MIN_AREA).any())


def retain(flags, stamps, keep=10):
  """A receipt can retain a Boolean flag only through the left exposure's original expiry."""
  if (type(keep) is not int or keep < 0 or flags.ndim != 1 or flags.shape != stamps.shape or flags.dtype != bool
      or not np.issubdtype(stamps.dtype, np.integer) or (stamps[flags] < 0).any() or (stamps > np.arange(len(stamps))).any()):
    raise ValueError("Invalid exposure history")
  last = np.maximum.accumulate(np.where(flags, stamps, -keep-1))
  return np.arange(len(stamps))-last <= keep
