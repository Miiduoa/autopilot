"""Screen the repository's 10 Hz Corolla lead recordings for alternate false departure cues."""
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import restart_reserve as rr

DATA = Path(__file__).resolve().parent.parent/"corolla_sim/data"
COUNT = 40


@dataclass(frozen=True)
class Cue:
  segment: int
  group: str
  onset: int
  gap: float
  mismatch: float
  speed: tuple[float, ...]

  def script(self, original):
    t, v = original
    if len(self.speed) != COUNT or not np.isfinite(self.speed).all() or min(self.speed) < -.25:
      raise ValueError("Missing lead history")
    if (t[:4], v[:4]) != ([0., 1., 4., 10.], [5., 5., 0., 0.]):
      raise ValueError("Unexpected common approach")
    # Keep the approach, use the last stationary reading as zero, then 40 10 Hz speed samples.
    return t[:4]+[(101+i)/10. for i in range(COUNT)], v[:4]+[max(0., s) for s in self.speed]

  def row(self):
    return {"segment": self.segment, "group": self.group, "onset": self.onset, "source_gap_m": self.gap,
            "mismatch_m": self.mismatch, "peak_mps": max(self.speed), "negative": sum(v < 0. for v in self.speed)}


def select(segment, group, a):
  if a.ndim != 2 or a.shape[1] != 6:
    raise ValueError("Expected a six-channel radar history")
  for j in np.flatnonzero((a[1:, 2] > .25) & (a[:-1, 2] <= .25))+1:
    if j < 10 or j+COUNT > len(a):
      continue
    before, window, all_ = a[j-10:j], a[j:j+COUNT], a[j-10:j+COUNT]
    if (not np.isfinite(all_).all() or not (all_[:, 0] > .5).all() or not (all_[:, 5] == a[j, 5]).all()
        or not (np.abs(before[:, 2]) <= .25).all() or not (np.abs(before[:, 3]) < .1).all()
        or not 0. < before[-1, 1] <= 8. or window[:5, 2].max() < .50 or window[:, 2].min() < -.25):
      continue
    diff = window[:, 2]-window[:, 3]
    projected = window[0, 1]+np.cumsum(.05*(diff[1:]+diff[:-1]))
    error = float(np.abs(projected-window[1:, 1]).max())
    yield Cue(segment, group, int(j), float(window[0, 1]), error, tuple(map(float, window[:, 2])))


def cues(root=DATA):
  index = json.loads((root/"real_leads.json").read_text())
  arr = np.load(root/"real_leads.npy", allow_pickle=False).astype(float)
  if len(index) != len(arr) or {r["id"] for r in index} != set(range(len(arr))):
    raise ValueError("Invalid recording index")
  for row in index:
    if not 0 < row["n"] <= arr.shape[1]:
      raise ValueError("Unexpected duration")
    yield from select(row["id"], row["group"], arr[row["id"], :row["n"]])


def grid():
  for curve, vehicle, profile, method in product(cues(), rr.cr.PLANTS, ("base", "both"), rr.MODES):
    yield rr.Trial(vehicle, profile, method, rr.dh.Scenario("ghost", 1400)), curve
