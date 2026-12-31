"""Anonymous side motion in a synthetic desktop crossing experiment. No vehicle interface."""
from dataclasses import dataclass
import math

import numpy as np

from openpilot.tools.corolla_sil import crossing_body as body, crossing_side as side, crossing_station as baseline
from openpilot.tools.corolla_sil.moving_replay import BUMPER

MODES = ("spread", "zone", "pulse", "guard")
WIDTH = 5.10
LOOKBACK = 3
DWELL = 3


@dataclass(frozen=True)
class Patch:
  sign: int
  line: float
  radius: float

  def __post_init__(self):
    if (self.sign not in (-1, 1) or not math.isfinite(self.line) or self.line <= baseline.BEYOND
        or not 0. <= self.radius <= WIDTH):
      raise ValueError("Unsupported patch")

  @property
  def key(self):
    return self.sign, self.line


@dataclass(frozen=True)
class Reading:
  original: baseline.Sample
  patches: tuple[Patch, ...]


def positions(lateral, longitudinal):
  """One near surface per half of the road. Estimate body-facing lateral edge on that surface."""
  x, z = np.asarray(lateral, float), np.asarray(longitudinal, float)
  if x.shape != z.shape or x.ndim != 1 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(z)):
    raise ValueError("Expected matching finite vectors")
  regions = []
  for sign in (-1, 1):
    take = (x*sign >= 0.) & (x*sign <= WIDTH)
    line = baseline.estimate(z[take])
    if line is not None:
      close = take & (z >= line-1e-9) & (z < line+.60+1e-9)
      regions.append(Patch(sign, line, float(np.min(np.abs(x[close])))))
  return tuple(regions)


def scan(boxes, travel, bias):
  """Forward hits on the existing hypothetical R40 12 m probes only."""
  if boxes is None:
    return ()
  lateral, longitudinal = [], []
  for sign in (-1, 1):
    d = body.beams(boxes, travel+BUMPER, sign)
    keep = (d <= 12.) & (side.DZ > 0.)
    lateral.append(sign*(.9+side.DX[keep]*d[keep]))
    longitudinal.append(travel+side.DZ[keep]*d[keep]+bias)
  return positions(np.concatenate(lateral), np.concatenate(longitudinal))


def motion(history, current):
  """Use consecutive receipts, same side and 10 cm range bin. Never bridge missing observations."""
  inward, leaving = set(), set()
  for key, radius in current.items():
    newer = radius
    for step, past in enumerate(reversed(history[-LOOKBACK:]), 1):
      if key not in past or abs(past[key]-newer) > .50:
        break
      older = past[key]
      if older-radius >= .10*step-1e-9:
        inward.add(key)
      if step == LOOKBACK and radius >= 3.30 and radius-older >= .30-1e-9:
        leaving.add(key)
      newer = older
  return inward, leaving-inward


class Monitor:
  """Add possible stop positions; the R40 decisions have independent state and cannot be vetoed here."""
  def __init__(self, mode, delay):
    if mode not in MODES:
      raise ValueError("Unknown experiment")
    self.mode = mode
    self.prior = baseline.Positions("spread", delay)
    self.history = []
    self.until = {}

  def step(self, observation: Reading):
    base = self.prior.step(observation.original)
    current = {p.key: p.radius for p in observation.patches}
    if len(current) != len(observation.patches):
      raise ValueError("Duplicate patch")
    tick = len(self.history)
    inward, leaving = motion(self.history, current)
    self.history.append(current)
    if self.mode == "spread":
      return base
    if self.mode == "zone":
      active = current
    else:
      for k in inward:
        self.until[k] = tick+DWELL if self.mode == "pulse" else math.inf
      self.until = {k: end for k, end in self.until.items() if tick <= end and k not in leaving}
      active = self.until
    return tuple(sorted(set(base).union(z for _, z in active)))
