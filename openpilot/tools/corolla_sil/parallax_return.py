"""Offline intermediate-surface test. No actors, labels, recorded future or vehicle commands."""
from dataclasses import dataclass, replace

import numpy as np

from openpilot.tools.corolla_sil import parallax_conflict as ref, parallax_motion as motion, parallax_return_images as images
from openpilot.tools.corolla_sil import parallax_station as station

BASE = ("face", "linked", "gated", "inward")
NEW = ("tall", "reach", "single", "fitted", "persistent", "drift", "distinct")
METHODS = BASE+NEW
HALF = .2
RATE = 1.5


def unpack(row, indices, name):
  """Only the R42 mask manifest defines which original captures were measured again."""
  if name not in ("tall", "pair") or int(row["n"]) != len(indices):
    raise ValueError("Wrong layer or acquisition count")
  codes = row[name].split(".") if len(indices) or row[name] else ()
  return {i: images.decode(code) for i, code in zip(indices, codes, strict=True)}


def history(grids, poses, stamps):
  """Rebuild independent tracks using only delivered, eligible exposure peaks. Age over missed observations."""
  blank = np.zeros((len(motion.pg.X), len(motion.pd.Z)))
  tracker = motion.Tracker()
  result = {}
  for slot, index in enumerate(stamps[1:], 1):
    if index == -1:
      continue
    if index <= 0 or int(index) != index or not slot-1 <= index <= slot or index < tracker.t:
      raise ValueError("Invalid exposure sequence")
    i = int(index)
    while tracker.t < i:
      tracker.step(blank, poses[tracker.t])
    result[i] = tracker.step(grids.get(i, blank), poses[i])
  return result


@dataclass(frozen=True)
class Surface:
  key: int
  size: int
  x: float         # peak centre at exposure
  z: float
  vx: float        # in source camera axes
  static_x: float  # projection at receipt assuming this point is stationary
  moving_x: float  # lateral position at receipt after extrapolating fitted velocity
  estimate: float  # gap at receipt by static projection, including .30 m and bumper corrections

  forecast: float | None  # extrapolated depth only if still between both measurements
  ambiguous: bool

  @property
  def inward(self):
    return -float(np.sign(self.x))*self.vx


def candidates(decision, tracks, poses):
  """A distinct intermediate metre-deep column and a possible crossing by receipt time."""
  if decision.conflict != "separate" or decision.reason == "enter":
    return []
  t, i = decision.t, decision.i
  seconds = (t-i)/10.
  if not 0. <= seconds <= .6:
    raise ValueError("Unexpected latency")
  current = tracks.local(poses[i])
  future = tracks.local(poses[t])  # only the ego pose through receipt
  near, far = decision.lines["outer"], decision.lines["inward"]
  options = []
  for j, key in enumerate(current.ids):
    x, _, z = current.xyz[j]
    a, _, b = future.xyz[j]
    peak = float(b-.50-station.BUMPER)
    # Compare like edges: the metre-deep column may touch but not overlap either competing depth interval.
    if not near+1.-station.EPS <= peak <= far-1.+station.EPS or abs(x) <= motion.WIDTH+station.EPS:
      continue
    if abs(a) > motion.WIDTH+HALF+RATE*seconds+station.EPS:
      continue
    forecast = float(b+future.velocity[j, 2]*seconds-.30-station.BUMPER)
    neighbors = current.xyz[:, 0]*x > 0.
    neighbors &= (abs(current.xyz[:, 0]-x) <= 1.2+station.EPS) & (abs(current.xyz[:, 2]-z) < 1.-station.EPS)
    options.append(Surface(int(key), int(current.size[j]), float(x), float(z), float(current.velocity[j, 0]),
                           float(a), float(a+future.velocity[j, 0]*seconds), float(b-.30-station.BUMPER),
                           forecast if near < forecast < far else None, bool(neighbors.sum() > 1)))
  return sorted(options, key=lambda p: (abs(p.static_x), p.estimate, p.key))


def select(pairs, tall):
  """Never invent a location between disagreeing estimates. All candidates come from the same exposure."""
  reach = next(iter(pairs), None)
  single = reach if reach and all(abs(p.estimate-reach.estimate) < 1.-station.EPS for p in pairs) else None
  fitted = next((p for p in pairs if p.inward >= .45-station.EPS and abs(p.moving_x) <= motion.WIDTH+HALF+station.EPS), None)
  persistent = next((p for p in pairs if p.size >= 3 and p.inward > -.45+station.EPS), None)
  moving = [replace(p, estimate=p.forecast) for p in pairs if p.forecast is not None and p.size >= 4 and p.inward > station.EPS
            and abs(p.moving_x) <= motion.WIDTH+HALF+.05+station.EPS]
  return {"tall": next(iter(tall), None), "reach": reach, "single": single, "fitted": fitted, "persistent": persistent,
          "drift": next(iter(moving), None), "distinct": next((p for p in moving if not p.ambiguous), None)}


@dataclass(frozen=True)
class Proposal:
  old: ref.Decision
  lines: dict
  picks: dict
  count: int


def proposals(signal, fields, poses, stamps, primary, tall, pair, delay):
  for old in ref.candidates(signal, fields, poses, stamps, primary, delay):
    choices = candidates(old, pair[old.i], poses)
    picks = select(choices, candidates(old, tall[old.i], poses))
    lines = {k: old.lines[k] for k in BASE}
    for name, value in picks.items():
      lines[name] = old.lines["inward"] if value is None else value.estimate
    yield Proposal(old, lines, picks, len(choices))
