"""Pausing pedestrians with a 200 ms loss of visibility, simulated on desktop only."""
from dataclasses import replace

import numpy as np

from openpilot.tools.corolla_sil import crossing_fresh_wheel as wheel, crossing_pace as pace, crossing_restore as sim

KINDS = ("still", "walk", "run", "false")
MODES = ("visible", "hidden", "return")
TRIAL = ("sync", "clean", None, True, 1.)


def scene(cm, start, kind, hidden, cache):
  if kind not in KINDS or not 150 <= start <= 280:
    raise ValueError("Unexpected motion")
  moving = kind in sim.study.WALK
  source = sim.study.scene(cm, start if moving else 0, kind if moving else "still", cache)
  n = len(source.geometry)
  if moving:
    t = np.arange(n)
    # Move for two slots, remain stationary for ten, then continue at the original speed.
    idx = t-np.clip(t-start-2, 0, 10)
    for gt in (source.scene.gt, source.scene.gps_gt):
      mask = gt[:, 1] == 2
      gt[mask, 6] = gt[mask, 6][idx]
    source.geometry = [(a, source.geometry[j][1]) for (a, _), j in zip(source.geometry, idx, strict=True)]
  if kind == "false":
    for k in (start+3, start+4):
      a, b = source.geometry[k]
      source.geometry[k] = a, replace(b, left=b.left+.3, right=b.right+.3)
  if hidden:
    for k in (start+1, start+2):
      source.geometry[k] = source.geometry[k][:1]
  return source


class Return(sim.Live):
  """Only a short gap, same side and bin, plus an inward displacement can add a synthetic slowdown."""
  def __init__(self, source, delay):
    super().__init__(source, delay)
    self.previous = {}
    self.until = -1

  def at(self, tick, distance):
    choices = super().at(tick, distance)
    i = tick//2-self.delay
    if tick % 2 == 0 and i >= 0:
      frame = self.frames[i]
      if not frame.valid:
        self.previous.clear()
      else:
        for p in frame.patches:
          last = self.previous.get(p.key)
          if last is not None:
            j, radius = last
            if 2 <= i-j <= 3 and .1-1e-9 <= radius-p.radius <= .5*(i-j) and 100*p.line > frame.header.registered_cm:
              self.until = i+pace.HOLD
          self.previous[p.key] = i, p.radius
    if 0 <= i < self.until:
      item = self.inputs[-1]
      if not isinstance(item, sim.Item):
        raise TypeError("Missing fallback state")
      self.inputs[-1] = replace(item, degraded=True)
    return choices


def batch(pair):
  cache, archive, records = {}, [], {}
  times = sim.study.NEAR[sim.study.PAIRS.index(pair)]
  for cm, start in zip(sim.study.CM, times, strict=True):
    for mode in MODES:
      for kind in KINDS:
        if mode == "visible" and kind == "false":
          continue
        source = wheel.Source(scene(cm, start, kind, mode != "visible", cache), TRIAL)
        observer = Return if mode == "return" else sim.Live
        idx, live = wheel.obtain(source, pair, archive, observer=observer)
        records[cm, mode, kind] = start, idx, live.frames, live.sent
      print(*pair, cm, mode, len(archive), flush=True)
  return pair, archive, records
