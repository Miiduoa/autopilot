"""Synthetic 35 s pedestrian passages. Desktop model input experiments only."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import crossing_pace as pace, crossing_pace_late as late, crossing_pace_score as prior
from openpilot.tools.corolla_sil import moving_replay as replay

PAIRS = prior.PAIRS
MODES = ("base", "keep", "twice")
CM = (240, 540, 900)
BODY = 5.23
# Chosen from the earlier waiting trajectories for scene design only. Never passed to the decision rule.
NEAR = ((180, 210, 220), (182, 211, 203), (184, 213, 221), (187, 217, 205))
FAST = ((153, 159, 165), (154, 160, 166), (159, 165, 171), (163, 169, 175))
WALK = ("walk", "run")
FAULT = ("one", "two", "retreat")


def designs(pair):
  k = PAIRS.index(pair)
  for i, cm in enumerate(CM):
    for baseline in ("roll", "guard"):
      yield cm, baseline, 0, "still"
      if baseline == "roll":
        if k == 0:
          for stamp in range(late.START[cm], late.START[cm]+61, 10):
            for kind in WALK:
              yield cm, baseline, stamp, kind
        for kind in WALK+FAULT:
          if k != 0 or kind not in WALK:
            yield cm, baseline, NEAR[k][i], kind
      else:
        # Two approaches at higher speed. Last visible motion and an earlier onset.
        for stamp in (FAST[k][i]-5, FAST[k][i]):
          for kind in WALK:
            yield cm, baseline, stamp, kind


def scene(cm, start, kind, cache):
  if cm not in CM or (kind == "still") != (start == 0) or kind not in WALK+FAULT+("still",):
    raise ValueError("Unknown test case")
  if kind in FAULT:
    control = late.Extended(cm, 0, 0., cache)
    source = late.Extended(cm, start, 1.5, cache)
    n = {"one": 1, "two": 2, "retreat": 3}[kind]
    control.geometry[start+1:start+n+1] = source.geometry[start+1:start+n+1]
    if kind == "retreat":
      # A real retreat, including the complete return to the original sidewalk position.
      control.geometry[start+4:start+6] = source.geometry[start+2:start:-1]
      gt = control.scene.gt
      mask = gt[:, 1] == 2
      path = gt[mask, 6].copy()
      path[start+1:start+6] = (-4.65, -4.50, -4.35, -4.50, -4.65)
      gt[mask, 6] = path
      control.scene.gps_gt[mask, 6] = path
    return control
  speed = {"still": 0., "walk": 1.5, "run": 3.}[kind]
  return late.Extended(cm, start, speed, cache)


@dataclass(frozen=True)
class Entry(pace.Input):
  hold: bool


class History:
  """Remember selected front advisories. Two consecutive inward steps can qualify an anchor."""
  def __init__(self, mode):
    if mode not in MODES:
      raise ValueError("Unknown comparison")
    self.mode = mode
    self.previous = {}
    self.inward = set()
    self.front = set()
    self.qualified = set()

  def step(self, distance, choices, selected, data):
    active = {z for z in choices if z > pace.LINE and distance < z+BODY}
    self.front.intersection_update(active)
    self.qualified.intersection_update(active)
    if selected is not None and selected in active:
      self.front.add(selected)
    if data is not None:
      now = {p.key: p.radius for p in data.patches}
      approaching = {k for k, v in now.items() if k in self.previous and .1-1e-9 <= self.previous[k]-v <= .5}
      for _, z in approaching & self.inward:
        if z in self.front and distance < z:
          self.qualified.add(z)
      self.previous, self.inward = now, approaching
    anchors = self.front if self.mode == "keep" else self.qualified
    return self.mode != "base" and any(z <= distance for z in anchors)


class Live(pace.Live):
  def __init__(self, source, baseline, mode, delay):
    super().__init__(source, baseline, delay)
    self.plan = replay.Virtual(((),)*(source.scene.end+1), False)
    self.state = History(mode)
    self.history = []

  def at(self, tick, distance):
    choices = super().at(tick, distance)
    first = self.inputs[-1]
    data = None
    if tick % 2 == 0:
      data = self.frames[tick//2-self.delay] if tick//2 >= self.delay else pace.prior.EMPTY
    hold = self.state.step(distance, choices, first.line, data)
    self.inputs[-1] = Entry(first.line, first.pace, hold)
    self.history.append((tuple(sorted(self.state.front)), tuple(sorted(self.state.qualified))))
    return choices


def action(item, distance, speed, accel):
  predicted, stop = pace.action(item, distance, speed, accel)
  if item.hold:
    # Continue the old model's limiting forecast at zero remaining distance. No virtual lead is moved.
    predicted = min(predicted, -min(3., max(.5, speed**2)))
    stop = stop or speed < .5
  return predicted, stop


def simulate(source, plant, baseline, mode, delay):
  live = Live(source, baseline, mode, delay)

  def factory(plan, speed, vehicle):
    return pace.Loop(live, speed, vehicle, action)

  _, result, log = replay.execute(source.scene, live.plan, plant, loop_factory=factory)
  for j, d in enumerate(log):
    item = live.inputs[j]
    values = (result.cols[k][5*j] for k in ("x", "vEgo", "aEgo"))
    if action(item, *values) != (d.acceleration, d.stop) or d.candidates != live.sent[j//2] or item.line != d.line:
      raise ValueError("Forecast log mismatch")
  return live, (result, live.inputs)


def obtain(source, pair, baseline, mode, archive):
  plant, delay = pair
  live = Live(source, baseline, mode, delay)
  candidates = list(range(len(archive)))
  for j in range(2*source.scene.end+1):
    if not candidates:
      break
    live.at(j, archive[candidates[0]][0].cols["x"][5*j])
    candidates = [i for i in candidates if archive[i][1][j] == live.inputs[j]]
  if candidates:
    idx = candidates[0]
  else:
    live, data = simulate(source, plant, baseline, mode, delay)
    idx = len(archive)
    archive.append(data)
  np.testing.assert_array_equal(archive[idx][0].cols["x"][::5], live.x)
  return idx, live


def batch(pair, reuse=()):
  archive, indexes, cache = list(reuse), {}, {}
  trials, records = [], {}
  for cm, baseline, start, kind in designs(pair):
    source = scene(cm, start, kind, cache)
    for mode in MODES:
      idx, live = obtain(source, pair, baseline, mode, archive)
      if idx not in indexes:
        indexes[idx] = len(trials)
        trials.append(archive[idx])
        print(*pair, len(trials), cm, baseline, start, kind, mode, flush=True)
      records[cm, baseline, start, kind, mode] = indexes[idx], live.frames, live.sent, live.history
  return pair, trials, records
