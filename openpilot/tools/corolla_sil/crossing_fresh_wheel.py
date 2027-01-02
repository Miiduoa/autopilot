"""Cross-check registered motion with the simulated Toyota interface's filtered speed, never with future poses."""
from collections import deque
import math

import numpy as np

from openpilot.tools.corolla_sil import crossing_fresh as fresh, crossing_pace as pace, crossing_restore as sim, moving_replay

# label, injected fault, length (10 Hz), allow evidence-based re-anchoring, multiplier on measured speed
TRIALS = (
  ("fixed", "clean", None, False, 1.),
  ("sync", "clean", None, True, 1.),
  ("repeat", "repeat", None, True, 1.),
  ("retag", "retag", None, True, 1.),
  ("rebind", "rebind", None, True, 1.),
  ("short", "retag", 10, True, 1.),
  ("long", "retag", 30, True, 1.),
  ("scale", "clean", None, True, 1.05),
)


class Check(fresh.Check):
  def __init__(self, reset):
    super().__init__("pose")
    self.reset = reset
    self.recent = deque(maxlen=fresh.WINDOW+1)

  def evaluate(self, slot, header, wheel_cm, content):
    outcome = super().evaluate(slot, header, wheel_cm, content)
    if outcome == "time":
      self.recent.clear()
      return outcome
    current = header.registered_cm
    self.recent.append((current, wheel_cm))
    if not self.reset or outcome != "pose" or len(self.recent) <= fresh.WINDOW:
      return outcome
    first, wheel = self.recent[0]
    delta = [p-w for p, w in self.recent]
    if min(current-first, wheel_cm-wheel) <= fresh.LIMIT or max(delta)-min(delta) > fresh.LIMIT:
      return outcome
    self.history.clear()
    return super().evaluate(slot, header, wheel_cm, content)


class Odometer:
  def __init__(self, scale):
    self.scale = scale
    self.last = None
    self.distance = 0.
    self.tick = 0

  def step(self, tick, speed):
    if tick != self.tick or not math.isfinite(speed):
      raise ValueError("Missing or invalid speed")
    if self.last is not None:
      self.distance += 2.5*self.scale*(self.last+speed)  # cm at 20 Hz, trapezoidal integration
    self.last, self.tick = speed, tick+1


class Source(fresh.Source):
  def __init__(self, source, trial):
    _, fault, length, self.reset, self.scale = trial
    super().__init__(source, fault, "pose", length=length)
    self.wheel = Odometer(self.scale)

  def detector(self):
    return Check(self.reset)

  def signals(self, i, travel):
    if self.wheel.tick != 2*i+1:
      raise ValueError("Speed and exposure differ")
    header, _ = fresh.measure(i, travel)
    return header, round(self.wheel.distance)


class Loop(pace.Loop):
  def _perceive(self, t: float, v_ego: float, a_ego: float, states: list):
    self.live.sensor.wheel.step(round(20*t), v_ego)
    return super()._perceive(t, v_ego, a_ego, states)


def obtain(source, pair, archive, *, observer=sim.Live):
  live = observer(source, pair[1])
  indexes = list(range(len(archive)))
  for j in range(2*source.scene.end+1):
    if not indexes:
      break
    cols = archive[indexes[0]][0].cols
    source.wheel.step(j, cols["vEgo"][5*j])
    live.at(j, cols["x"][5*j])
    indexes = [idx for idx in indexes if archive[idx][1][j] == live.inputs[j]]
  if indexes:
    idx = indexes[0]
  else:
    source.wheel = Odometer(source.scale)
    live = observer(source, pair[1])

    def factory(plan, speed, vehicle):
      return Loop(live, speed, vehicle, sim.cautious)

    _, result, log = moving_replay.execute(source.scene, live.plan, pair[0], loop_factory=factory)
    for j, d in enumerate(log):
      args = (result.cols[k][5*j] for k in ("x", "vEgo", "aEgo"))
      item = live.inputs[j]
      if sim.cautious(item, *args) != (d.acceleration, d.stop) or (item.line, live.sent[j//2]) != (d.line, d.candidates):
        raise ValueError("Different model input")
    idx = len(archive)
    archive.append((result, live.inputs))
  np.testing.assert_array_equal(live.x, archive[idx][0].cols["x"][::5])
  return idx, live


def batch(pair, root, trials=TRIALS):
  refs = sim.references(pair, root)
  cache, records, archive = {}, {}, []
  for trial in trials:
    name = trial[0]
    for cm in sim.study.CM:
      for kind in ("still", *sim.study.WALK):
        start = 0 if kind == "still" else round(10*float(refs[cm, kind, "lost"]["start"]))
        sensor = Source(sim.study.scene(cm, start, kind, cache), trial)
        idx, live = obtain(sensor, pair, archive)
        records[name, cm, kind] = start, idx, live.frames, live.sent
    print(*pair, name, len(archive), flush=True)
  return pair, archive, records
