"""Offline advisory hold experiments at a simulated standstill. No vehicle services or hardware."""
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

from openpilot.common.swaglog import cloudlog
from openpilot.tools.corolla_sil import cruise_restart as cr, sim

EXTENSION = 1000  # 10 additional seconds for unresolved motion at the end of a trial
MODES = ("base", "pair", "path")
# The two cases in each pair have the same reported inputs but different geometry.
TWINS = (("empty", "blind"), ("far", "hidden"), ("roll8", "ghost"), ("reuse", "swap"))
STANDARD = ("still", "roll1", "roll8", "both150", "both250", "both350", "vision", "radar")
EXTRA = ("empty", "blind", "far", "hidden", "ghost", "cut", "move250", "move350", "reuse", "swap")
CASES = STANDARD + EXTRA


@dataclass(frozen=True)
class Reading:
  track: int
  radar: float
  speed: float
  camera: float
  motion: float

  def agrees(self):
    return (self.track >= 0 and np.isfinite((self.radar, self.speed, self.camera, self.motion)).all()
            and 0. < self.radar < 50. and 0. < self.camera < 50.
            and abs(self.radar-self.camera) <= .5 and abs(self.speed-self.motion) <= .75)


def read(rr, model):
  """Use only reported observations. No targets, trajectory IDs from labels or fault tags."""
  points = [p for p in rr.points if abs(p.yRel) <= 1.2 and p.dRel > 0.]
  if not points or not len(model.leadsV3):
    return None
  vision = model.leadsV3[0]
  if not (.5 <= vision.prob <= 1. and len(vision.x) and len(vision.y) and len(vision.v) and abs(vision.y[0]) <= 1.2):
    return None
  p = min(points, key=lambda p: p.dRel)
  return Reading(int(p.trackId), float(p.dRel), float(p.vRel), float(vision.x[0]-sim.RADAR_TO_CAMERA), float(vision.v[0]))


class Watch:
  """A planner may add a hold while stopped. It can never turn an existing stop into a go."""
  def __init__(self, mode):
    if mode not in (*MODES, "progress"):
      raise ValueError("Unknown offline comparison")
    self.mode = mode
    self.reset()

  def reset(self):
    self.anchor = self.previous = None
    self.streak = 0
    self.broken = False

  def step(self, available, stopped, signal):
    if not available or not stopped:
      self.reset()
      return False
    if signal is None or not signal.agrees():
      self.previous = None
      self.streak = 0
      return self.anchor is not None and self.mode != "base"
    if self.anchor is None:
      if signal.radar <= 8. and max(abs(signal.speed), abs(signal.motion)) <= .25:
        self.anchor = self.previous = signal
      return False
    last = self.previous
    if self.mode in ("path", "progress"):
      reference = last if last is not None else self.anchor
      jump = abs(signal.radar-reference.radar-.05*reference.speed)
      if signal.track != self.anchor.track or jump > .25:
        self.broken = True
    self.streak = self.streak+1 if last is not None and last.track == signal.track else 1
    self.previous = signal
    unconfirmed = self.mode == "progress" and min(signal.radar-self.anchor.radar, signal.camera-self.anchor.camera) < .8
    return self.mode != "base" and (self.broken or self.streak < 3 or unconfirmed)


def original(name):
  if name in STANDARD:
    return next(t for t in cr.cases() if t.name == name)
  if name not in EXTRA:
    raise ValueError("Unknown scene")
  if name.startswith("move"):
    return cr.Trial(name, 8, "both", int(name[-3:]))
  return cr.Trial(name)


class Loop(cr.Loop):
  def __init__(self, name, vehicle, kind, mode):
    super().__init__(original(name), kind, vehicle)
    self.name = name
    self.silent_from = None
    self.watch = Watch(mode)
    self.near, = self.sc.targets
    self.ghost, = original("roll8").scenario().targets
    self.extra = sim.Target(x0=31.5, appear_at=10.)
    if name in ("far", "hidden", "reuse", "swap"):
      self.sc.targets.append(self.extra)
    if name == "cut":
      self.sc.targets.append(sim.Target(x0=23.5, appear_at=12.))
    self.samples = []
    self.history = []
    self.reading = None
    self.ordinary = self.LoC.update
    self.hold = False

  def _frames(self, t):
    if self.car.frame == cr.START and self.name in ("empty", "far", "cut", "reuse"):
      self.sc.targets.remove(self.near)
    return super()._frames(t)

  def _perceive(self, t, v_ego, a_ego, states):
    i = self.car.frame
    if i >= cr.START:
      if self.name in ("blind", "hidden", "swap"):
        states = [s for s in states if s[0] is not self.near]
      if self.name in ("swap", "reuse"):
        self.track_ids[self.extra] = self.track_ids[self.near]
      if self.name == "ghost":
        # Feed the same moving target as roll8, leaving the original stopped target in collision scoring.
        if i == cr.START:
          self.track_ids[self.ghost] = self.track_ids[self.near]
          for bank in (self.radar_since, self.vision_since, self.vision_a_tau):
            bank[self.ghost] = bank[self.near]
        states = [(self.ghost, self.ghost.x0 + self.ghost.travelled(t)-self.car.plant.x, self.ghost.v(t))]
    if self.silent_from is not None and i >= self.silent_from:
      states = []
    radar, model = super()._perceive(t, v_ego, a_ego, states)
    self.reading = read(radar, model)
    self.samples.append((tuple((p.trackId, p.dRel, p.yRel, p.vRel) for p in radar.points), model.to_bytes()))
    model.clear_write_flag()
    return radar, model

  def decide(self, active, cs, target, stop, limits):
    # Never write back to output_should_stop. Its setter would advance the stock debounce twice.
    available = bool(active and cs.canValid and cs.cruiseState.enabled and not (cs.accFaulted or cs.brakePressed or cs.gasPressed))
    if not available or not cs.standstill:
      self.watch.reset()
      self.hold = False
    if self.car.frame % sim.MODEL_DECIMATION == 0:
      self.hold = self.watch.step(available, cs.standstill, self.reading)
    self.history.append((available, bool(cs.standstill), self.reading, bool(stop), self.hold))
    return self.ordinary(active, cs, target, stop or self.hold, limits)


def run(name, vehicle, mode, kind=1, *, silent_from=None, extend=False):
  if vehicle not in cr.PLANTS or kind not in (1, 2):
    raise ValueError("Unknown simulation parameters")
  with sim.isolated_params(), patch.object(cloudlog, "handlers", []):
    loop = Loop(name, vehicle, kind, mode)
    if extend:
      loop.sc.duration += EXTENSION/100.
    if silent_from is not None:
      if type(silent_from) is not int or silent_from % 5 or not cr.START <= silent_from < cr.END:
        raise ValueError("Expected a valid onset at a 20 Hz update")
      loop.silent_from = silent_from
    with loop.monitor, patch.object(loop.LoC, "update", loop.decide):
      result = loop.run()
  return result, loop
