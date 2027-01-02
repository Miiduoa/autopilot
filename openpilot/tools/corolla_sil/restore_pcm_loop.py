"""Passive snapshots of the original desktop longitudinal controllers. Predictions only, no device interface."""
import numpy as np

from opendbc.car.toyota.carcontroller import CarController
from openpilot.tools.corolla_sil import crossing_restore as sim, moving_replay as replay

MODES = ("guard", "deep", "creep")


class Forecast:
  """Apply one extra upper bound to the synthetic prediction, preserving every existing stop flag."""
  def __init__(self, mode):
    if mode not in MODES:
      raise ValueError("Unknown desktop comparison")
    self.mode = mode
    self.previous_line = None
    self.release = None
    self.index = 0

  def __call__(self, item, distance, speed, accel):
    ordinary, stop = sim.cautious(item, distance, speed, accel)
    if self.release is None and self.previous_line is not None and item.line is None and speed < .5:
      self.release = self.index
    self.previous_line = item.line
    desired = ordinary
    if self.mode == "deep" and item.degraded:
      desired = min(desired, -3.)
    if self.mode == "creep" and self.release is not None and self.index-self.release < 80 and item.line is None:
      desired = min(desired, .50, max(-1., .60-speed))
    self.index += 1
    return desired, stop


class Observed(sim.study.pace.Loop):
  """At the next sensor tick read what the previous calculation left in the SIL instance."""
  def __init__(self, live, speed, plant, forecast):
    super().__init__(live, speed, plant, forecast)
    self.snapshots: list[dict] = []

  def snapshot(self):
    cc, long = self.CI.CC, self.LoC.pid
    if not isinstance(cc, CarController):
      raise TypeError("Expected Toyota desktop controller")
    self.snapshots.append({
      "model": float(self.log[-1].acceleration), "bias": float(self.planner.accel_boost.bias_filter.x),
      "long_i": float(long.i), "long_pd": float(long.p+long.d), "long_f": float(long.f),
      "limited": float(cc.prev_accel), "toyota_i": float(cc.long_pid.i), "toyota_pd": float(cc.long_pid.p+cc.long_pid.d),
      "toyota_f": float(cc.long_pid.f), "toyota_out": float(cc.long_pid.control), "before_pack": float(cc.accel),
      "hold": int(cc.standstill_hold.used or cc.standstill_hold.slipped), "filtered": float(cc.aego.x),
    })

  def _frames(self, t):
    if t > 0.:
      self.snapshot()
    return super()._frames(t)

  def _run(self):
    result = super()._run()
    self.snapshot()
    if len(self.snapshots) != len(result.t) or len(self.log) != 1+(len(result.t)-1)//5:
      raise ValueError("Incomplete longitudinal trace")
    for name in self.snapshots[0]:
      result.cols[name] = np.asarray([r[name] for r in self.snapshots])
    return result


def run(pair, cm, kind, start, length, mode, *, end=350):
  source = sim.study.scene(cm, start, kind, {})
  live = sim.Live(sim.Status(source, length), pair[1])
  live.plan = replay.Virtual(((),)*(end+1), False)
  forecast = Forecast(mode)
  with replay.isolated_params():
    loop = Observed(live, source.scene.speed, pair[0], forecast)
    result = loop.run()
  replay.validate(result)
  if len(result.t) != end*10+1 or len(live.inputs) != end*2+1:
    raise ValueError("Incorrect horizon")
  split = forecast.release
  for j, (item, decision) in enumerate(zip(live.inputs, loop.log, strict=True)):
    if not isinstance(item, sim.Item):
      raise TypeError("Expected a receipt status")
    x, v, a = (result.cols[k][j*5] for k in ("x", "vEgo", "aEgo"))
    base, stop = sim.cautious(item, x, v, a)
    changed = mode == "creep" and split is not None and split <= j < split+80 and item.line is None
    expected = (-3. if mode == "deep" and item.degraded else min(.5, max(-1., .6-v)) if changed else base)
    if ((decision.acceleration, decision.stop) != (min(base, expected), stop)
        or decision.line != item.line or decision.candidates != live.sent[j//2]):
      raise ValueError("Unexpected forecast change")
  return result, live.inputs, None if split is None else split/20.
