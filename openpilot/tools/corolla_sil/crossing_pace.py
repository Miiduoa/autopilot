"""Desktop-only restart pacing with delayed anonymous returns, preserving the R41 stopping decisions."""
from dataclasses import dataclass
import math

import numpy as np

from openpilot.tools.corolla_sil import crossing_inward_sil as prior, moving_replay as replay

MODES = ("guard", "pause", "roll")
LINE = prior.old.rays.LINE
EXTRA = tuple(f"z{z}_{t}" for z in prior.old.OFFSETS for t in (155, 165))
CASES = prior.CASES+EXTRA
HOLD = 10  # receipts at 10 Hz, counted from the first missing 18 m request
REFERENCE = 1.  # m/s, synthetic forecast only


def sensor(name, cache, extra):
  if name in prior.CASES:
    return prior.Sensor(name, cache, extra)
  if name not in EXTRA:
    raise ValueError("Unknown challenge")
  source = prior.Sensor("z240_0", cache, extra)
  source.name = name
  source.raw = prior.old.corridor.Sweep(name, True)
  source.scene = prior.old.finish.Continued(source.raw).scene
  return source


@dataclass(frozen=True)
class Input:
  line: float | None
  pace: bool


class Live(prior.Live):
  """Only the positions received by this tick can delay resumption or alter a free forecast."""
  def __init__(self, source, mode, delay):
    if mode not in MODES:
      raise ValueError("Unknown pace study")
    super().__init__(source, "guard", delay)
    self.mode = mode
    self.was_waiting = False
    self.hold_until = -1
    self.inputs: list[Input] = []

  def at(self, tick, distance):
    previous = super().at(tick, distance)
    i = tick//2
    reading = self.frames[i-self.delay] if i >= self.delay else prior.EMPTY
    visible = any(p.line > distance for p in reading.patches)
    if tick % 2 == 0:
      waiting = LINE in previous
      if self.mode == "pause" and self.was_waiting and not waiting and visible and distance < LINE:
        self.hold_until = i+HOLD
      self.was_waiting = waiting
      if i < self.hold_until:
        self.sent[i] = tuple(sorted(set(previous) | {LINE}))
    candidates = self.sent[i]
    line = next((z for z in candidates if z > distance), None)
    self.inputs.append(Input(line, self.mode == "roll" and line is None and visible))
    return candidates


def action(item: Input, x, speed, accel):
  if not all(math.isfinite(v) for v in (x, speed, accel)):
    raise ValueError("Invalid simulation state")
  if item.line is not None and (item.pace or not math.isfinite(item.line) or item.line <= x):
    raise ValueError("A stop must take priority")
  desired, stop = replay.forecast(x, speed, accel, item.line or 0., item.line is not None, None)
  if item.pace:
    desired = min(desired, .50, max(-1., REFERENCE-speed))
  return desired, stop


class Loop(replay.Replay):
  def __init__(self, live, speed, plant, forecast=action):
    super().__init__(live.plan, speed, plant)
    self.live = live
    self.forecast = forecast

  def _perceive(self, t: float, v_ego: float, a_ego: float, states: list):
    x = self.car.plant.x
    choices = self.live.at(round(t*20.), x)
    item = self.live.inputs[-1]
    accel, stop = self.forecast(item, x, v_ego, a_ego)
    self.log.append(replay.Decision(choices, item.line, accel, stop))
    self.sc.e2e_accel = ([t], [accel])
    radar, model = replay.ClosedLoop._perceive(self, t, v_ego, a_ego, states)
    model.action.shouldStop = stop
    return radar, model


def run(source, plant, mode, delay, *, forecast=action):
  live = Live(source, mode, delay)

  if source.scene.end != prior.END:
    live.plan = replay.Virtual(((),)*(source.scene.end+1), False)

  def factory(plan, speed, plant):
    return Loop(live, speed, plant, forecast)

  _, result, log = replay.execute(source.scene, live.plan, plant, loop_factory=factory)
  for tick, d in enumerate(log):
    j = 5*tick
    cols = result.cols
    check = forecast(live.inputs[tick], cols["x"][j], cols["vEgo"][j], cols["aEgo"][j])
    if (d.acceleration, d.stop) != check or d.candidates != live.sent[tick//2]:
      raise ValueError("Different simulated perception")
  return live, (result, live.inputs)


def lookup(source, mode, delay, archive):
  live = Live(source, mode, delay)
  candidates = list(range(len(archive)))
  for j in range(2*source.scene.end+1):
    if not candidates:
      return None
    live.at(j, archive[candidates[0]][0].cols["x"][5*j])
    candidates = [i for i in candidates if archive[i][1][j] == live.inputs[j]]
  return (candidates[0], live) if candidates else None


def batch(pair, reuse=()):
  plant, delay = pair
  cache, extra, traces, ids, cases = {}, {}, [], {}, {}
  archive = [(result, [Input(z, False) for z in selected]) for result, selected in reuse]
  for name in CASES:
    source = sensor(name, cache, extra)
    for mode in MODES:
      found = lookup(source, mode, delay, archive)
      if found is None:
        live, data = run(source, plant, mode, delay)
        idx = len(archive)
        archive.append(data)
        print(plant, delay, len(archive)-len(reuse), name, mode, flush=True)
      else:
        idx, live = found
      if idx not in ids:
        ids[idx] = len(traces)
        traces.append(archive[idx])
      np.testing.assert_array_equal(archive[idx][0].cols["x"][::5], live.x)
      cases[name, mode] = ids[idx], live.frames, live.sent
  return plant, delay, traces, cases
