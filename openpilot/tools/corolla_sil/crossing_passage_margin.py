"""Advance the pace change before a possible conflict. Offline timing experiment only."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import crossing_pace as pace, crossing_pace_envelope as envelope
from openpilot.tools.corolla_sil import crossing_passage as passage, moving_replay as replay


@dataclass(frozen=True)
class Entry(pace.Input):
  close: bool


class Live(pace.Live):
  def __init__(self, source, delay):
    super().__init__(source, "roll", delay)
    self.plan = replay.Virtual(((),)*(source.scene.end+1), False)

  def at(self, tick, distance):
    choices = super().at(tick, distance)
    j = tick//2-self.delay
    observed = self.frames[j].patches if j >= 0 else ()
    first = self.inputs[-1]
    close = first.pace and any(0. < p.line-distance <= 2. for p in observed)
    self.inputs[-1] = Entry(first.line, first.pace, close)
    return choices


def action(item, distance, speed, accel):
  original, stop = pace.action(item, distance, speed, accel)
  if item.close:
    if not item.pace:
      raise ValueError("Only modify an existing pacing interval")
    return min(original, max(-1., .6-speed)), stop
  return original, stop


def run(source, pair, *, forecast=action, observer=Live):
  plant, delay = pair
  live = observer(source, delay)

  def factory(plan, speed, vehicle):
    return pace.Loop(live, speed, vehicle, forecast)

  _, result, log = replay.execute(source.scene, live.plan, plant, loop_factory=factory)
  for j, d in enumerate(log):
    item = live.inputs[j]
    values = [result.cols[k][5*j] for k in ("x", "vEgo", "aEgo")]
    request, stop = forecast(item, *values)
    ordinary, flag = pace.action(item, *values)
    if request > ordinary or stop != flag or (request, stop, item.line, live.sent[j//2]) != (d.acceleration, d.stop, d.line, d.candidates):
      raise ValueError("Changed stop or inconsistent request")
  return live, (result, live.inputs)


def controls(pair):
  return {cm: run(passage.scene(cm, 0, "still", {}), pair)[1] for cm in passage.CM}


def conflict(result, pair, cm, speed):
  plant, delay = pair
  records = {}
  for start in envelope.STARTS:
    info = envelope.window.probe(result, plant, delay, cm, speed, start)
    info.update(envelope.check(result, plant, cm, info))
    records[start] = info
  return records


def spans(records):
  inside = [i for i in records if records[i]["lag"]]
  return len(inside), envelope.window.ranges(inside)


def onset(result, cm, delay):
  """Select challenge times using only the separate stationary control, never the moving trial."""
  x = result.cols["x"][::10]
  i = int(np.searchsorted(x, 18.+cm/100.-.45))
  if i >= len(x) or x[i] >= 18.+cm/100.:
    raise ValueError("No measured frame near the approach")
  return i-delay-1


def designs(pair, cm, stationary):
  """Use predeclared starts and a second phase aligned to the slower vehicle."""
  old = passage.NEAR[passage.PAIRS.index(pair)][passage.CM.index(cm)]
  aligned = onset(stationary, cm, pair[1])
  yield "still", 0, "still"
  for goal, start in (("fixed", old), ("later", old+10), ("aligned", aligned)):
    for kind in passage.WALK:
      yield goal, start, kind
  yield "one", old, "one"


def obtain(source, pair, archive, *, forecast=action, observer=Live):
  live = observer(source, pair[1])
  indexes = list(range(len(archive)))
  for j in range(2*source.scene.end+1):
    if not indexes:
      break
    live.at(j, archive[indexes[0]][0].cols["x"][5*j])
    indexes = [idx for idx in indexes if archive[idx][1][j] == live.inputs[j]]
  if indexes:
    idx = indexes[0]
  else:
    live, trace = run(source, pair, forecast=forecast, observer=observer)
    idx = len(archive)
    archive.append(trace)
  np.testing.assert_array_equal(archive[idx][0].cols["x"][::5], live.x)
  return idx, live


def batch(pair, waiting, mode, reuse=()):
  if mode not in ("roll", "margin"):
    raise ValueError("Unknown speed comparison")
  store = list(reuse) if mode == "roll" else list(waiting.values())
  cache, indexes, traces, cases = {}, {}, [], {}
  for cm in passage.CM:
    for group, start, kind in designs(pair, cm, waiting[cm][0]):
      source = passage.scene(cm, start, kind, cache)
      if mode == "roll":
        idx, live = passage.obtain(source, pair, "roll", "base", store)
      else:
        idx, live = obtain(source, pair, store)
      if idx not in indexes:
        indexes[idx] = len(traces)
        traces.append(store[idx])
        print(*pair, mode, len(traces), cm, group, start, kind, flush=True)
      cases[cm, group, start, kind] = indexes[idx], live.frames, live.sent
  return mode, traces, cases
