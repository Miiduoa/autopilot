"""PC-only rolling checks after the initial lane request in a recorded US-101 scene."""
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache

import numpy as np

from openpilot.tools.corolla_sil import traffic_delay as td
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_probe_replay as replay

START = replay.START
STEPS = probe.STEPS
LAST = START+STEPS-1  # 4.4 s, the beginning of the last scored interval
DT = probe.DT


@dataclass(frozen=True)
class Mode:
  last: int = LAST
  horizon: int = 20
  limit: int = 1
  confirmations: int = 1
  require_clear: bool = False


MODES = {
  "baseline": Mode(last=20),                # prior clear
  "extended": Mode(),
  "long": Mode(horizon=40),
  "short_roll": Mode(last=20, limit=STEPS),
  "repeat": Mode(limit=STEPS),
  "cap": Mode(limit=2),
  "confirm": Mode(limit=2, confirmations=2),
  "quiet": Mode(limit=2, confirmations=2, require_clear=True),
  "long_confirm": Mode(horizon=40, limit=2, confirmations=2),
}


def clock(tick: int, timing: str) -> td.Sample:
  if not 0 <= tick <= LAST:
    raise ValueError("Invalid 10 Hz observation time")
  if tick <= 20:
    return td.clock(tick, timing)
  # All three preceding frames and all velocity histories are past the dropout.
  ref = td.clock(20, timing)
  delta = tick-20
  return td.Sample(ref.latest+delta, ref.recent+delta, ref.older+delta, ref.age)


def warnings(data, order, offsets, event, timing):
  """Extend held at 10 Hz. Repeated views of a pre-drop sample are not distinct measurements."""
  result = []
  earlier = current = False
  last = None
  for tick in range(LAST+1):
    sample = clock(tick, timing)
    ego = event.anchor-20+sample.latest
    frame = int(data[ego, 1])
    rows = order[offsets[frame]:offsets[frame+1]]
    observed, _, _, aligned = td.warnings(data, ego, rows, event.target, sample)
    if last != sample.latest:
      earlier, current, last = current, observed, sample.latest
    elif current != observed:
      raise ValueError("Changed reading from repeated packet")
    result.append(bool(earlier or current or aligned))
  return tuple(result)


def packet(data, order, offsets, event, timing, step, horizon):
  """Extrapolate a single available snapshot for 2 or 4 s. No recorded future coordinates."""
  if not 0 <= step < STEPS or horizon not in (20, 40):
    raise ValueError("Invalid snapshot or horizon")
  shift = max(0, step+START-20)
  # Preserve the existing two-second alignment code by sliding its time origin after t=2.
  # The latest and historical samples in the shifted interval cannot be in the dropout.
  view = replay.observed(data, order, offsets, replace(event, anchor=event.anchor+shift), timing, step-shift)
  if horizon == 20:
    return view
  repeat = np.tile(np.arange(len(view.frame)), 2)
  advance = np.repeat([0., 2.], len(view.frame))
  return probe.Tracks(view.frame[repeat]+(advance*10).astype(int), view.ids[repeat],
                      view.x[repeat]+advance*view.vx[repeat], view.y[repeat]+advance*view.vy[repeat],
                      view.vx[repeat], view.vy[repeat], view.width[repeat], view.length[repeat], view.duration[repeat])


def predictor(data, order, offsets, event, timing):
  """Memoize only within one event, including receipt, horizon and actual simulated pose in the key."""
  @cache
  def snapshot(j, horizon):
    return packet(data, order, offsets, event, timing, j, horizon)

  @cache
  def risk(j, x, v, goal, horizon):
    return probe.overlap(probe.predict(x, v, goal, horizon), snapshot(j, horizon), .25, 1.)

  return risk


@dataclass(frozen=True)
class Motion:
  path: probe.Trace
  changes: tuple[int, ...]


def roll(x0: float, v0: float, origin: float, target: float, timing: str, warning: tuple[bool, ...],
         risk: Callable, mode: Mode) -> Motion:
  """Only synthetic lateral motion. First return matches the original test, then optional repeated checks."""
  if len(warning) != LAST+1 or warning[START] or origin == target:
    raise ValueError("Expected a previously issued request and distinct lanes")
  changes = []
  x, v, a = np.zeros((3, STEPS+1))
  x[0], v[0] = x0, v0
  back = False
  support = 0
  previous = None
  for j in range(STEPS):
    tick = j+START
    if 0 < j and tick <= mode.last and len(changes) < mode.limit:
      if not back:
        progress = (x[j]-origin)/(target-origin)
        if progress < .5 and warning[tick] and risk(j, x[j], v[j], origin, mode.horizon) is None:
          back, support, previous = True, 0, clock(tick, timing).latest
          changes.append(j)
      else:
        # Even a persistent original warning can disagree with the independent two-path forecast.
        ready = ((not mode.require_clear or not warning[tick]) and risk(j, x[j], v[j], origin, mode.horizon) is not None
                 and risk(j, x[j], v[j], target, mode.horizon) is None)
        capture = clock(tick, timing).latest
        if not ready:
          support = 0
        elif capture != previous:
          support += 1
        previous = capture
        if support >= mode.confirmations:
          changes.append(j)
          back = False
    x[j+1], v[j+1], a[j] = probe.step(x[j], v[j], origin if back else target)
  return Motion(probe.Trace(x, v, a, changes[0] if changes else None), tuple(changes))


def before_contact(motion: Motion, hit: probe.Hit | None):
  """No credit for choices at or after a first contact."""
  return tuple(j for j in motion.changes if hit is None or j*DT+probe.EPS < hit.time)


def reversals(path: probe.Trace, hit: probe.Hit | None):
  """Count opposite lateral speeds exceeding 0.15 m/s in magnitude, through the exact first hit."""
  speeds = path.vx
  if hit is not None:
    j = min(STEPS, int(hit.time/DT))
    last = speeds[j] + (hit.time-j*DT)*path.ax[j]
    speeds = np.r_[speeds[:j+1], last]
  significant = speeds[np.abs(speeds) > .15]
  return int(np.count_nonzero(np.diff(np.sign(significant))))
