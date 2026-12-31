"""Offline extension after a rejected synthetic lane change. No vehicle interface."""
from dataclasses import dataclass, fields, replace
from math import isfinite

import numpy as np

from openpilot.tools.corolla_sil import traffic_delay
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_follow as follow
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_reserve as reserve
from openpilot.tools.corolla_sil import traffic_response as response
from openpilot.tools.corolla_sil.traffic_gap_story import first_touch

END = gap.COUNT+30
MODES = ("fixed", "pressure", "follow", "brake")


def extend(data, index, event, timing, args, world):
  """Add 30 more intervals. Retain source tracks independently of where the synthetic ego ends up."""
  order, offsets = index
  start = event.anchor-15
  uid, frame = data[start, 0], int(data[start, 1])
  if frame+END+1 >= len(offsets):
    raise ValueError("Clip beyond recording")
  obs = list(args[0])
  for j in range(gap.COUNT, END):
    age = 0 if timing == "fresh" else 3
    k = j+5-age
    stamp = traffic_delay.Sample(k, k-2, k-5, age*.1)
    obs.append(gap.capture(data, order, offsets, frame, uid, event.target, stamp))
  # Use the second half of another six-second window, aligned with the first window.
  tail = replay.truth(data, order, offsets, frame+30, uid)
  old, new = world.frame < gap.COUNT, tail.frame >= 30
  tail = replace(tail, frame=tail.frame+30)
  tracks = probe.Tracks(*(np.concatenate((getattr(world, f.name)[old], getattr(tail, f.name)[new])) for f in fields(world)))
  return (tuple(obs), *args[1:]), tracks


def reserve_m(g, speed, age):
  """A hypothetical stopping-distance difference, not a guarantee that either car brakes this way."""
  # The lead could have started braking at the capture. Undo its coast extrapolation.
  lead = max(0., speed-g.closing)
  ahead = g.front-age*lead+lead**2/(2.*8.)
  # Assume .3 s queue plus one update of positive demand. Then jerk down to -3 m/s².
  a, jerk, delay = 1.2, 2.5, .4
  ramp = (a+gap.BRAKE)/jerk
  v = speed+a*delay
  end = v+a*ramp-.5*jerk*ramp**2
  if end <= 0.:
    return -np.inf
  advance = speed*delay+.5*a*delay**2 + v*ramp+.5*a*ramp**2-jerk*ramp**3/6.+end**2/(2.*gap.BRAKE)
  return ahead-advance


def cruise(mode, g, speed, initial, age):
  """A speed reference for the simulated plant. Preserve the old front cap, actuator lag and jerk bound."""
  if mode not in MODES:
    raise ValueError("Bad mode")
  wanted = 2.+1.1*speed
  if mode == "fixed" or not isfinite(g.front) or g.front < wanted or g.closing >= 0.:
    return initial
  if mode == "pressure" and (g.catching <= .3 or g.rear-3.*g.catching >= wanted):
    return initial
  if mode == "brake" and reserve_m(g, speed, age) < 2.:
    return initial
  return max(initial, min(initial+3., speed-g.closing))


def drive(args, mode):
  """Only for origin holds. Do not change the rejected retry or the earlier queue."""
  obs, x0, history, origin, _ = args
  if len(obs) != END:
    raise ValueError("Wrong observation count")
  path = probe.predict(x0, 0., origin, END)
  y, speed, acceleration, demand = np.zeros((4, END+1))
  speed[0], y[0] = max(0., (history[-1]-history[-6])/.5), history[-1]
  limited = np.zeros(END, dtype=bool)
  viewed = []
  for j, snap in enumerate(obs):
    if snap.capture > j or snap.old >= snap.capture:
      raise ValueError("Noncausal observation")
    g = gap.neighbors(snap, y[j], speed[j], path.x[j], path.vx[j], path.ax[j])
    viewed.append(g)
    ref = speed[0] if j < reserve.RETRY else cruise(mode, g, speed[j], speed[0], snap.age)
    demand[j], limited[j] = gap.request(g, speed[j], ref, True)
    y[j+1], speed[j+1], acceleration[j] = gap.advance(y[j], speed[j], acceleration[j-1] if j else 0., demand[j-3] if j >= 3 else 0.)
  return gap.Trial(path, y, speed, acceleration, demand, limited, (), tuple(viewed))


def slice_tracks(world, first):
  part = (first <= world.frame) & (world.frame <= first+gap.COUNT)
  trimmed = probe.Tracks(*(getattr(world, f.name)[part] for f in fields(world)))
  return replace(trimmed, frame=trimmed.frame-first)


def update(obs, world, moved):
  """Use the original six-second packet updater on two overlapping windows without resetting loss."""
  head, a = response.update(obs[:gap.COUNT], slice_tracks(world, 0), slice_tracks(moved, 0))
  shift = END-gap.COUNT
  later = tuple(replace(s, capture=s.capture-shift, old=s.old-shift) for s in obs[shift:])
  keep = gap.COUNT-shift
  if any(s.old < 0 for s in later[keep:]):
    raise ValueError("Insufficient overlap")
  tail, b = response.update(later, slice_tracks(world, shift), slice_tracks(moved, shift))
  packets = head + tuple(replace(s, capture=s.capture+shift, old=s.old+shift) for s in tail[keep:])
  return packets, a if a is not None or b is None else shift+b


def solve(args, world, mode):
  """Same response pulse and 300 ms lag. A change in the schedule must advance by at least four ticks."""
  base = drive(args, mode)
  alarms = follow.triggers(world, base)
  if not alarms:
    return base, response.Exchange(base, world, {}, {}, {}, 0, None)
  previous = 0
  for n in range(1, END//4+3):
    moved, actions = follow.shift(world, alarms, 3)
    obs, first = update(args[0], world, moved)
    t = base if first is None else drive((obs, *args[1:]), mode)
    k = first if first is not None else END
    response.verify_prefix(t, base, k, 3)
    if not np.array_equal(t.y[:k+4], base.y[:k+4]):
      raise ValueError("Position changed before reception and lag")
    revised = follow.triggers(world, t)
    if revised == alarms:
      return base, response.Exchange(t, moved, alarms, actions, {}, n, first)
    changed = min(min(alarms.get(u, END+1), revised.get(u, END+1))
                  for u in alarms.keys() | revised.keys() if alarms.get(u) != revised.get(u))
    if changed < previous+4:
      raise ValueError("Noncausal response")
    previous, alarms = changed, revised
  raise ValueError("No stable response")


@dataclass(frozen=True)
class Result:
  reference: str
  ego: str
  pairs: str
  end: float
  edge: bool
  uncertain: bool
  moved: bool

  @property
  def contact(self):
    return "@" in self.ego

  @property
  def conflict(self):
    return self.contact or bool(self.pairs)


def contact(trial, world, ticks):
  relative = replay.relative(world, trial.y)
  hit = probe.overlap(trial.lateral, relative)
  if hit is None or hit.time > ticks*.1+probe.EPS:
    return "O", ticks*.1
  code = "|".join(map(str, hit.ids))+f"@{hit.time+.5:.5f}"+replay.face(hit, relative)[0]
  return code, hit.time


def score(world, origin, before, e, ticks):
  if ticks not in (gap.COUNT, END):
    raise ValueError("Unexpected horizon")
  t = e.trial
  if abs(t.lateral.x[ticks]-origin) > .3 or abs(t.lateral.vx[ticks]) > .3:
    raise ValueError("Origin hold did not settle")
  ref, _ = contact(before, world, ticks)
  ego, stop = contact(t, e.world, ticks)
  active = [uid for uid, k in e.actions.items() if k*.1 < stop-probe.EPS]
  pairs = set()
  for uid in active:
    pairs.update(follow.secondary(e.world, uid, stop)-follow.secondary(world, uid, stop))
  codes = []
  end = stop
  for a, b in sorted(pairs):
    when = first_touch(e.world, a, b, stop)
    if when is None or first_touch(world, a, b, stop) is not None:
      raise ValueError("Neighbor contact mismatch")
    codes.append(f"{a}-{b}@{when:.5f}")
    end = min(end, when-.5)
  edge = np.any((t.y[:ticks+1] < 90.) | (t.y[:ticks+1] > 530.))
  bound = gap.BRAKE*gap.DT**2/8.
  alternative = probe.overlap(t.lateral, replay.relative(e.world, t.y), 0., bound if ego == "O" else -bound)
  uncertain = (alternative is not None and alternative.time <= ticks*.1+probe.EPS) != (ego != "O")
  return Result(ref, ego, "|".join(codes), end, bool(edge), uncertain, bool(active))
