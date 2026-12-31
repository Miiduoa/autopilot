"""PC-only joint gap and lateral feedback on externally recorded US-101 traffic. No vehicle interface."""
from dataclasses import dataclass
from math import inf

import numpy as np

from openpilot.tools.corolla_sil import traffic_delay as td
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil.traffic import FT, LENGTH
from openpilot.tools.corolla_sil.traffic_probe_replay import SPACING, START

DT = probe.DT
COUNT = 60
BRAKE = 3.
LATERAL = ("commit", "quiet", "stay")
LONGITUDINAL = ("recorded", "coast", "front", "guard", "lag")


@dataclass(frozen=True)
class Frame:
  """Only non-ego vehicles from a delivered snapshot. Position refers to the front midpoint."""
  capture: int
  old: int
  age: float
  ids: np.ndarray
  x: np.ndarray
  y: np.ndarray
  vx: np.ndarray
  vy: np.ndarray
  known: np.ndarray
  width: np.ndarray
  length: np.ndarray
  # Time spans of potential target-lane occupancy for the legacy held indication.
  lane: np.ndarray
  enter: np.ndarray
  leave: np.ndarray


def sample(j, timing):
  if not 0 <= j < COUNT:
    raise ValueError("Outside the six-second clip")
  t = START+j
  if t <= 20:
    return td.clock(t, timing)
  latest = t-(0 if timing == "fresh" else 3)
  return td.Sample(latest, latest-2, latest-5, (t-latest)*DT)


def capture(data, order, offsets, frame, ego_id, target, stamp):
  """Index by source frame, never by any future ego position."""
  index = frame+stamp.latest-START
  rows = order[offsets[index]:offsets[index+1]]
  rows = rows[data[rows, 0] != ego_id]
  gap = stamp.latest-stamp.older
  previous = np.maximum(0, rows-gap)
  known = (rows >= gap) & (data[previous, 0] == data[rows, 0])
  x, y = (data[rows, 4:6]*FT).T
  vx, vy = np.zeros((2, len(rows)))
  vx[known], vy[known] = ((data[rows[known], 4:6]-data[previous[known], 4:6])*FT/(gap*DT)).T
  center = (target-.5)*SPACING
  past = data[previous[known], 4]*FT
  middle = data[rows[known]-(stamp.latest-stamp.recent), 4]*FT
  inward = np.zeros_like(known)
  inward[known] = ((past-middle)*(x[known]-center) > 0.) & ((middle-x[known])*(x[known]-center) > 0.)
  lane = data[rows, 13] == target
  # A lane-labelled object is relevant throughout the 2 s. For intrusion use the
  # interval where the center of an inward-moving object sweeps the lane.
  now = x+stamp.age*vx
  rate = np.where(inward, vx, 1.)
  start = (center-SPACING/2.-now)/rate
  end = (center+SPACING/2.-now)/rate
  enter = np.where(lane, 0., np.maximum(0., np.minimum(start, end)))
  leave = np.where(lane, 2., np.where(inward, np.minimum(2., np.maximum(start, end)), -1.))
  return Frame(stamp.latest-START, stamp.older-START, stamp.age, data[rows, 0].astype(int),
               now, y, vx, vy, known, data[rows, 9]*FT, data[rows, 8]*FT, lane, enter, leave)


def warning(obs, past_y, older_y):
  """Legacy target-side packet flag and two-second prediction using *simulated* ego history."""
  d = obs.y-past_y
  rate = np.where(obs.known, obs.vy-(past_y-older_y)/((obs.capture-obs.old)*DT), 0.)
  aligned = d+obs.age*rate
  low, high = -LENGTH-4., obs.length+2.
  observed = obs.lane & (low-1e-9 <= d) & (d <= high+1e-9)
  first = aligned+obs.enter*rate
  last = aligned+obs.leave*rate
  sweep = (obs.enter <= obs.leave) & (np.minimum(first, last) <= high+1e-9) & (np.maximum(first, last) >= low-1e-9)
  return bool(observed.any()), bool(sweep.any()), aligned, rate


def risk(x, vx, goal, obs, aligned, rate):
  """Re-estimate both paths exactly as in the 2 s rolling study, from this trajectory's own history."""
  steps = np.arange(20)
  i = np.tile(np.arange(len(rate)), len(steps))
  k = np.repeat(steps, len(rate))
  tracks = probe.Tracks(k, obs.ids[i], obs.x[i]+k*DT*obs.vx[i], aligned[i]+k*DT*rate[i],
                        obs.vx[i], rate[i], obs.width[i], obs.length[i], np.full(len(k), DT))
  return probe.overlap(probe.predict(x, vx, goal, 20), tracks, .25, 1.) is not None


@dataclass(frozen=True)
class Neighbors:
  front: float = inf
  closing: float = 0.
  rear: float = inf
  catching: float = 0.
  front_id: int | None = None
  rear_id: int | None = None


def neighbors(obs, y, speed, x, vx, ax):
  """Anonymous gap samples for bodies near this car now or after a short forward projection."""
  lateral = obs.x-x
  projected = lateral+.8*(obs.vx-vx)-.32*ax
  half = (probe.WIDTH+obs.width)*.5+.15
  keep = (np.minimum(lateral, projected) <= half) & (np.maximum(lateral, projected) >= -half)
  i = np.flatnonzero(keep)
  if not len(i):
    return Neighbors()
  # New tracks are assumed to move with ego until a velocity can be measured.
  other_v = np.where(obs.known[i], obs.vy[i], speed)
  distance = obs.y[i]+obs.age*other_v-y
  front = distance-obs.length[i]
  rear = -distance-LENGTH
  # Larger signed gap determines the side by longitudinal midpoint, even during overlap.
  a = int(np.argmin(np.where(front >= rear, front, inf)))
  b = int(np.argmin(np.where(front < rear, rear, inf)))
  ahead, behind = front[a] >= rear[a], front[b] < rear[b]
  return Neighbors(float(front[a]) if ahead else inf, float(speed-other_v[a]) if ahead else 0.,
                   float(rear[b]) if behind else inf, float(other_v[b]-speed) if behind else 0.,
                   int(obs.ids[i[a]]) if ahead else None, int(obs.ids[i[b]]) if behind else None)


def request(gaps, speed, cruise, rear_guard):
  """Research comparison only. No command is exported to real controllers."""
  cruise_term = min(1.2, .8*(cruise-speed))
  front_term = .22*(gaps.front-2.-1.1*speed)-.75*gaps.closing
  desired = max(-BRAKE, min(cruise_term, front_term))
  # Relax a discretionary slowdown, never request an increase above the original cruise target.
  limit = (rear_guard and desired < -.75 and gaps.rear-2.*max(gaps.catching, 0.) < 2.
           and gaps.front-2.*max(gaps.closing, 0.) >= 3.)
  return (-.75 if limit else desired), limit


def advance(y, speed, acceleration, desired):
  """One 100 ms interval. Do not allow a negative speed, even when the jerk bound would overshoot."""
  a = min(acceleration+.25, max(acceleration-.25, desired))
  a = max(a, -speed/DT)
  new = max(0., speed+DT*a)
  return y+.5*DT*(speed+new), new, a


@dataclass(frozen=True)
class Trial:
  lateral: probe.Trace
  y: np.ndarray
  speed: np.ndarray
  acceleration: np.ndarray
  demand: np.ndarray
  constrained: np.ndarray
  changes: tuple[int, ...]
  gaps: tuple[Neighbors, ...]


def simulate(obs, x0, history, origin, target, lateral, longitudinal, *, recorded=None, speed_history=5, speed_bias=0.):
  """Source ego data end at launch except for the explicitly exogenous 'recorded' control."""
  if len(obs) != COUNT or lateral not in LATERAL or longitudinal not in LONGITUDINAL:
    raise ValueError("Unsupported trial")
  if (longitudinal == "recorded") != (recorded is not None):
    raise ValueError("Only the recorded reference takes a prescribed future")
  x, vx, ax, y, speed, acceleration, demand = np.zeros((7, COUNT+1))
  x[0], y[0] = x0, history[-1]
  if speed_history not in (3, 5, 10) or speed_history >= len(history):
    raise ValueError("Invalid launch speed history")
  speed[0] = max(0., (history[-1]-history[-1-speed_history])/(speed_history*DT)+speed_bias)
  constrained = np.zeros(COUNT, dtype=bool)
  changes, viewed = [], []
  previous = False  # At launch the held indication is necessarily clear.
  support = 0
  back = lateral == "stay"
  lag = 8 if longitudinal == "lag" else 3
  for j, snap in enumerate(obs):
    if snap.capture > j or snap.old >= snap.capture:
      raise ValueError("Noncausal observation")
    if lateral == "quiet" and 0 < j < probe.STEPS and len(changes) < 2:
      if snap.capture <= obs[j-1].capture:
        raise ValueError("Expected distinct packets after launch")
      latest, old = (y[k] if k >= 0 else history[k-1] for k in (snap.capture, snap.old))
      seen, predicted, d, rate = warning(snap, latest, old)
      held = previous or seen or predicted
      previous = seen
      if not back:
        if held and (x[j]-origin)/(target-origin) < .5 and not risk(x[j], vx[j], origin, snap, d, rate):
          changes.append(j)
          back = True
      else:
        ready = not held and risk(x[j], vx[j], origin, snap, d, rate) and not risk(x[j], vx[j], target, snap, d, rate)
        support = support+1 if ready else 0
        if support >= 2:
          changes.append(j)
          back = False
    x[j+1], vx[j+1], ax[j] = probe.step(x[j], vx[j], origin if back else target)
    if recorded is not None:
      y[j+1] = recorded[j+1]
      speed[j+1] = (y[j+1]-y[j])/DT
    elif longitudinal == "coast":
      y[j+1], speed[j+1] = y[j]+DT*speed[j], speed[j]
    else:
      neighbor = neighbors(snap, y[j], speed[j], x[j], vx[j], ax[j])
      viewed.append(neighbor)
      demand[j], constrained[j] = request(neighbor, speed[j], speed[0], longitudinal != "front")
      delayed = demand[j-lag] if j >= lag else 0.
      y[j+1], speed[j+1], acceleration[j] = advance(y[j], speed[j], acceleration[j-1] if j else 0., delayed)
  return Trial(probe.Trace(x, vx, ax), y, speed, acceleration, demand, constrained, tuple(changes), tuple(viewed))
