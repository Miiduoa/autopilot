"""Offline pre-launch reserve and one delayed attempt on already accepted synthetic US-101 requests."""
from dataclasses import dataclass
from math import inf

import numpy as np

from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_follow as follow
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_response as model

RETRY = 10


@dataclass(frozen=True)
class Space:
  rear: float = inf
  third: float = inf
  source: float = inf
  follower: int | None = None
  behind: int | None = None
  wide: float = inf
  actor: int | None = None

  @property
  def veto(self):
    return self.rear < 0. or self.third < 0.

  @property
  def wide_veto(self):
    return self.veto or self.wide < 0.

  def plans(self):
    return {"base": "now", "rear": "stay" if self.rear < 0. else "now",
            "third": "stay" if self.veto else "now", "retry": "wait" if self.veto else "now",
            "protected": "wait" if self.veto and self.source >= 0. else "now",
            "broad": "wide" if self.wide_veto and self.source >= 0. else "now"}


def space(obs, y, speed, origin, target):
  """Three-second straight-line gap lower bounds. No future samples or reaction labels."""
  v = np.where(obs.known, obs.vy, speed)
  d = obs.y+obs.age*v-y
  closing = 3.*(v-speed)
  front = d-obs.length+np.minimum(0., closing)
  rear = -d-gap.LENGTH-np.maximum(0., closing)
  source = np.abs(obs.x-origin) <= gap.SPACING/2.
  clearance = float(np.min(np.where(d > 0., front, rear)[source], initial=inf)-3.)
  near = np.flatnonzero((obs.lane | (np.abs(obs.x-target) <= gap.SPACING/2.)) & (d <= 0.))
  if not len(near):
    return Space(source=clearance)
  ordered = near[np.argsort(-d[near], kind="stable")]
  i = ordered[0]
  margin = float(rear[i]-2.-.45*max(v[i], 0.))
  third, uid, wide, actor = inf, None, inf, None
  if rear[i] < 2.+1.1*max(v[i], 0.):
    # Max displacement lost to a 1 s, -2 m/s² pulse after .3 s, then 1.7 s at a 2 m/s deficit.
    margins = d[i]-obs.length[i]-d-3.*np.maximum(0., v-v[i])-4.4-2.
    if len(ordered) >= 2:
      k = ordered[1]
      third, uid = float(margins[k]), int(obs.ids[k])
    # Stress a possible incursion by *any* nearby trailing vehicle, including another lane.
    options = np.flatnonzero((d < d[i]) & (np.abs(obs.x-obs.x[i]) <= 1.25*gap.SPACING))
    if len(options):
      k = options[np.argmin(margins[options])]
      wide, actor = float(margins[k]), int(obs.ids[k])
  return Space(margin, third, clearance, int(obs.ids[i]), uid, wide, actor)


def start(args):
  obs, _, history, origin, target = args
  return space(obs[0], history[-1], max(0., (history[-1]-history[-6])/.5), origin, target)


def drive(args, plan):
  """Until the single retry preserve every original-lane sample and pending longitudinal command."""
  if plan not in ("now", "stay", "wait", "wide"):
    raise ValueError("Unknown plan")
  obs, x0, history, origin, target = args
  if plan == "now":
    return gap.simulate(*args, "quiet", "guard"), 0
  if plan == "stay":
    return gap.simulate(*args, "stay", "guard"), None
  x, vx, ax, y, speed, acceleration, demand = np.zeros((7, gap.COUNT+1))
  limited = np.zeros(gap.COUNT, dtype=bool)
  x[0], y[0], speed[0] = x0, history[-1], max(0., (history[-1]-history[-6])/.5)
  changes, viewed = [], []
  previous, back = False, True
  launch = None
  support = 0
  for j, snap in enumerate(obs):
    if snap.capture > j or snap.old >= snap.capture:
      raise ValueError("Noncausal observation")
    if (j in (RETRY-1, RETRY) or (launch is not None and j < probe.STEPS)) and len(changes) < 2:
      if snap.capture <= obs[j-1].capture:
        raise ValueError("Expected distinct observations")
      latest, old = (y[k] if k >= 0 else history[k-1] for k in (snap.capture, snap.old))
      seen, predicted, d, rate = gap.warning(snap, latest, old)
      held = previous or seen or predicted
      previous = seen
      if j == RETRY:
        check = space(snap, y[j], speed[j], origin, target)
        if not held and not (check.wide_veto if plan == "wide" else check.veto):
          launch, back = j, False
      elif j > RETRY and not back:
        if held and (x[j]-origin)/(target-origin) < .5 and not gap.risk(x[j], vx[j], origin, snap, d, rate):
          changes.append(j)
          back = True
      elif j > RETRY:
        ready = not held and gap.risk(x[j], vx[j], origin, snap, d, rate) and not gap.risk(x[j], vx[j], target, snap, d, rate)
        support = support+1 if ready else 0
        if support >= 2:
          changes.append(j)
          back = False
    x[j+1], vx[j+1], ax[j] = probe.step(x[j], vx[j], origin if back else target)
    neighbor = gap.neighbors(snap, y[j], speed[j], x[j], vx[j], ax[j])
    viewed.append(neighbor)
    demand[j], limited[j] = gap.request(neighbor, speed[j], speed[0], True)
    y[j+1], speed[j+1], acceleration[j] = gap.advance(y[j], speed[j], acceleration[j-1] if j else 0., demand[j-3] if j >= 3 else 0.)
  return gap.Trial(probe.Trace(x, vx, ax), y, speed, acceleration, demand, limited, tuple(changes), tuple(viewed)), launch


def solve(args, world, plan, *, exclude=None):
  """Causal direct response, including feedback to the decision at 1 s. No tertiary pulses."""
  def reactions(vehicle):
    alarms = follow.triggers(world, vehicle)
    # Counterfactual analysis only. No selected ID enters a gap test or ego demand.
    if exclude is not None:
      alarms.pop(exclude, None)
    return alarms

  base, launch = drive(args, plan)
  alarms = reactions(base)
  if not alarms:
    return base, model.Exchange(base, world, alarms, {}, {}, 0, None), launch
  earlier = 0
  for n in range(1, 18):
    modified, actions = follow.shift(world, alarms, 3)
    packets, first = model.update(args[0], world, modified)
    trial, tick = (base, launch) if first is None else drive((packets, *args[1:]), plan)
    model.verify_prefix(trial, base, first, 3)
    updated = reactions(trial)
    if updated == alarms:
      return base, model.Exchange(trial, modified, alarms, actions, {}, n, first), tick
    changed = model.difference(alarms, updated)
    if changed is None or changed < earlier+4:
      raise ValueError("Noncausal response")
    earlier, alarms = changed, updated
  raise ValueError("Unstable response")
