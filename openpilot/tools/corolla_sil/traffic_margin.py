"""Offline comparison of single-step stopping margins on already denied virtual lane requests."""
from dataclasses import dataclass
from math import inf

import numpy as np

from openpilot.tools.corolla_sil import traffic_escape as prior
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_follow as rear
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_reserve as reserve
from openpilot.tools.corolla_sil import traffic_response as response

DT = gap.DT
LEAD = 8.
BUFFER = 2.
BASE = ("fixed", "follow", "brake")
MODES = (*BASE, "queue", "watch")


@dataclass(frozen=True)
class Lead:
  endpoint: float
  slowing: bool


def leader(snap, older, g, y):
  """Lower endpoint assuming noiseless longitudinal samples and a fixed lead with bounded braking."""
  if g.front_id is None:
    return Lead(inf, False)
  i, = np.flatnonzero(snap.ids == g.front_id)
  r = float(snap.y[i]-snap.length[i]-y)
  prior_id = np.flatnonzero(older.ids == g.front_id)
  if not len(prior_id) or older.capture >= snap.capture:
    return Lead(r, True)
  duration = (snap.capture-older.capture)*DT
  measured = float((snap.y[i]-older.y[prior_id[0]])/duration)
  slowest = max(0., measured-.5*LEAD*duration)
  # Raw capture distance, with no additional forward projection over the packet age.
  return Lead(r+slowest**2/(2.*LEAD), bool(snap.known[i] and measured < snap.vy[i]-.4))


def coast_queue(v, a, pending):
  s = 0.
  for u in pending:
    s, v, a = gap.advance(s, v, a, u)
  return s, v, a


def stopping(s, v, a, request):
  """One trial request, then maximum braking through the same rate and speed constraints."""
  s, v, a = gap.advance(s, v, a, request)
  while v > 0. and a > -gap.BRAKE:
    s, v, a = gap.advance(s, v, a, -gap.BRAKE)
  # Exact sum of full constant deceleration steps plus the clipped last step.
  n = int(v/(gap.BRAKE*DT))
  tail = max(0., v-n*gap.BRAKE*DT)
  return s+.5*DT*(n*(v+tail)+tail)


def choose(speed, acceleration, pending, proposed, available):
  """Return admissible request and spare if the earliest new demand were full braking."""
  if available == inf:
    return proposed, inf
  state = coast_queue(float(speed), float(acceleration), pending)
  best = available-stopping(*state, -gap.BRAKE)
  if best < BUFFER:
    return -gap.BRAKE, best
  if available-stopping(*state, proposed) >= BUFFER:
    return proposed, best
  lo, hi = -gap.BRAKE, proposed
  for _ in range(10):
    mid = .5*(lo+hi)
    if available-stopping(*state, mid) >= BUFFER:
      lo = mid
    else:
      hi = mid
  return lo, best


@dataclass(frozen=True)
class Run:
  trial: gap.Trial
  spare: np.ndarray
  reduced: np.ndarray


def drive(args, mode, *, lag=3, estimate=3):
  obs, x0, history, origin, _ = args
  if mode not in MODES or not 1 <= estimate <= reserve.RETRY or not 1 <= lag <= reserve.RETRY:
    raise ValueError("Unexpected experiment")
  n = len(obs)
  path = probe.predict(x0, 0., origin, n)
  y, v, a, demand = np.zeros((4, n+1))
  y[0], v[0] = history[-1], max(0., (history[-1]-history[-6])/.5)
  limited, reduced = np.zeros((2, n), dtype=bool)
  spare = np.full(n, inf)
  viewed = []
  for j, snap in enumerate(obs):
    if snap.capture > j or snap.old >= snap.capture:
      raise ValueError("Observation from the future")
    g = gap.neighbors(snap, y[j], v[j], path.x[j], path.vx[j], path.ax[j])
    viewed.append(g)
    previous = a[j-1] if j else 0.
    ref = v[0] if j < reserve.RETRY else prior.cruise(mode if mode in BASE else "follow", g, v[j], v[0], snap.age)
    proposed, limited[j] = gap.request(g, v[j], ref, True)
    demand[j] = proposed
    if j >= reserve.RETRY and mode not in BASE:
      lead = leader(snap, obs[j-1], g, y[j])
      cap, spare[j] = choose(v[j], previous, demand[j-estimate:j], proposed, lead.endpoint)
      if mode == "watch" and not lead.slowing and g.closing <= .5:
        # While nominally opening, limit only the extra pace above the old fixed reference.
        fixed, _ = gap.request(g, v[j], v[0], True)
        cap = max(cap, fixed)
      demand[j] = cap
      reduced[j] = cap < proposed-1e-9
    applied = demand[j-lag] if j >= lag else 0.
    y[j+1], v[j+1], a[j] = gap.advance(y[j], v[j], previous, applied)
  return Run(gap.Trial(path, y, v, a, demand, limited, (), tuple(viewed)), spare, reduced)


def solve(args, world, mode):
  """Resolve the prior two-way response model, retaining diagnostics of the converged response."""
  base = drive(args, mode)
  alarms = rear.triggers(world, base.trial)
  if not alarms:
    return base, base, response.Exchange(base.trial, world, {}, {}, {}, 0, None)
  earlier = 0
  for n in range(1, prior.END//4+3):
    moved, actions = rear.shift(world, alarms, 3)
    obs, first = prior.update(args[0], world, moved)
    trial = base if first is None else drive((obs, *args[1:]), mode)
    k = first if first is not None else prior.END
    response.verify_prefix(trial.trial, base.trial, k, 3)
    if not np.array_equal(trial.trial.y[:k+4], base.trial.y[:k+4]):
      raise ValueError("Premature interaction")
    revised = rear.triggers(world, trial.trial)
    if revised == alarms:
      return base, trial, response.Exchange(trial.trial, moved, alarms, actions, {}, n, first)
    changed = min(min(alarms.get(u, prior.END+1), revised.get(u, prior.END+1))
                  for u in alarms.keys() | revised.keys() if alarms.get(u) != revised.get(u))
    if changed < earlier+4:
      raise ValueError("Noncausal response")
    earlier, alarms = changed, revised
  raise ValueError("Unstable simulation")
