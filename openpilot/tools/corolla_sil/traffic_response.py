"""PC-only delayed US-101 response model. Reuse the previous ego trial and follower pulse unchanged."""
from dataclasses import dataclass, replace

import numpy as np

from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_follow as follow
from openpilot.tools.corolla_sil import traffic_probe as probe

DT = probe.DT


@dataclass(frozen=True)
class Exchange:
  trial: gap.Trial
  world: probe.Tracks
  # Alarm and actual first interval with reduced displacement, indexed by recorded actor.
  alarms: dict[int, int]
  actions: dict[int, int]
  parents: dict[int, int]
  passes: int
  receipt: int | None


def update(obs, original, modified):
  """Subtract distance lost by the time of capture from each delivered position, including its history."""
  if not np.array_equal(original.ids, modified.ids) or not np.array_equal(original.frame, modified.frame):
    raise ValueError("Changed tracks")
  loss = original.y-modified.y
  if not np.any(loss):
    return obs, None
  # Only IDs with changed trajectories get a column. Before launch and before an action their loss is zero.
  affected = np.unique(original.ids[loss != 0.])
  history = np.zeros((gap.COUNT+1, len(affected)))
  for i, uid in enumerate(affected):
    mask = original.ids == uid
    history[original.frame[mask], i] = loss[mask]
  packets = list(obs)
  first = None
  for j, snap in enumerate(obs):
    if snap.capture > j or snap.old >= snap.capture:
      raise ValueError("Noncausal snapshot")
    if snap.capture < 0:
      continue
    amounts = history[snap.capture]
    if not amounts.any():
      continue
    row, col = np.nonzero(snap.ids[:, None] == affected)
    if not len(row) or not amounts[col].any():
      continue
    y, vy = snap.y.copy(), snap.vy.copy()
    y[row] -= amounts[col]
    prior = history[snap.old, col] if snap.old >= 0 else 0.
    rate = (amounts[col]-prior)/((snap.capture-snap.old)*DT)
    vy[row] -= np.where(snap.known[row], rate, 0.)
    packets[j] = replace(snap, y=y, vy=vy)
    if first is None:
      first = j
  return tuple(packets), first


def ahead(world, leader):
  """Map the current and 300 ms old position of each overlapping track to the named leader's timestamps."""
  k = world.frame
  ids = world.ids
  rows = np.flatnonzero(ids == leader)
  if np.any(np.diff(k[rows]) != 1):
    raise ValueError("Broken leader history")
  order = np.argsort(ids, kind="stable")
  old, current = order[:-3], order[3:]
  known = ((ids[current] != leader) & (ids[current] == ids[old]) & (k[current]-k[old] == 3)
           & (k[old] >= k[rows[0]]) & (k[current] <= k[rows[-1]]))
  old, current = old[known], current[known]
  lead = rows[k[current]-k[rows[0]]]
  prior = rows[k[old]-k[rows[0]]]
  adjacent = np.abs(world.x[lead]-world.x[current]) <= (world.width[current]+world.width[lead])*.5+.25
  return lead[adjacent], prior[adjacent], current[adjacent], old[adjacent]


def cascade(world, adjusted, actions, direct):
  """Model one response per car. A new threat must first appear behind a reacting leader."""
  alarms, parents = direct.copy(), {}
  for uid in sorted(actions):
    lead, prior, tail, old = ahead(world, uid)

    def threat(y, lead=lead, prior=prior, tail=tail, old=old):
      # Until its first response the following car still follows the original record.
      rear = y[lead]-world.length[lead]-world.y[tail]
      before = y[prior]-world.length[prior]-world.y[old]
      closing = (before-rear)/.3
      return (rear >= 0.) & (closing > .5) & (rear-2.*closing <= 2.)

    fresh = threat(adjusted.y) & ~threat(world.y)
    for i in tail[fresh]:
      t, actor = int(world.frame[i]), int(world.ids[i])
      if t < alarms.get(actor, gap.COUNT+1):
        alarms[actor], parents[actor] = t, uid
  return alarms, parents


def difference(left, right):
  """Earliest changed action in two schedules. No assumptions about later observations."""
  return min((min(left.get(k, gap.COUNT+1), right.get(k, gap.COUNT+1))
              for k in left.keys() | right.keys() if left.get(k) != right.get(k)), default=None)


def verify_prefix(trial, base, first, lag):
  # A delivered frame can change the lateral action immediately. Longitudinal application has a queue.
  i = first if first is not None else gap.COUNT
  j = min(gap.COUNT, i+lag)
  for current, old, length in ((trial.y, base.y, j+1), (trial.speed, base.speed, j+1),
                               (trial.acceleration, base.acceleration, j), (trial.demand, base.demand, i),
                               (trial.lateral.x, base.lateral.x, i+1), (trial.lateral.ax, base.lateral.ax, i)):
    if not np.array_equal(current[:length], old[:length]):
      raise ValueError("Future response influenced an earlier step")


def solve(args, world, base, longitudinal, delay, *, chain=True, pulse=1.):
  """Resolve the causal recurrence. Each new pass can affect only a strictly later block of the clip."""
  if longitudinal not in ("guard", "lag") or delay not in (3, 8) or not 0. < pulse <= 1.:
    raise ValueError("Unexpected trial")
  alarms = follow.triggers(world, base)
  unchanged = Exchange(base, world, alarms, {}, {}, 0, None)
  if not alarms:
    return unchanged, unchanged, unchanged
  previous = 0
  frozen = direct = None
  for n in range(1, 2*gap.COUNT//(delay+1)+3):
    modified, actions = follow.shift(world, alarms, delay)
    if pulse != 1.:
      modified = replace(modified, y=world.y+pulse*(modified.y-world.y), vy=world.vy+pulse*(modified.vy-world.vy))
    packets, first = update(args[0], world, modified)
    if n == 1:
      frozen = Exchange(base, modified, alarms, actions, {}, 0, None)
    trial = base if first is None else gap.simulate(packets, *args[1:], "quiet", longitudinal)
    verify_prefix(trial, base, first, 8 if longitudinal == "lag" else 3)
    next_direct = follow.triggers(world, trial)
    # First solve without propagation, keeping the same initial conditions.
    if direct is None:
      if next_direct == alarms:
        direct = Exchange(trial, modified, alarms, actions, {}, n, first)
        if not chain:
          assert frozen is not None
          return frozen, direct, direct
        previous = 0  # changes introduced by a *different* model start a new causal comparison
      else:
        new = difference(alarms, next_direct)
        if new is None or new < previous+delay+1:
          raise ValueError("Noncausal direct iteration")
        previous, alarms = new, next_direct
        continue
    updated, parents = cascade(world, modified, actions, next_direct)
    if updated == alarms:
      assert frozen is not None
      return frozen, direct, Exchange(trial, modified, alarms, actions, parents, n, first)
    new = difference(alarms, updated)
    if new is None or new < previous+delay+1:
      raise ValueError("Noncausal propagation")
    previous, alarms = new, updated
  raise ValueError("Response schedule failed to stabilize")
