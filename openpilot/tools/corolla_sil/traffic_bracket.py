"""Desk-only alternative after a failed lane attempt. No device interfaces or exported commands."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import traffic_escape as prior
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_margin as margin
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_reserve as reserve

LAGS = (3, 4, 5, 6)
MODES = ("watch", "range", "infer", "pair")


def plausible(candidates, k, speed, acceleration, applied, demand):
  """After observing step k, keep delays compatible with its measured response."""
  def expected(d):
    return gap.advance(0., speed, acceleration, demand[k-d] if k >= d else 0.)[2]
  return tuple(d for d in candidates if abs(expected(d)-applied) <= .04)


def rear_room(g, speed, acceleration, demand, candidate, delays):
  """Worst sampled rear clearance during 2 s of a held proposal and coasting follower."""
  if not np.isfinite(g.rear):
    return np.inf
  worst = g.rear
  follower = max(0., speed+g.catching)
  for d in delays:
    y, v, a = 0., speed, acceleration
    for k in range(20):
      y, v, a = gap.advance(y, v, a, demand[k-d] if k < d else candidate)
      worst = min(worst, g.rear+y-(k+1)*gap.DT*follower)
  return worst


@dataclass(frozen=True)
class Choice:
  value: float
  spare: float
  rear: float
  opposed: bool


def decide(mode, candidates, speed, acceleration, demand, proposed, fixed, lead, g):
  """The actual actuation lag is not an input to this comparison."""
  if mode not in MODES:
    raise ValueError("Unknown strategy")
  delays = (3,) if mode == "watch" else LAGS if mode == "range" else candidates or LAGS
  cap, spare = proposed, np.inf
  for d in delays:
    cap, space = margin.choose(speed, acceleration, demand[-d:], cap, lead.endpoint)
    spare = min(spare, space)
  rear = np.inf
  if mode == "pair" and cap < fixed-1e-9:
    rear = rear_room(g, speed, acceleration, demand, cap, delays)
  opposed = rear < 2.+.4*max(0., speed+g.catching)
  # The previous watch policy's fixed reference is the most the rear check may restore.
  if (mode == "watch" or opposed) and not lead.slowing and g.closing <= .5:
    cap = max(fixed, cap)
  return Choice(cap, spare, rear, bool(opposed))


@dataclass(frozen=True)
class Roll:
  trial: gap.Trial
  spare: np.ndarray
  opposed: np.ndarray
  restored: np.ndarray
  counts: np.ndarray
  selected: np.ndarray


def applied_index(j, lag, switch=None):
  """A growing delay holds the old command without ever playing commands backwards."""
  if switch is None or j < switch[0]:
    return j-lag
  k, new = switch
  return max(k-1-lag, j-new)


def drive(args, mode, lag, *, switch=None):
  """Plant lag and any unannounced change are used only for integration."""
  obs, x0, history, origin, _ = args
  if len(obs) <= reserve.RETRY or not 1 <= lag <= reserve.RETRY:
    raise ValueError("Unexpected trajectory")
  n = len(obs)
  if switch is not None and not (reserve.RETRY <= switch[0] < n and 1 <= switch[1] <= reserve.RETRY):
    raise ValueError("Unexpected queue change")
  path = probe.predict(x0, 0., origin, n)
  y, v, a, demand = np.zeros((4, n+1))
  y[0], v[0] = history[-1], max(0., (history[-1]-history[-6])/.5)
  limited, opposed, restored = np.zeros((3, n), dtype=bool)
  counts, selected = np.zeros((2, n), dtype=int)
  spare = np.full(n, np.inf)
  viewed = []
  candidates = LAGS
  for j, snap in enumerate(obs):
    if snap.capture > j or snap.old >= snap.capture:
      raise ValueError("Observation from the future")
    g = gap.neighbors(snap, y[j], v[j], path.x[j], path.vx[j], path.ax[j])
    viewed.append(g)
    previous = a[j-1] if j else 0.
    if j and mode in ("infer", "pair") and candidates:
      candidates = plausible(candidates, j-1, v[j-1], a[j-2] if j >= 2 else 0., previous, demand[:j])
    counts[j] = len(candidates)
    selected[j] = candidates[0] if len(candidates) == 1 else 0
    ref = v[0] if j < reserve.RETRY else prior.cruise("follow", g, v[j], v[0], snap.age)
    proposed, limited[j] = gap.request(g, v[j], ref, True)
    demand[j] = proposed
    if j >= reserve.RETRY:
      lead = margin.leader(snap, obs[j-1], g, y[j])
      fixed, _ = gap.request(g, v[j], v[0], True)
      result = decide(mode, candidates, v[j], previous, demand[:j], proposed, fixed, lead, g)
      demand[j], spare[j], opposed[j] = result.value, result.spare, result.opposed
      restored[j] = result.opposed and not lead.slowing and g.closing <= .5
    index = applied_index(j, lag, switch)
    y[j+1], v[j+1], a[j] = gap.advance(y[j], v[j], previous, demand[index] if index >= 0 else 0.)
  trial = gap.Trial(path, y, v, a, demand, limited, (), tuple(viewed))
  return Roll(trial, spare, opposed, restored, counts, selected)


def diagnostics(run, end, lag):
  before = np.arange(len(run.spare))*.1 < end-probe.EPS
  decision = before & (np.arange(len(before)) >= reserve.RETRY)
  return {"hard": int((run.trial.acceleration[:-1][before] <= -2.5).any()),
          "tight": int((run.spare[before] < margin.BUFFER).any()), "opposed": int(run.opposed[before].any()),
          "restored": int(run.restored[before].any()), "identified": int((run.selected[decision] == lag).any()),
          "wrong": int(((run.selected[decision] != lag) & (run.selected[decision] != 0)).any()),
          "fallback": int((run.counts[decision] == 0).any())}
