"""Desktop counterfactuals of a lead braking after a denied retry. Exact in-step contact times."""
import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise, product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import traffic, traffic_delay, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_margin as model
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_reserve as reserve
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_probe_replay import read


@dataclass(frozen=True)
class Scene:
  room: int
  braking: int
  onset: float
  rear_lag: float
  delay: int

  def actors(self):
    return ((15., self.braking, self.onset-.5), (14., 7., self.onset-.5+self.rear_lag))


def distance(t, speed, brake, onset):
  if not brake:
    return speed*t
  after = np.maximum(0., t-onset)
  moving = np.minimum(after, speed/brake)
  return speed*(t-after+moving)-.5*brake*moving**2


def synthetic(scene):
  """Only position snapshots reach the simulator. Exact actor script is reserved for scoring."""
  count = 190 if scene.braking else 90
  t = (np.arange(count+16)-15)*.1
  data = np.zeros((4, len(t), 18))
  offsets = (0., scene.room+4.5, -gap.LENGTH-16., -gap.LENGTH-7.)
  for i, params in enumerate(((12., 0., 0.), *scene.actors(), (12., 0., 0.))):
    a = data[i]
    a[:, 0], a[:, 1] = i+1, np.arange(len(t))
    a[:, 13] = 2 if i == 3 else 1
    a[:, 4] = (a[:, 13]-.5)*gap.SPACING/traffic.FT
    a[:, 5] = (200.+offsets[i]+distance(t, *params))/traffic.FT
    a[:, 8:10] = np.array([4.5, 1.8])/traffic.FT
  history = data[0, 3:16, 5]*traffic.FT
  data = data.reshape(-1, 18)
  index = traffic_probe_launch.index(data)
  obs = []
  for j in range(count):
    k = j+5-scene.delay
    stamp = traffic_delay.Sample(k, k-2, k-5, scene.delay/10.)
    obs.append(gap.capture(data, *index, 15, 1, 2, stamp))
  origin = .5*gap.SPACING
  args = tuple(obs), origin, history, origin, 3.*origin
  if reserve.start(args).plans()["protected"] != "wait" or reserve.drive((tuple(obs[:60]), *args[1:]), "wait")[1] is not None:
    raise ValueError("Expected an abandoned request")
  return args


def root(s, v, a, interval):
  """Earliest nonpositive gap on a quadratic piece, including interior tangencies."""
  if s <= 1e-10:
    return 0.
  end = min(interval, max(0., -v/a)) if a > 0. else interval
  if s+v*end+.5*a*end**2 > 1e-10:
    return None
  lo = 0.
  for _ in range(45):
    mid = .5*(lo+end)
    if s+v*mid+.5*a*mid**2 > 0.:
      lo = mid
    else:
      end = mid
  return end


def first(trial, scene, front, *, chord=False):
  speed, brake, onset = scene.actors()[0 if front else 1]
  stop = onset+speed/brake if brake else np.inf
  sign, space = (1., scene.room) if front else (-1., 16.)
  times = np.arange(len(trial.y))*.1
  separations = space+sign*(distance(times, speed, brake, onset)-(trial.y-trial.y[0]))
  # A continuous gap with bounded second derivative deviates at most |g''|dt²/8 from its chord.
  bound = 0. if chord else (gap.BRAKE+brake)*.1**2/8.
  for k in np.flatnonzero(np.minimum(separations[:-1], separations[1:]) <= bound+1e-10):
    t = times[k]
    if chord:
      velocity = (separations[k+1]-separations[k])/.1
      entry = root(separations[k], velocity, 0., .1)
      if entry is not None:
        return float(t+entry)
      continue
    cuts = [t, *(v for v in (onset, stop) if t < v < times[k+1]), times[k+1]]
    s = separations[k]
    for left, right in pairwise(cuts):
      x = right-left
      speed_actor = max(0., speed-brake*max(0., left-onset))
      v = sign*(speed_actor-trial.speed[k]-trial.acceleration[k]*(left-t))
      a = sign*((-brake if onset <= left < stop else 0.)-trial.acceleration[k])
      entry = root(s, v, a, x)
      if entry is not None:
        return float(left+entry)
      s += v*x+.5*a*x**2
  return np.inf


def outcome(run, scene, *, chord=False):
  front = first(run.trial, scene, True, chord=chord)
  rear = first(run.trial, scene, False, chord=chord)
  t = min(front, rear)
  if np.isinf(t):
    return "O", len(run.spare)*.1
  return (f"2@{t+.5:.5f}n" if front <= rear else f"3@{t+.5:.5f}t"), t


def scenes():
  for age, braking, room in product((0, 3), (0, 4, 6, 8), range(16, 37, 2)):
    yield "legacy", Scene(room, braking, 3., 0., age), ((3, 3),)
  for age, start, rear_lag, room in product((0, 3, 6), (1.65, 2.75, 4.25), (0., 1.4, 2.4), (16, 22, 28, 34)):
    yield "offset", Scene(room, 8, start, rear_lag, age), ((3, 3), (6, 3), (6, 6))
  for age, room in product((0, 3, 6), (16, 22, 28, 34)):
    yield "strong", Scene(room, 10, 2.75, 0., age), ((3, 3),)


def run(reports):
  old = {(0 if r["timing"] == "fresh" else 3, int(r["lead_brake"]), int(r["gap_m"])): r
         for r in read(reports/"traffic_escape_stress.csv")}
  rows, counts = [], {}
  for family, scene, plans in scenes():
    args = synthetic(scene)
    cache = {}
    for lag, estimate in plans:
      row = {"family": family, "room": scene.room, "lead": scene.braking, "onset": scene.onset, "rear_lag": scene.rear_lag,
             "age": scene.delay, "lag": lag, "estimate": estimate}
      moving = []
      for mode in model.MODES:
        key = (lag, mode, estimate if mode not in model.BASE else 0)
        if key not in cache:
          trial = model.drive(args, mode, lag=lag, estimate=estimate)
          exact, end = outcome(trial, scene)
          linear, _ = outcome(trial, scene, chord=True)
          cache[key] = trial, exact, end, linear
        trial, code, end, linear = cache[key]
        if family == "legacy" and mode in model.BASE and linear != old[scene.delay, scene.braking, scene.room][mode+"_late"]:
          raise ValueError(f"Old contact mismatch {scene}, {mode}, {linear}")
        row[mode] = code
        unsettled = bool(scene.braking and code == "O" and trial.trial.speed[-1] > .05)
        if unsettled:
          moving.append(mode)
        before = np.arange(len(trial.spare))*.1 < end-probe.EPS
        tight = np.flatnonzero(before & (trial.spare < model.BUFFER))
        if mode not in model.BASE:
          row[mode+"_tight"] = None if not len(tight) else (5+int(tight[0]))/10.
          row[mode+"_init"] = trial.spare[reserve.RETRY]
        for delay in ("all", str(scene.delay)):
          stat = counts.setdefault((family, lag, estimate, delay, mode), Counter())
          stat.update(requests=1, unsettled=int(unsettled), head=int(code.endswith("n")), tail=int(code.endswith("t")), clear=int(code == "O"),
                      new=int(code != "O" and row["fixed"] == "O"), removed=int(code == "O" and row["fixed"] != "O"),
                      altered=int(code[-1] != linear[-1]), tight=int(bool(len(tight))), start=int(trial.spare[reserve.RETRY] < model.BUFFER),
                      limited=int(bool((before & trial.reduced).any())), hard=int(bool((trial.trial.acceleration[:-1][before] <= -2.5).any())))
      row["moving"] = "|".join(moving)
      rows.append(row)
    if len(rows) % 100 == 0:
      print(len(rows), flush=True)
  summary = [{"family": f, "lag": a, "estimate": b, "age": d, "mode": m, **s} for (f, a, b, d, m), s in sorted(counts.items())]
  return summary, rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  summary, rows = run(args.reports)
  write(args.out/"traffic_margin_stress.csv", summary)
  write(args.out/"traffic_margin_trials.csv", rows)


if __name__ == "__main__":
  main()
