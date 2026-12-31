"""One-way response sensitivity on frozen quiet trajectories. No feedback of these results into the ego trial."""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_delay, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_probe_replay import read

DT = probe.DT


def triggers(world, trial):
  """Each adjacent follower can react once to its current and 300 ms old gap. No selected crash IDs."""
  order = np.argsort(world.ids, kind="stable")
  a, b = order[:-3], order[3:]
  k = world.frame
  d = world.y-trial.y[k]
  rear = -traffic.LENGTH-d[b]
  closing = (d[b]-d[a])/.3
  valid = ((world.ids[a] == world.ids[b]) & (k[b]-k[a] == 3) & (rear >= 0.) & (closing > .5)
           & (rear-2.*closing <= 2.) & (abs(world.x[b]-trial.lateral.x[k[b]]) <= .5*(world.width[b]+probe.WIDTH)+.25))
  alert = {}
  for i in b[valid]:
    alert.setdefault(int(world.ids[i]), int(k[i]))
  return alert


def shift(world, alert, delay):
  """Superpose one bounded deceleration pulse on the other car's recorded progress, without adding reverse travel."""
  if delay not in (3, 8):
    raise ValueError("Unexpected response assumption")
  y, vy = world.y.copy(), world.vy.copy()
  active = {}
  for uid, tick in alert.items():
    rows = np.flatnonzero(world.ids == uid)
    if np.any(np.diff(world.frame[rows]) != 1):
      raise ValueError("Broken neighbor track")
    t = np.maximum(0., (world.frame[rows]-tick-delay)*DT)
    # 2 m/s^2 for one second, then preserve the resulting speed difference.
    loss = np.minimum(1., t)**2+2.*np.maximum(0., t-1.)
    adjustment = np.minimum(np.diff(loss), np.maximum(0., np.diff(y[rows])))
    if adjustment.any():
      y[rows[1:]] -= np.cumsum(adjustment)
      vy[rows[:-1]] -= adjustment/DT
      active[uid] = int(world.frame[rows[np.flatnonzero(adjustment)[0]]])
  return replace(world, y=y, vy=vy), active


def secondary(world, uid, end):
  """Pairs touching in the shared prefix, including track endpoints. Both cars are linear between observations."""
  body = np.flatnonzero(world.ids == uid)
  idx = world.frame-world.frame[body[0]]
  b = np.flatnonzero((idx >= 0) & (idx < len(body)) & (world.ids != uid) & (world.frame*DT <= end+probe.EPS))
  a = body[idx[b]]
  limit = np.minimum(end-world.frame[b]*DT, np.minimum(world.duration[a], world.duration[b]))
  half = .5*(world.width[a]+world.width[b])
  low, high = np.zeros_like(limit), limit
  for pos, v, left, right in ((world.x, world.vx, -half, half), (world.y, world.vy, -world.length[a], world.length[b])):
    delta = pos[b]-pos[a]
    dv = v[b]-v[a]
    rate = np.where(dv == 0., 1., dv)
    first = (left-delta)/rate
    last = (right-delta)/rate
    inside = (left <= delta+probe.EPS) & (delta <= right+probe.EPS)
    low = np.maximum(low, np.where(dv == 0., np.where(inside, 0., np.inf), np.minimum(first, last)))
    high = np.minimum(high, np.where(dv == 0., limit, np.maximum(first, last)))
  return {tuple(sorted((uid, int(actor)))) for actor in world.ids[b[low <= high+probe.EPS]]}


def compare(world, old, alerts, delay):
  altered, attempts = shift(world, alerts, delay)
  new = probe.overlap(old.trial.lateral, replay.relative(altered, old.trial.y))
  end = new.time if new is not None else 6.
  active = {uid: t for uid, t in attempts.items() if t*DT < end-probe.EPS}
  extra = set()
  for uid in active:
    extra.update(secondary(altered, uid, end)-secondary(world, uid, end))
  stats = Counter(requests=1, reference=int(bool(old.hit)), contact=int(bool(new)), moved=int(bool(active)),
                  removed=int(old.hit is not None and new is None), added=int(old.hit is None and new is not None),
                  earlier=int(bool(new and old.hit and new.time < old.hit.time-probe.EPS)),
                  other_id=int(bool(new and old.hit and new.ids != old.hit.ids)),
                  extra_pair=int(bool(extra)), trade=int(bool(extra) and old.hit is not None and new is None))
  return new, active, extra, stats


def run(data, reports, source):
  index = traffic_probe_launch.index(data)
  requests = read(reports/"traffic_probe_launch.csv")
  old = {(int(r["case"]), r["timing"]): r for r in read(source/"traffic_gap_cases.csv") if r["policy"] == "q"}
  totals, examples = {}, []
  for number, (event, row) in enumerate(zip(traffic.events(data), requests, strict=True), 1):
    for timing in traffic_delay.TIMING:
      if row[timing] != "True":
        continue
      args, _, world = replay.scenario(data, *index, event, timing)
      for name in ("coast", "guard", "lag"):
        baseline = replay.score(gap.simulate(*args, "quiet", name), world, args[-2], args[-1])
        prior = old.get((number, timing[0]))
        if (prior is None and baseline.hit) or (prior and baseline.text() != prior[replay.SHORT[name]]):
          raise ValueError("Changed frozen outcome")
        alerts = triggers(world, baseline.trial)
        for delay in (3, 8):
          hit, active, extra, stats = compare(world, baseline, alerts, delay)
          totals.setdefault((event.kind, name, delay), Counter()).update(stats)
          if extra or (name == "guard" and (baseline.hit or hit or number in (26, 39, 212, 474))):
            details = ";".join(f"{uid}@{(j+5)/10.}" for uid, j in sorted(active.items()))
            examples.append({"case": number, "timing": timing, "motion": name, "response_s": delay/10.,
                             "reference": baseline.text(), "action": details, "new_id": "|".join(map(str, hit.ids)) if hit else None,
                             "hit_s": hit.time+.5 if hit else None, "extra": "|".join(f"{a}-{b}" for a, b in sorted(extra))})
    if number % 100 == 0:
      print(number, flush=True)
  return [{"kind": k, "motion": m, "response_s": t/10., **counts} for (k, m, t), counts in sorted(totals.items())], examples


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True, help="Directory containing traffic_gap_cases.csv")
  args = parser.parse_args()
  summary, cases = run(ngsim.load(args.path), args.reports, args.out)
  write(args.out/"traffic_gap_follow.csv", summary)
  write(args.out/"traffic_gap_follow_cases.csv", cases)


if __name__ == "__main__":
  main()
