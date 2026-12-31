"""Two-way synthetic reaction sensitivity. Score primary and new neighboring contacts separately."""
import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_delay, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_follow as follow
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_response as model
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_gap_story import first_touch
from openpilot.tools.corolla_sil.traffic_probe_replay import read

NAMES = ("frozen", "coupled", "chain")
SELECTED = (26, 49, 212, 258, 335, 474)


@dataclass(frozen=True)
class Outcome:
  exchange: model.Exchange
  score: replay.Score
  active: dict[int, int]
  extra: dict[tuple[int, int], float]
  end: float  # earliest ego or newly introduced pair contact, from request

  @property
  def conflict(self):
    return self.score.hit is not None or bool(self.extra)


def assess(world, exchange, args, reference):
  score = (reference if exchange.trial is reference.trial and exchange.world is world else
           replay.score(exchange.trial, exchange.world, args[-2], args[-1]))
  stop = score.hit.time if score.hit else 6.
  active = {uid: j for uid, j in exchange.actions.items() if j*.1 < stop-probe.EPS}
  pairs = set()
  for uid in active:
    pairs.update(follow.secondary(exchange.world, uid, stop)-follow.secondary(world, uid, stop))
  times = {}
  for a, b in sorted(pairs):
    hit = first_touch(exchange.world, a, b, stop)
    if hit is None or first_touch(world, a, b, stop) is not None:
      raise ValueError("Scalar and vector secondary checks disagree")
    times[a, b] = hit-.5
  return Outcome(exchange, score, active, times, min([stop, *times.values()]))


def first(mask):
  changes = np.flatnonzero(mask)
  return int(changes[0]) if len(changes) else None


def effects(result, frozen):
  """Feedback effects relative to the old one-way trajectory until either first conflict."""
  e = result.exchange
  t, base = e.trial, frozen.exchange.trial
  end = min(result.end, frozen.end)
  before = np.arange(gap.COUNT)*.1 < end-probe.EPS
  m = int(before.sum())
  receipt = e.receipt if e.receipt is not None and e.receipt < m else None
  request = first(np.abs(t.demand[:m]-base.demand[:m]) > 1e-9)
  accel = first(np.abs(t.acceleration[:m]-base.acceleration[:m]) > 1e-9)
  lateral = first(np.abs(t.lateral.ax[:m]-base.lateral.ax[:m]) > 1e-9)
  return receipt, request, accel, lateral


def metrics(outcome, frozen, original):
  receipt, request, accel, lateral = effects(outcome, frozen)
  s = outcome.score
  earlier = outcome.end < (s.hit.time if s.hit else 6.)-probe.EPS
  secondary = any(uid in outcome.exchange.parents and tick*.1 < outcome.end-probe.EPS for uid, tick in outcome.active.items())
  return Counter(requests=1, reference=int(bool(original.hit)), contact=int(bool(s.hit)), nose=int(s.side == "nose"),
                 tail=int(s.side == "tail"), side=int(s.side == "side"), ambiguous=int(s.uncertain),
                 edge=int(s.edge), moved=int(bool(outcome.active)), removed=int(bool(original.hit) and not s.hit),
                 added=int(bool(s.hit) and not original.hit), extra_pair=int(bool(outcome.extra)),
                 trade=int(bool(original.hit) and not s.hit and bool(outcome.extra)), union=int(outcome.conflict),
                 pair_first=int(earlier), receipt=int(receipt is not None), command=int(request is not None),
                 applied=int(accel is not None), lateral=int(lateral is not None), indirect=int(secondary))


def compare(outcome, prior):
  both = outcome.conflict and prior.conflict
  return Counter(requests=1, before=int(prior.conflict), after=int(outcome.conflict),
                 added=int(outcome.conflict and not prior.conflict), removed=int(not outcome.conflict and prior.conflict),
                 earlier=int(both and outcome.end < prior.end-probe.EPS), later=int(both and outcome.end > prior.end+probe.EPS),
                 added_ego=int(bool(outcome.score.hit) and not prior.score.hit), removed_ego=int(not outcome.score.hit and bool(prior.score.hit)),
                 added_pair=int(bool(outcome.extra.keys()-prior.extra.keys())), removed_pair=int(bool(prior.extra.keys()-outcome.extra.keys())))


def stamp(t):
  return None if t is None else (5+t)/10.


def describe(group, case, kind, timing, motion, delay, pulse):
  frozen, coupled, chain = group
  if (not any(r.extra or any(j is not None for j in effects(r, frozen)[1:]) for r in group)
      and all(r.score.hit == frozen.score.hit for r in group)
      and not (case in SELECTED and motion == "guard" and pulse == 1.)):
    return
  row = {"case": case, "kind": kind, "timing": timing, "motion": motion, "delay": delay/10., "pulse": pulse}
  for name, r in zip(("f", "c", "p"), group, strict=True):
    row[name] = r.score.text()
    row[name+"_pair"] = "|".join(f"{a}-{b}@{t+.5:.5f}" for (a, b), t in r.extra.items())
  for name, r in (("c", coupled), ("p", chain)):
    for k, j in zip(("seen", "request", "applied", "turn"), effects(r, frozen), strict=True):
      row[name+"_"+k] = stamp(j)
  row["reactions"] = "|".join(f"{uid}<{chain.exchange.parents.get(uid, 'E')}@{stamp(j)}" for uid, j in sorted(chain.active.items()))
  row["edge"] = int(chain.score.edge)
  yield row


def verify(rows, reports):
  old = {(r["kind"], r["motion"], r["response_s"]): r for r in read(reports/"traffic_gap_follow.csv")}
  for r in rows:
    if r["mode"] == "frozen" and r["pulse"] == 1.:
      prior = old[r["kind"], r["motion"], str(r["delay"])]
      for key in ("requests", "reference", "contact", "moved", "removed", "added", "extra_pair", "trade"):
        if r[key] != int(prior[key]):
          raise ValueError(f"Prior one-way study does not match {key}: {r}")


def run(data, reports):
  index = traffic_probe_launch.index(data)
  requests = read(reports/"traffic_probe_launch.csv")
  evidence = {(int(r["case"]), r["timing"]): r for r in read(reports/"traffic_gap_cases.csv") if r["policy"] == "q"}
  totals, pairs, cases = {}, {}, []
  for number, (event, row) in enumerate(zip(traffic.events(data), requests, strict=True), 1):
    if row["kind"] != event.kind or number != int(row["case"]):
      raise ValueError("Wrong event index")
    for timing in traffic_delay.TIMING:
      if row[timing] != "True":
        continue
      args, _, world = replay.scenario(data, *index, event, timing)
      for name in ("guard", "lag"):
        base = gap.simulate(*args, "quiet", name)
        original = replay.score(base, world, args[-2], args[-1])
        prior = evidence.get((number, timing[0]))
        if (not prior and original.hit) or (prior and prior[replay.SHORT[name]] != original.text()):
          raise ValueError("Unchanged traffic result does not match")
        for delay, pulse in ([(3, 1.), (8, 1.), (3, .5)] if name == "guard" else [(3, 1.), (8, 1.)]):
          group = tuple(assess(world, e, args, original) for e in model.solve(args, world, base, name, delay, pulse=pulse))
          key = (event.kind, name, delay/10., pulse)
          for mode, out in zip(NAMES, group, strict=True):
            total = totals.setdefault((*key, mode), Counter())
            total.update(metrics(out, group[0], original))
            total["max_passes"] = max(total["max_passes"], out.exchange.passes)
          for a, b in ((1, 0), (2, 1), (2, 0)):
            after, before = group[a], group[b]
            for scope in ("all", "inner") if not after.score.edge and not before.score.edge else ("all",):
              pairs.setdefault((*key, NAMES[a], NAMES[b], scope), Counter()).update(compare(after, before))
          cases.extend(describe(group, number, event.kind, timing, name, delay, pulse))
    if number % 50 == 0:
      print(number, len(cases), flush=True)
  summary = [{"kind": k, "motion": m, "delay": d, "pulse": p, "mode": a, **t} for (k, m, d, p, a), t in sorted(totals.items())]
  verify(summary, reports)
  paired = [{"kind": k, "motion": m, "delay": d, "pulse": p, "mode": a, "vs": b, "scope": s, **t}
            for (k, m, d, p, a, b, s), t in sorted(pairs.items())]
  return summary, paired, cases


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  summary, pairs, cases = run(ngsim.load(args.path), args.reports)
  write(args.out/"traffic_response.csv", summary)
  write(args.out/"traffic_response_pairs.csv", pairs)
  write(args.out/"traffic_response_cases.csv", cases)


if __name__ == "__main__":
  main()
