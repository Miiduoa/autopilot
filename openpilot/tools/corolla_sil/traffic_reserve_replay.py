"""Paired summaries of US-101 reserve variants. No vehicle interfaces."""
import argparse
from collections import Counter
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_delay, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_reserve as policy
from openpilot.tools.corolla_sil import traffic_response_replay as study
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_probe_replay import read


@dataclass(frozen=True)
class Result:
  before: replay.Score
  out: study.Outcome
  launch: int | None
  initial: bool
  crossed: bool
  followers: tuple[int, ...]
  helped: bool
  denied: str


def assess(args, world, plan):
  base, updated, launch = policy.solve(args, world, plan)
  origin, target = args[-2:]
  before = replay.score(base, world, origin, target)
  out = study.assess(world, updated, args, before)
  t = np.arange(len(updated.trial.y))*.1
  # Count only sampled center crossings up to the first conflict, and reactions starting strictly before it.
  crossed = bool(np.any(((updated.trial.lateral.x-origin)/(target-origin) >= .5) & (t <= out.end+probe.EPS)))
  initial = bool((updated.trial.lateral.x[0]-origin)/(target-origin) >= .5)
  participants = []
  if launch is not None and t[launch] < out.end-probe.EPS:
    for uid, step in out.active.items():
      if step*.1 >= out.end-probe.EPS:
        continue
      j = updated.alarms[uid]
      idx, = np.flatnonzero((world.ids == uid) & (world.frame == j))
      if j >= launch and abs(world.x[idx]-target) <= policy.gap.SPACING/2.:
        participants.append(uid)
  else:
    launch = None
  helped = bool(before.hit and not out.score.hit and set(before.hit.ids).intersection(participants))
  # When an actual new entry ended cleanly, withhold one responding target vehicle's pulse
  # at a time. Re-solve all other actors. Keep only first contacts with that very vehicle.
  denied = []
  if not out.conflict and crossed and not initial:
    for uid in sorted(participants):
      _, alt, _ = policy.solve(args, world, plan, exclude=uid)
      counter = study.assess(world, alt, args, before)
      hit = counter.score.hit
      if hit and uid in hit.ids and hit.time <= counter.end+probe.EPS:
        denied.append(f"{uid}@{hit.time+.5:.5f}")
  return Result(before, out, launch, initial, crossed, tuple(sorted(participants)), helped, "|".join(denied))


def metrics(result):
  r = result.out
  s = r.score
  return Counter(requests=1, now=int(result.launch == 0), delayed=int(result.launch == policy.RETRY), held=int(result.launch is None),
                 initial=int(result.initial), cross=int(result.crossed), entered=int(result.crossed and not result.initial),
                 target=int(not r.conflict and s.status == "T"), origin=int(not r.conflict and s.status == "O"),
                 open=int(not r.conflict and s.status == "U"), reference=int(bool(result.before.hit)), contact=int(bool(s.hit)),
                 nose=int(s.side == "nose"), tail=int(s.side == "tail"), side=int(s.side == "side"), ambiguous=int(s.uncertain),
                 edge=int(s.edge), extra_pair=int(bool(r.extra)), union=int(r.conflict), moved=int(bool(r.active)),
                 follower=int(bool(result.followers)), crossed_pulse=int(result.crossed and bool(result.followers)),
                 entered_pulse=int(result.crossed and not result.initial and bool(result.followers)),
                 eligible=int(result.crossed and not result.initial and bool(result.followers) and not r.conflict),
                 dependent=int(bool(result.denied)), helped=int(result.helped), clean=int(result.helped and not r.conflict))


def paired(kind, results, totals):
  for current, old in (("rear", "base"), ("third", "base"), ("retry", "base"), ("protected", "base"),
                       ("third", "rear"), ("retry", "third"), ("protected", "retry"), ("broad", "protected"), ("broad", "base")):
    a, b = results[current], results[old]
    counts = study.compare(a.out, b.out)
    am, bm = metrics(a), metrics(b)
    for key in ("reference", "target", "entered_pulse", "dependent", "helped"):
      counts["gain_"+key] = int(bool(am[key] and not bm[key]))
      counts["loss_"+key] = int(bool(bm[key] and not am[key]))
    for scope in ("all", "inner") if not a.out.score.edge and not b.out.score.edge else ("all",):
      totals.setdefault((kind, current, old, scope), Counter()).update(counts)


def describe(case, kind, timing, space, group):
  def finite(m):
    return round(m, 4) if isfinite(m) else None

  r = {"case": case, "kind": kind[0], "timing": timing[0], "rear": finite(space.rear), "third": finite(space.third),
       "source": finite(space.source), "f": space.follower, "b": space.behind, "veto": int(space.veto),
       "protected": int(space.veto and space.source >= 0.)}
  r.update(initial=int(group["now"].initial), wide_m=finite(space.wide), actor=space.actor, broad=int(space.plans()["broad"] == "wide"))
  for code in ("now", "stay", "wait", "wide"):
    v = group.get(code)
    r[code+"_ref"] = v.before.text() if v else None
    r[code] = v.out.score.text() if v else None
    r[code+"_pair"] = "|".join(f"{a}-{b}@{t+.5:.5f}" for (a, b), t in v.out.extra.items()) if v else None
    r[code+"_edge"] = int(v.out.score.edge) if v else None
    r[code+"_cross"] = int(v.crossed) if v else None
    r[code+"_pulse"] = "|".join(map(str, v.followers)) if v else None
    if code != "stay":
      r[code+"_deny"] = v.denied if v else None
    if code in ("wait", "wide"):
      r[code+"_retry"] = int(v.launch is not None) if v else None
  return r


def verify(summary, reports):
  for old in read(reports/"traffic_response.csv"):
    if (old["motion"], old["delay"], old["pulse"], old["mode"]) != ("guard", "0.3", "1.0", "coupled"):
      continue
    r = summary[old["kind"], "base", "all"]
    for key in ("requests", "reference", "contact", "nose", "tail", "side", "ambiguous", "edge", "extra_pair", "union", "moved"):
      if int(old[key]) != r[key]:
        raise ValueError(f"Baseline mismatch for {key}")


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
      space = policy.start(args)
      group = {k: assess(args, world, k) for k in sorted(set(space.plans().values()))}
      prior = evidence.get((number, timing[0]))
      original = group["now"].before
      if (not prior and original.hit) or (prior and prior["g"] != original.text()):
        raise ValueError("Baseline trial does not match")
      results = {mode: group[k] for mode, k in space.plans().items()}
      for mode, result in results.items():
        for clock in ("all", timing):
          totals.setdefault((event.kind, mode, clock), Counter()).update(metrics(result))
      paired(event.kind, results, pairs)
      cases.append(describe(number, event.kind, timing, space, group))
    if number % 100 == 0:
      print(number, len(cases), flush=True)
  verify(totals, reports)
  summary = [{"kind": k, "mode": m, "timing": a, **t} for (k, m, a), t in sorted(totals.items())]
  comparisons = [{"kind": k, "mode": m, "vs": v, "scope": a, **t} for (k, m, v, a), t in sorted(pairs.items())]
  return summary, comparisons, cases


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  summary, pairs, cases = run(ngsim.load(args.path), args.reports)
  write(args.out/"traffic_reserve.csv", summary)
  write(args.out/"traffic_reserve_pairs.csv", pairs)
  write(args.out/"traffic_reserve_cases.csv", cases)


if __name__ == "__main__":
  main()
