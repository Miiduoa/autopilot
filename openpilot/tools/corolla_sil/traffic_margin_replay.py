"""Recompute withheld US-101 trajectories. Compare front, rear and newly introduced third-party overlaps."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_delay, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_escape as prior
from openpilot.tools.corolla_sil import traffic_escape_replay as archive
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil import traffic_margin as model
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_reserve as reserve
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_probe_replay import read


def verify(record, mode, tick, score):
  key = mode[:2]+str(tick//10)
  have = score.ego, score.reference, score.pairs, int(score.edge), int(score.moved)
  old = record[key], record[key+"_ref"], record[key+"_pair"], int(record[key+"_edge"]), int(record[key+"_move"])
  if have != old:
    raise ValueError(f"Previous dynamics not identical {key}: {old} vs {have}")


def indicators(out, run, base):
  c = archive.metrics(out, base)
  mask = np.arange(len(run.spare))*.1 < out.end-probe.EPS
  active = run.reduced & mask
  unsafe = run.spare < model.BUFFER
  c.update(moved=int(out.moved), reduced=int(active.any()), tight=int(bool((mask & unsafe).any())),
           hard=int(bool((run.trial.acceleration[:-1][mask] <= -2.5).any())),
           sooner=int(out.conflict and base.conflict and out.end < base.end-probe.EPS),
           later=int(out.conflict and base.conflict and out.end > base.end+probe.EPS))
  return c


def describe(record, results, runs):
  row = {k: record[k] for k in ("case", "clock", "kind", "protected")}
  for mode in model.MODES[3:]:
    code = mode[:2]
    for t, outcome in results[mode].items():
      key = code+str(t//10)
      row[key] = outcome.ego
      row[key+"_ref"] = outcome.reference
      row[key+"_pair"] = outcome.pairs
      row[key+"_edge"] = int(outcome.edge)
    run = runs[mode]
    before = np.arange(len(run.reduced))*.1 < results[mode][prior.END].end-probe.EPS
    i = np.flatnonzero(before & run.reduced)
    row[code+"_s"] = None if not len(i) else (5+int(i[0]))/10.
    j = np.flatnonzero(before & (run.spare < model.BUFFER))
    row[code+"_tight"] = None if not len(j) else (5+int(j[0]))/10.
  return row


def run(data, reports):
  index = traffic_probe_launch.index(data)
  events = traffic.events(data)
  clocks = {name[0]: name for name in traffic_delay.TIMING}
  counts, cases = {}, []
  for record in read(reports/"traffic_escape_cases.csv"):
    event = events[int(record["case"])-1]
    timing = clocks[record["clock"]]
    args, _, world = replay.scenario(data, *index, event, timing)
    policy = "protected" if record["protected"] == "1" else "broad"
    plan = reserve.start(args).plans()[policy]
    if plan == "now" or record["broad"] != "1":
      raise ValueError("Different preselection")
    _, held, tick = reserve.solve(args, world, plan)
    if tick is not None:
      raise ValueError("Only rejected retries")
    longer, tracks = prior.extend(data, index, event, timing, args, world)
    runs, scores = {}, {}
    for mode in model.MODES:
      base, final, coupled = model.solve(longer, tracks, mode)
      runs[mode] = final
      if not np.array_equal(held.trial.y[:14], final.trial.y[:14]) or not np.array_equal(held.trial.lateral.x, final.trial.lateral.x[:61]):
        raise ValueError("Altered lateral choice or earlier position")
      scores[mode] = {n: prior.score(tracks, args[-2], base.trial, coupled, n) for n in archive.TICKS}
      if mode in model.BASE:
        for n, result in scores[mode].items():
          verify(record, mode, n, result)
    for group in archive.GROUPS:
      if record[group] == "0":
        continue
      for scope, n in (("held6", 60), ("held9", 90), ("inner9", 90)):
        if scope == "inner9" and any(s[n].edge for s in scores.values()):
          continue
        for mode in model.MODES:
          counters = indicators(scores[mode][n], runs[mode], scores["fixed"][n])
          counts.setdefault((event.kind, group, scope, mode), Counter()).update(counters)
    cases.append(describe(record, scores, runs))
    if len(cases) % 100 == 0:
      print(len(cases), flush=True)
  summary = [{"kind": k, "group": g, "scope": s, "mode": m, **c} for (k, g, s, m), c in sorted(counts.items())]
  return summary, cases


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  summary, cases = run(ngsim.load(args.path), args.reports)
  write(args.out/"traffic_margin.csv", summary)
  write(args.out/"traffic_margin_cases.csv", cases)


if __name__ == "__main__":
  main()
