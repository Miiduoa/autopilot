"""Replay origin holds under uncertain actuation delay. Revalidate the original hold decision before scoring."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_delay, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_bracket as model
from openpilot.tools.corolla_sil import traffic_escape as prior
from openpilot.tools.corolla_sil import traffic_escape_replay as archive
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_follow as rear
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_reserve as reserve
from openpilot.tools.corolla_sil import traffic_response as response
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_probe_replay import read


def denied(args, obs, t):
  """Same first retry as the previous protected policy. Use this lag's own simulated history."""
  history, origin, target = args[-3:]
  j = reserve.RETRY

  def warning(s):
    current, old = (t.y[k] if k >= 0 else history[k-1] for k in (s.capture, s.old))
    return gap.warning(s, current, old)

  previous_seen = warning(obs[j-1])[0]
  seen, forecast = warning(obs[j])[:2]
  return previous_seen or seen or forecast or reserve.space(obs[j], t.y[j], t.speed[j], origin, target).veto


def solve(args, world, mode, lag):
  """Previous two-way traffic response model with the same 300 ms follower pulse delay."""
  base = model.drive(args, mode, lag)
  alarms = rear.triggers(world, base.trial)
  if not alarms:
    return base, base, response.Exchange(base.trial, world, {}, {}, {}, 0, None), args[0]
  earlier = 0
  for n in range(1, prior.END//4+3):
    moved, actions = rear.shift(world, alarms, 3)
    obs, first = prior.update(args[0], world, moved)
    final = base if first is None else model.drive((obs, *args[1:]), mode, lag)
    k = first if first is not None else prior.END
    response.verify_prefix(final.trial, base.trial, k, lag)
    if not np.array_equal(final.trial.y[:k+lag+1], base.trial.y[:k+lag+1]):
      raise ValueError("Premature interaction")
    revised = rear.triggers(world, final.trial)
    if revised == alarms:
      return base, final, response.Exchange(final.trial, moved, alarms, actions, {}, n, first), obs
    changed = min(min(alarms.get(u, prior.END+1), revised.get(u, prior.END+1))
                  for u in alarms.keys() | revised.keys() if alarms.get(u) != revised.get(u))
    if changed < earlier+4:
      raise ValueError("Noncausal response")
    earlier, alarms = changed, revised
  raise ValueError("Unstable simulation")


def case(args, world, lag, record):
  scores, trials = {}, {}
  for mode in model.MODES:
    base, final, exchange, obs = solve(args, world, mode, lag)
    if not denied(args, obs, final.trial) or not denied(args, args[0], base.trial):
      if lag == 3 or trials:
        raise ValueError("Changed held decision")
      return {}, {}
    trials[mode] = final
    if not np.array_equal(final.trial.y[:11+lag], trials["watch"].trial.y[:11+lag]):
      raise ValueError("Different origin before activation")
    scores[mode] = {tick: prior.score(world, args[-2], base.trial, exchange, tick) for tick in archive.TICKS}
    if mode == "watch" and lag == 3:
      for tick, s in scores[mode].items():
        key = "wa"+str(tick//10)
        if (s.ego, s.reference, s.pairs, str(int(s.edge))) != tuple(record[key+k] for k in ("", "_ref", "_pair", "_edge")):
          raise ValueError("Previous watch score changed")
  return scores, trials


def stamp(mask):
  i = np.flatnonzero(mask)
  return None if not len(i) else (int(i[0])+5)/10.


def describe(record, lag, scores, runs):
  row = {k: record[k] for k in ("case", "clock", "kind")}
  row["lag"], row["held"] = lag, int(bool(scores))
  for m in model.MODES:
    for n in archive.TICKS:
      code = m[0]+str(n//10)
      s = scores[m][n] if scores else None
      row[code] = s.ego if s else None
      row[code+"_ref"] = s.reference if s else None
      row[code+"_pair"] = s.pairs if s else None
      if n == prior.END:
        row[code+"_edge"] = int(s.edge) if s else None
  row["rear_s"] = row["changed_s"] = row["identified_s"] = None
  if scores:
    before = np.arange(prior.END)*.1 < scores["pair"][prior.END].end-probe.EPS
    p, q = runs["pair"], runs["infer"]
    row["rear_s"] = stamp(before & p.restored)
    row["identified_s"] = stamp(before & (np.arange(prior.END) >= 10) & (p.selected == lag))
    common = before & (np.arange(prior.END)*.1 < scores["infer"][prior.END].end-probe.EPS)
    row["changed_s"] = stamp(common & (np.abs(p.trial.acceleration[:-1]-q.trial.acceleration[:-1]) > 1e-9))
  return row


def run(data, reports):
  index = traffic_probe_launch.index(data)
  events = traffic.events(data)
  clocks = {name[0]: name for name in traffic_delay.TIMING}
  counts, cases = {}, []
  for record in read(reports/"traffic_margin_cases.csv"):
    if record["protected"] != "1":
      continue
    event = events[int(record["case"])-1]
    timing = clocks[record["clock"]]
    args, _, world = replay.scenario(data, *index, event, timing)
    if reserve.start(args).plans()["protected"] != "wait":
      raise ValueError("Changed launch")
    args, world = prior.extend(data, index, event, timing, args, world)
    for lag in (3, 6):
      scores, runs = case(args, world, lag, record)
      cases.append(describe(record, lag, scores, runs))
      if not scores:
        continue
      for scope, tick in (("held6", 60), ("held9", 90), ("inner9", 90)):
        if scope == "inner9" and any(s[tick].edge for s in scores.values()):
          continue
        for mode, timeline in scores.items():
          score, other = timeline[tick], scores["infer"][tick]
          tally = archive.metrics(score, scores["watch"][tick])
          tally.update(model.diagnostics(runs[mode], score.end, lag))
          tally.update(vs_infer_new=int(score.conflict and not other.conflict), vs_infer_lost=int(other.conflict and not score.conflict))
          counts.setdefault((event.kind, lag, scope, mode), Counter()).update(tally)
    if len(cases) % 50 == 0:
      print(len(cases), flush=True)
  summary = [{"kind": k, "lag": d, "scope": s, "mode": m, **c} for (k, d, s, m), c in sorted(counts.items())]
  return summary, cases


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  summary, cases = run(ngsim.load(args.path), args.reports)
  write(args.out/"traffic_bracket.csv", summary)
  write(args.out/"traffic_bracket_cases.csv", cases)


if __name__ == "__main__":
  main()
