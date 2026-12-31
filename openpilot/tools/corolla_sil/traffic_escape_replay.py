"""Compare stored and recomputed trials, including an extra three seconds for the same denied retries."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_delay, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_escape as model
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_reserve as reserve
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_probe_replay import read

GROUPS = ("protected", "broad")
SELECTED = (23, 49, 213, 258, 316, 335, 470)
TICKS = (gap.COUNT, model.END)


def archived(row, action):
  return model.Result(row[action+"_ref"], row[action], row[action+"_pair"], 6., bool(int(row[action+"_edge"])), False, False)


def verify(old, new):
  if (old.reference, old.ego, old.pairs, old.edge) != (new.reference, new.ego, new.pairs, new.edge):
    raise ValueError(f"Replay differs from previous trial {old} {new}")


def held(data, index, event, timing, row):
  # Rows with no new gate request keep their two previously scored trajectories.
  keys = {g for g in GROUPS if row[g] == "1"}
  if not keys:
    return (), {}, {}
  args, _, world = replay.scenario(data, *index, event, timing)
  plans = reserve.start(args).plans()
  if {g for g in GROUPS if plans[g] != "now"} != keys:
    raise ValueError("Changed gate decision")
  denied = []
  reference = None
  for name in sorted(keys):
    plan = plans[name]
    fixed, feedback, launch = reserve.solve(args, world, plan)
    if launch is None:
      if not np.array_equal(fixed.lateral.x, feedback.trial.lateral.x):
        raise ValueError("Source hold changed under feedback")
      denied.append(name)
      reference = feedback.trial
    elif row[plan+"_retry"] != "1":
      raise ValueError("Retry mismatch")
  if reference is None:
    return (), {}, {}
  longer, tracks = model.extend(data, index, event, timing, args, world)
  exchanges, outcomes = {}, {}
  for mode in model.MODES:
    base, coupled = model.solve(longer, tracks, mode)
    outcomes[mode] = {ticks: model.score(tracks, args[-2], base, coupled, ticks) for ticks in TICKS}
    exchanges[mode] = coupled
    n = gap.COUNT if mode == "fixed" else reserve.RETRY
    for attr, size in (("y", n+1), ("speed", n+1), ("demand", n), ("acceleration", n)):
      if not np.array_equal(getattr(reference, attr)[:size], getattr(coupled.trial, attr)[:size]):
        raise ValueError("Incorrect coupled prefix")
    if not np.array_equal(reference.lateral.x, coupled.trial.lateral.x[:gap.COUNT+1]):
      raise ValueError("Not an origin hold")
  for name in denied:
    verify(archived(row, plans[name]), outcomes["fixed"][gap.COUNT])
  return tuple(denied), exchanges, outcomes


def metrics(out, base):
  return Counter(requests=1, orig=int("@" in out.reference), contact=int(out.contact), tail=int(out.contact and out.ego.endswith("t")),
                 nose=int(out.contact and out.ego.endswith("n")), side=int(out.contact and out.ego.endswith("s")),
                 added_pair=int(bool(out.pairs)), union=int(out.conflict), edge=int(out.edge), ambiguous=int(out.uncertain),
                 target=int(out.ego == "T" and not out.pairs), origin=int(out.ego == "O" and not out.pairs),
                 open=int(out.ego == "U" and not out.pairs), added=int(out.conflict and not base.conflict),
                 removed=int(not out.conflict and base.conflict), new_ego=int(out.contact and not base.contact),
                 lost_ego=int(not out.contact and base.contact), new_ref=int("@" in out.reference and "@" not in base.reference),
                 lost_ref=int("@" not in out.reference and "@" in base.reference),
                 reliant=int("@" in out.reference and not out.conflict))


def first_change(new, old, end):
  idx = np.flatnonzero((np.abs(new-old) > 1e-9) & (np.arange(len(new))*.1 < end-probe.EPS))
  return int(idx[0]) if len(idx) else None


def describe(number, timing, kind, group, exchanges, outcomes):
  row = {"case": number, "clock": timing[0], "kind": kind[0], "protected": int("protected" in group), "broad": int("broad" in group)}
  ref = exchanges["fixed"].trial
  for m in model.MODES:
    now = exchanges[m].trial
    for ticks in TICKS:
      s = outcomes[m][ticks]
      code = m[:2]+str(ticks//10)
      row[code] = s.ego
      row[code+"_ref"] = s.reference
      row[code+"_pair"] = s.pairs
      row[code+"_edge"] = int(s.edge)
      row[code+"_move"] = int(s.moved)
    end = min(outcomes[m][model.END].end, outcomes["fixed"][model.END].end)
    if m != "fixed":
      k = first_change(now.acceleration, ref.acceleration, end)
      row[m+"_s"] = None if k is None else (5+k)/10.
  return row


def explain(number, timing, group, exchanges, outcomes):
  if number not in SELECTED and not any(v[model.END].conflict or v[gap.COUNT].conflict for v in outcomes.values()):
    return
  ref = exchanges["fixed"].trial
  for mode in model.MODES[1:]:
    current = exchanges[mode].trial
    end = min(outcomes[mode][model.END].end, outcomes["fixed"][model.END].end)
    k = first_change(current.demand, ref.demand, end)
    j = first_change(current.acceleration, ref.acceleration, end)
    if j is not None and (k is None or j < k+3):
      raise ValueError("Queue bypass")
    i = int(np.floor(10.*end+probe.EPS))
    if i < reserve.RETRY:
      continue
    at = k if k is not None else reserve.RETRY
    g = current.gaps[at]
    age = 0. if timing == "fresh" else .3
    yield {"case": number, "timing": timing, "scope": "both" if len(group) == 2 else group[0], "mode": mode,
           "request_s": None if k is None else (5+k)/10., "action_s": None if j is None else (5+j)/10., "sample_s": (5+at)/10.,
           "v": current.speed[at], "front": g.front_id, "room": None if g.front_id is None else g.front,
           "closing": g.closing, "spare": None if g.front_id is None else model.reserve_m(g, current.speed[at], age),
           "rear": g.rear_id, "margin": None if g.rear_id is None else g.rear, "catching": g.catching,
           "last_s": (i+5)/10., "gain_m": current.y[i]-ref.y[i], "delta_v": current.speed[i]-ref.speed[i],
           "base": outcomes["fixed"][model.END].ego, "ego": outcomes[mode][model.END].ego, "ref": outcomes[mode][model.END].reference}


def run(data, reports):
  index = traffic_probe_launch.index(data)
  cases, examples, counts = [], [], {}
  previous = read(reports/"traffic_reserve_cases.csv")
  events = traffic.events(data)
  clocks = {key[0]: key for key in traffic_delay.TIMING}
  for count, row in enumerate(previous, 1):
    number = int(row["case"])
    event = events[number-1]
    timing = clocks[row["timing"]]
    if event.kind[0] != row["kind"]:
      raise ValueError("Different event kind")
    group, exchanges, outcomes = held(data, index, event, timing, row)
    if group:
      cases.append(describe(number, timing, event.kind, group, exchanges, outcomes))
      examples.extend(explain(number, timing, group, exchanges, outcomes))
    for policy, code in zip(GROUPS, ("wait", "wide"), strict=True):
      prior = archived(row, code if row[policy] == "1" else "now")
      for mode in model.MODES:
        def add(scope, result, base, mode=mode, policy=policy, event=event):
          counts.setdefault((event.kind, policy, scope, mode), Counter()).update(metrics(result, base))
        if policy not in group:
          add("all6", prior, prior)
          continue
        short, long = (outcomes[mode][j] for j in TICKS)
        before, later = (outcomes["fixed"][j] for j in TICKS)
        add("all6", short, before)
        add("held6", short, before)
        add("held9", long, later)
        if all(not v[model.END].edge for v in outcomes.values()):
          add("inner9", long, later)
    if count % 200 == 0:
      print(count, len(cases), flush=True)
  for old in read(reports/"traffic_reserve.csv"):
    if old["timing"] != "all" or old["mode"] not in GROUPS:
      continue
    base = counts[old["kind"], old["mode"], "all6", "fixed"]
    for field in ("requests", "contact", "nose", "tail", "side", "edge", "union", "target", "origin", "open"):
      if base[field] != int(old[field]):
        raise ValueError(f"Old baseline mismatch {field}")
    if base["added_pair"] != int(old["extra_pair"]) or base["orig"] != int(old["reference"]):
      raise ValueError("Old response mismatch")
  summary = [{"kind": k, "policy": p, "scope": s, "mode": m, **t} for (k, p, s, m), t in sorted(counts.items())]
  return summary, cases, examples


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  summary, cases, examples = run(ngsim.load(args.path), args.reports)
  write(args.out/"traffic_escape.csv", summary)
  write(args.out/"traffic_escape_cases.csv", cases)
  write(args.out/"traffic_escape_examples.csv", examples)


if __name__ == "__main__":
  main()
