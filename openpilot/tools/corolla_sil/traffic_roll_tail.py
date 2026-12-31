"""Right-censoring check: keep the last assigned goal for two more recorded seconds. No new decisions."""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_delay, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_probe_replay as replay
from openpilot.tools.corolla_sil import traffic_roll as roll
from openpilot.tools.corolla_sil.road_eval import write

EXTRA = 20


@dataclass(frozen=True)
class End:
  previous: str
  final: str
  hit_s: float | None
  ids: tuple[int, ...]


def path(x, v, origin, target, changes):
  """Rebuild from time-stamped goals. A changed goal cannot affect an earlier segment."""
  if any(not 0 < j < probe.STEPS for j in changes) or tuple(sorted(set(changes))) != changes:
    raise ValueError("Invalid switch schedule")
  a, b, c = np.zeros((3, probe.STEPS+EXTRA+1))
  a[0], b[0] = x, v
  goal = target
  for j in range(len(a)-1):
    if j in changes:
      goal = origin if goal == target else target
    a[j+1], b[j+1], c[j] = probe.step(a[j], b[j], goal)
  return probe.Trace(a, b, c)


def evaluate(trace, original, tail, origin, target):
  def cut(start):
    return probe.Trace(*(s[start:start+probe.STEPS+1] for s in (trace.x, trace.vx, trace.ax)))

  previous = replay.assess(cut(0), original, origin, target)
  hit = previous.hits["base"]
  if hit is not None:
    return End("contact", "contact", .5+hit.time, hit.ids)
  if tail is None:
    return End(previous.finish, "unknown", None, ())
  # [2.5, 6.5] overlaps the already scored prefix. A new contact must occur strictly after 4.5.
  later = replay.assess(cut(EXTRA), tail, origin, target)
  hit = later.hits["base"]
  if hit is not None and hit.time <= 2.+probe.EPS:
    raise ValueError("Inconsistent overlap in shared scoring interval")
  return End(previous.finish, later.finish, 2.5+hit.time if hit else None, hit.ids if hit else ())


def compare(result, base):
  late = result.final == "contact" and result.previous != "contact"
  return Counter(requests=1, contact_45=int(result.previous == "contact"), unfinished_45=int(result.previous == "unfinished"),
                 unknown=int(result.final == "unknown"), contact_65=int(result.final == "contact"), later=int(late),
                 later_unfinished=int(late and result.previous == "unfinished"),
                 added=int(result.final == "contact" and base.final in ("origin", "target", "unfinished")),
                 removed=int(base.final == "contact" and result.final in ("origin", "target", "unfinished")),
                 target=int(result.final == "target"), origin=int(result.final == "origin"), unfinished=int(result.final == "unfinished"))


def against(trial, reference):
  if "unknown" in (trial.final, reference.final):
    raise ValueError("Missing coverage for fixed-goal comparison")
  now = trial.final == "contact"
  other = reference.final == "contact"
  return Counter(requests=1, contact_45=int(trial.previous == "contact"), contact_65=int(now), reference_65=int(other),
                 added=int(now and not other), removed=int(other and not now),
                 earlier=int(now and other and trial.hit_s < reference.hit_s-1e-9), new_actor=int(now and other and trial.ids != reference.ids),
                 reference_45=int(reference.previous == "contact"))


def verify(result, saved):
  if saved is None:
    # A case absent from the detailed report has no switch and no baseline contact in any mode.
    if result.previous == "contact":
      raise ValueError("Unreported contact")
  elif result.previous != saved["end"] or (result.previous == "contact" and
       (result.hit_s is None or round(result.hit_s, 5) != float(saved["hit_s"]) or "|".join(map(str, result.ids)) != saved["id"])):
    raise ValueError("Changed prior outcome")


def run(data, reports, source):
  order, offsets = traffic_probe_launch.index(data)
  requests = replay.read(reports/"traffic_probe_launch.csv")
  details = {(r["case"], r["timing"], r["initial"], r["mode"]): r for r in replay.read(source/"traffic_roll_cases.csv")}
  totals, examples, controls = {}, [], {}
  for number, (event, row) in enumerate(zip(traffic.events(data), requests, strict=True), 1):
    timings = [t for t in traffic_delay.TIMING if row[t] == "True"]
    if not timings:
      continue
    origin, target = ((lane-.5)*replay.SPACING for lane in (event.lane, event.target))
    x0 = float(data[event.anchor-15, 4]*traffic.FT)
    estimate = float(np.clip((x0-data[event.anchor-20, 4]*traffic.FT)/.5, -1.5, 1.5))
    before, interior = replay.scoring(data, order, offsets, event)
    tail = None
    scope = "truncated"
    last = event.anchor-15+probe.STEPS+EXTRA
    if last < len(data) and data[last, 0] == data[event.anchor, 0]:
      tail, covered = replay.scoring(data, order, offsets, replace(event, anchor=event.anchor+EXTRA))
      scope = "interior" if interior and covered else "edge"
    cache = {}
    for timing in timings:
      for initial, v in (("zero", 0.), ("estimated", estimate)):
        outcomes = {}
        for mode in (*roll.MODES, "stay", "commit"):
          saved = details.get((str(number), timing, initial, mode))
          changes = () if not saved or not saved["changes_s"] else tuple(round(float(t)*10.)-roll.START for t in saved["changes_s"].split("|"))
          goal = origin if mode == "stay" else target
          if (changes, v, goal) not in cache:
            cache[changes, v, goal] = evaluate(path(x0, v, origin, goal, changes), before, tail, origin, target)
          outcomes[mode] = cache[changes, v, goal]
          if mode in roll.MODES:
            verify(outcomes[mode], saved)
        fixed_goals = {name: outcomes.pop(name) for name in ("stay", "commit")}
        for ref, control in fixed_goals.items():
          for name in ("baseline", "quiet"):
            key = event.kind, timing, initial, name, ref
            controls.setdefault(key, Counter()).update(against(outcomes[name], control))
        base = outcomes["baseline"]
        for mode, result in outcomes.items():
          totals.setdefault((event.kind, scope, initial, mode), Counter()).update(compare(result, base))
        extra = event.kind == "change" and base.final == "contact" and fixed_goals["commit"].final != "contact"
        if extra or number in (126, 212, 364, 474) or len({r.final == "contact" for r in outcomes.values()}) > 1:
          example = {"case": number, "timing": timing, "initial": initial, "scope": scope}
          for mode, result in (outcomes | fixed_goals).items():
            example[mode] = result.final if result.hit_s is None else "|".join(map(str, result.ids))+f"@{result.hit_s:.5f}"
          examples.append(example)
  rows = [{"kind": k, "scope": s, "initial": v, "mode": m, **stats} for (k, s, v, m), stats in sorted(totals.items())]
  fixed = [{"kind": k, "timing": t, "initial": v, "mode": m, "reference": ref, **stats}
           for (k, t, v, m, ref), stats in sorted(controls.items())]
  return rows, examples, fixed


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True, help="Directory already containing traffic_roll_cases.csv")
  args = parser.parse_args()
  summary, cases, fixed = run(ngsim.load(args.path), args.reports, args.out)
  write(args.out/"traffic_roll_fixed.csv", fixed)
  write(args.out/"traffic_roll_tail.csv", summary)
  write(args.out/"traffic_roll_tail_cases.csv", cases)


if __name__ == "__main__":
  main()
