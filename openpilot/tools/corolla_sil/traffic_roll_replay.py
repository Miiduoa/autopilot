"""Pair later and repeated returns with the previous US-101 request grid, no CAN or vehicle output."""
import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_delay, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_probe_replay as replay
from openpilot.tools.corolla_sil import traffic_roll as roll
from openpilot.tools.corolla_sil.road_eval import write


@dataclass(frozen=True)
class Outcome:
  motion: roll.Motion
  result: replay.Result
  changes: tuple[int, ...]
  flips: int
  while_active: bool
  after_settled: bool


def outcome(motion, result, warning, origin):
  hit = result.hits["base"]
  changes = roll.before_contact(motion, hit)
  p = motion.path
  active = any(warning[j+roll.START] for j in changes[1::2])
  settled = any(abs(p.x[j]-origin) <= .30 and abs(p.vx[j]) <= .30 for j in changes[1::2])
  return Outcome(motion, result, changes, roll.reversals(p, hit), active, settled)


def pair(out, base, warnings):
  hit = out.result.hits["base"]
  old = base.result.hits["base"]
  seq = out.changes
  return Counter(requests=1, contact=int(bool(hit)), added=int(hit is not None and old is None), removed=int(old is not None and hit is None),
                 new_actor=int(bool(hit and old and hit.ids != old.ids)), earlier=int(bool(hit and old and hit.time < old.time-probe.EPS)),
                 narrow=int(bool(out.result.hits["narrow"])), wide=int(bool(out.result.hits["wide"])),
                 target=int(out.result.finish == "target"), origin=int(out.result.finish == "origin"),
                 unfinished=int(out.result.finish == "unfinished"), late_warning=int(any(warnings[roll.START+1:21])),
                 post_warning=int(any(warnings[21:])), different=int(seq != base.changes),
                 returned=int(bool(seq)), resumed=int(len(seq) >= 2), repeated=int(len(seq) >= 3),
                 switches=len(seq), two_flips=int(out.flips >= 2),
                 rapid=int(any(b-a <= 5 for a, b in pairwise(seq))),
                 under_warning=int(out.while_active), after_settled=int(out.after_settled),
                 after_two=int(any(j+roll.START > 20 for j in seq)))


def details(number, kind, timing, initial, warning, group):
  if number != 212 and not any(out.result.hits["base"] or out.changes for out in group.values()):
    return
  common = {"case": number, "kind": kind, "timing": timing, "initial": initial,
            "warning": f"{sum(int(v) << j for j, v in enumerate(warning)):012x}"}
  for name, out in group.items():
    first = out.result.hits["base"]
    yield {**common, "mode": name, "changes_s": "|".join(str((j+roll.START)/10.) for j in out.changes),
           "flips": out.flips, "under_warning": int(out.while_active), "after_settled": int(out.after_settled),
           "hit_s": first.time+.5 if first else None, "id": "|".join(map(str, first.ids)) if first else None,
           "end": out.result.finish, "narrow": int(bool(out.result.hits["narrow"])), "wide": int(bool(out.result.hits["wide"]))}


def verify(group):
  """Check common state through, and common commands before, the first change in goal."""
  base = group["baseline"]
  for out in group.values():
    changes = set(base.motion.changes) ^ set(out.motion.changes)
    n = min(changes, default=roll.STEPS)
    for attr in ("x", "vx", "ax"):
      end = n+int(attr != "ax")
      if not np.array_equal(getattr(base.motion.path, attr)[:end], getattr(out.motion.path, attr)[:end]):
        raise ValueError("Premature path difference")
    if out.changes == base.changes and (out.result.hits["base"] != base.result.hits["base"] or out.result.finish != base.result.finish):
      raise ValueError("Post-contact changes cannot change scored results")


def prepare(event, row, data, order, offsets):
  """Only a prior active request can seed a synthetic trajectory. No reissue of a real request."""
  for timing in traffic_delay.TIMING:
    if row[timing] != "True":
      continue
    held = roll.warnings(data, order, offsets, event, timing)
    if int(row[timing+"_mask"], 16) != sum(int(v) << j for j, v in enumerate(held[:21])):
      raise ValueError("Changed original warning stream")
    yield timing, held


def run(data, reports):
  order, offsets = traffic_probe_launch.index(data)
  launches = replay.read(reports/"traffic_probe_launch.csv")
  events = traffic.events(data)
  if len(events) != 482:
    raise ValueError("Changed US-101 events")
  totals, examples = {}, []
  for number, (event, row) in enumerate(zip(events, launches, strict=True), 1):
    if row["case"] != str(number) or row["kind"] != event.kind:
      raise ValueError("Wrong original event")
    origin, target = ((lane-.5)*replay.SPACING for lane in (event.lane, event.target))
    x0, old = data[event.anchor-15, 4]*traffic.FT, data[event.anchor-20, 4]*traffic.FT
    speeds = (("zero", 0.), ("estimated", float(np.clip((x0-old)/.5, -1.5, 1.5))))
    truth, _ = replay.scoring(data, order, offsets, event)
    scored = {}
    for timing, held in prepare(event, row, data, order, offsets):
      predict = roll.predictor(data, order, offsets, event, timing)
      for initial, velocity in speeds:
        group = {}
        for name, mode in roll.MODES.items():
          motion = roll.roll(float(x0), velocity, origin, target, timing, held, predict, mode)
          key = velocity, motion.changes
          if key not in scored:
            scored[key] = replay.assess(motion.path, truth, origin, target)
          result = scored[key]
          if not np.array_equal(motion.path.x, result.trace.x):
            raise ValueError("Invalid path reuse")
          group[name] = outcome(motion, result, held, origin)
        verify(group)
        for name, out in group.items():
          totals.setdefault((event.kind, timing, initial, name), Counter()).update(pair(out, group["baseline"], held))
        examples.extend(details(number, event.kind, timing, initial, held, group))
    if number % 100 == 0:
      print(number, len(examples), flush=True)

  for initial, suffix in (("zero", ""), ("estimated", "_velocity")):
    for row in replay.read(reports/f"traffic_probe{suffix}.csv"):
      if row["mode"] == "clear" and row["scope"] == "all":
        summary = totals[row["kind"], row["timing"], initial, "baseline"]
        for attr in ("requests", "contact", "target", "origin", "unfinished", "narrow", "wide", "switched", "late"):
          if summary[{"switched": "returned", "late": "late_warning"}.get(attr, attr)] != int(row[attr]):
            raise ValueError(f"Changed original outcome {attr}")
  rows = [{"kind": k, "timing": t, "initial": v, "mode": name, **counts} for (k, t, v, name), counts in sorted(totals.items())]
  return rows, examples


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  rows, examples = run(ngsim.load(args.path), args.reports)
  write(args.out/"traffic_roll.csv", rows)
  write(args.out/"traffic_roll_cases.csv", examples)


if __name__ == "__main__":
  main()
