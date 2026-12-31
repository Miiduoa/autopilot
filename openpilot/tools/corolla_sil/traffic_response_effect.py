"""Explain the first changed longitudinal command under two-way response and whether it was applied."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_response as model
from openpilot.tools.corolla_sil import traffic_response_replay as study
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_probe_replay import read


def analyze(args, world, base, mode, delay, strength):
  original = replay.score(base, world, *args[-2:])
  left, right, _ = model.solve(args, world, base, mode, delay, chain=False, pulse=strength)
  frozen, coupled = (study.assess(world, e, args, original) for e in (left, right))
  seen, j, applied, _ = study.effects(coupled, frozen)
  if seen is None or j is None:
    raise ValueError("Expected changed demand")
  end = min(frozen.end, coupled.end)
  stop = int(np.count_nonzero(np.arange(gap.COUNT)*gap.DT < end-probe.EPS))
  t = right.trial
  due = j+(8 if mode == "lag" else 3)
  cause = "applied" if applied is not None else "late" if due >= stop else "limited"
  before, after = base.gaps[j], t.gaps[j]
  delta = np.abs(t.acceleration[:stop]-base.acceleration[:stop])
  stamp = study.stamp
  return {"seen": stamp(seen), "capture": stamp(args[0][j].capture), "command": stamp(j), "due": stamp(due),
          "applied": stamp(applied), "end": end+.5, "effect": cause,
          "original_hit": original.hit.time+.5 if original.hit else None,
          "after_original": int(bool(original.hit and original.hit.time <= j*gap.DT+probe.EPS)),
          "old_front": before.front_id, "new_front": after.front_id,
          "old_front_gap": before.front if before.front_id else None, "new_front_gap": after.front if after.front_id else None,
          "old_rear": before.rear_id, "new_rear": after.rear_id,
          "old_gap": before.rear if before.rear_id else None, "new_gap": after.rear if after.rear_id else None,
          "old_closing": before.catching if before.rear_id else None, "new_closing": after.catching if after.rear_id else None,
          "rear_limit_before": int(base.constrained[j]), "rear_limit_after": int(t.constrained[j]),
          "old_demand": float(base.demand[j]), "new_demand": float(t.demand[j]),
          "max_da": float(np.max(delta)), "max_dy": float(np.max(np.abs(t.y[:stop]-base.y[:stop]))),
          "result": coupled.score.text()}


def run(data, source):
  index = traffic_probe_launch.index(data)
  events = traffic.events(data)
  rows = []
  for row in read(source/"traffic_response_cases.csv"):
    if not row["c_request"]:
      continue
    num, timing, name = int(row["case"]), row["timing"], row["motion"]
    args, _, world = replay.scenario(data, *index, events[num-1], timing)
    base = gap.simulate(*args, "quiet", name)
    result = analyze(args, world, base, name, round(float(row["delay"])*10.), float(row["pulse"]))
    if float(row["c_request"]) != result["command"] or row["c_applied"] != ("" if result["applied"] is None else str(result["applied"])):
      raise ValueError("Changed replay")
    rows.append({**{k: row[k] for k in ("case", "kind", "timing", "motion", "delay", "pulse")}, **result})
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  write(args.out/"traffic_response_effect.csv", run(ngsim.load(args.path), args.out))


if __name__ == "__main__":
  main()
