"""Replay audits, first-contact scoring and timing of desktop-only restart experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_inward_score as old, crossing_pace as study
from openpilot.tools.corolla_sil import crossing_side_score, crossing_station_score as base
from openpilot.tools.corolla_sil import moving_clearance, moving_replay as replay, moving_trace, recovery_single

MODES = study.MODES
GRID = study.prior.old.GRID+study.EXTRA
PAIRS = tuple(product(("nominal", "slow"), (2, 5)))


def audit(mode, delay, trace, frames, sent):
  """Reconstruct the guard decisions independently of the new model and compare all 501 ticks."""
  result, steps = trace
  replay.validate(result)
  last = len(frames)-1
  if last not in (250, 350) or (len(sent), len(steps), len(result.t)) != (last+1, 2*last+1, 10*last+1):
    raise ValueError("Incomplete timeline")
  x, v, a = (result.cols[key][::5] for key in ("x", "vEgo", "aEgo"))
  plans, towards, away = old.reconstruct(frames, delay)
  guard = plans["guard"]
  received = [study.prior.EMPTY]*delay + frames[:-delay]
  edges = [max((p.line for p in data.patches), default=0.) for data in received]
  holds = set()
  if mode == "pause":
    for i in range(1, last+1):
      if 18. in guard[i-1] and 18. not in guard[i] and x[2*i] < min(18., edges[i]):
        holds.update(range(i, i+10))
  changes = []
  for j, item in enumerate(steps):
    i = j//2
    expected = set(guard[i])
    if i in holds:
      expected.add(18.)
    if sent[i] != tuple(sorted(expected)) or not set(plans["spread"][i]).issubset(expected):
      raise ValueError("A prior advisory changed")
    line = min((z for z in expected if z > x[j]), default=None)
    original = min((z for z in guard[i] if z > x[j]), default=None)
    if item.line != line or item.pace != (mode == "roll" and line is None and edges[i] > x[j]):
      raise ValueError("Incorrect forecast input")
    ref, stop = replay.forecast(x[j], v[j], a[j], original or 0., original is not None, None)
    requested, halted = study.action(item, x[j], v[j], a[j])
    if item.pace and (requested != min(ref, np.clip(1.-v[j], -1., .5)) or halted):
      raise ValueError("Pace exceeds its envelope")
    if (stop and not halted) or requested > ref+1e-12:
      raise ValueError("Weakened stop forecast")
    if (requested, halted) != (ref, stop):
      changes.append(j)
  return changes, towards, away


def paired(mode, trace, unchanged, changes):
  result, steps = trace
  base_result, choices = unchanged
  first = next((i for i, (a, b) in enumerate(zip(steps, choices, strict=True)) if a != b), None)
  if first is not None:
    if mode == "pause":
      if steps[first].line != 18.:
        raise ValueError("Unexpected pause")
    elif mode != "roll" or not steps[first].pace:
      raise ValueError("No ground for first input difference")
  j = changes[0] if changes else None
  recovery_single.check_prefix(result, base_result, None if j is None else j/20.)
  if j is not None and (first is None or first > j):
    raise ValueError("Unexplained action change")


def measure(name, mode, delay, trace, frames, sent, control, gt):
  result, steps = trace
  changes, towards, away = audit(mode, delay, trace, frames, sent)
  paired(mode, trace, control, changes)
  t, x, v = result.t, result.cols["x"], result.cols["v_true"]
  other = gt[gt[:, 1] == 2]
  edge = float(other[0, 8]-replay.BUMPER-.3)
  stats = replay.score(gt, result, -replay.BUMPER)
  end = stats["end_s"]
  gap = moving_clearance.closest(other, x+replay.BUMPER)
  if gap is None or (gap[0] == 0.) != stats["contact"] or (stats["contact"] and abs(gap[1]-end) > 1e-9):
    raise ValueError("Clearance disagrees with contact scoring")
  active = [j for j in changes if j/20. <= end+1e-10]
  approach = [j for j, item in enumerate(steps) if item.pace and j/20. <= end+1e-10]
  use = next((j for j, item in enumerate(steps) if item.line is not None and item.line > 18. and j/20. <= end+1e-10), None)
  tail = crossing_side_score.cross(t, x, edge+5.23, end)
  follow = base.stopping(result, end)
  data = {"result": base.outcome(stats, edge), "change_s": active[0]/20. if active else None, "changed": len(active),
          "paced": len(approach), "pace_kph": max((float(v[j*5])*3.6 for j in approach), default=None),
          "motion_s": old.first(towards, end), "outward_s": old.first(away, end), "use_s": use/20. if use is not None else None,
          "room_m": edge-float(x[5*use]) if use is not None else None, "use_kph": 3.6*float(v[5*use]) if use is not None else None,
          "start_s": stats["restart_s"], "stop2_s": follow["stop2_s"], "go2_s": follow["go2_s"], "decel": follow["decel"],
          "tail_s": tail, "contact_s": stats["contact_s"], "impact_kph": stats["impact_kph"], "gap_m": gap[0],
          "end_m": stats["advanced_m"]}
  if name in GRID and not name.endswith("_0") and stats["contact"]:
    when = int(name.split("_")[1])/10.+2.4
    if end < when-1e-9:
      raise ValueError("Contact before lateral overlap")
  return data


def before_motion(name, mode, delay, traces, records):
  """Verify matching control histories through the first possible changed observation."""
  idx, frames, sent = records[name, mode]
  prefix, onset = name.split("_")
  other, still, reports = records[prefix+"_0", mode]
  count = int(onset)+1
  if frames[:count] != still[:count] or sent[:count+delay] != reports[:count+delay]:
    raise ValueError("Future motion leaked into earlier returns")
  if traces[idx][1][:2*(count+delay)] != traces[other][1][:2*(count+delay)]:
    raise ValueError("Anticipated a changed input")
  recovery_single.check_prefix(traces[idx][0], traces[other][0], (count+delay)/10.)


def table(batch, root):
  plant, delay, traces, records = batch
  if (plant, delay) not in PAIRS or len(records) != len(study.CASES)*len(MODES):
    raise ValueError("Missing outcome")
  previous = {r["scene"]: r for r in bound_report.read(root/"crossing_inward.csv") if
              r["mode"] == "guard" and r["plant"] == plant and int(r["delay"]) == delay}
  if set(previous) != set(study.prior.CASES):
    raise ValueError("Incomplete reference")
  rows = []
  for name in study.CASES:
    gt = study.sensor(name, {}, {}).scene.gt
    control = traces[records[name, "guard"][0]]
    for mode in MODES:
      idx, frames, sent = records[name, mode]
      if name in GRID and not name.endswith("_0"):
        before_motion(name, mode, delay, traces, records)
      if name == "substitute" and records[name, mode] != records["reverse", mode]:
        raise ValueError("Different simulation for identical observations")
      row = measure(name, mode, delay, traces[idx], frames, sent, control, gt)
      if name in previous and mode == "guard":
        moving_trace.verify({k: v for k, v in row.items() if k in previous[name]}, previous.pop(name))
      rows.append({"plant": plant, "delay": delay, "scene": name, "mode": mode, "run": idx+1, **row})
  if previous:
    raise ValueError("Skipped reference")
  return rows


def repeat(batch):
  plant, delay, traces, records = batch
  if (plant, delay) not in (("nominal", 2), ("slow", 5)):
    return
  for name, mode in (("z240_145", "guard"), ("z240_145", "roll"), ("z300_155", "pause"), ("z540_0", "roll")):
    source = study.sensor(name, {}, {})
    idx, frames, sent = records[name, mode]
    if mode == "guard":
      live, (trial, lines) = study.prior.simulate(source, plant, mode, delay)
      inputs = [study.Input(line, False) for line in lines]
    else:
      live, (trial, inputs) = study.run(source, plant, mode, delay)
    result, choices = traces[idx]
    if (frames, sent, choices, result.sources) != (live.frames, live.sent, inputs, trial.sources):
      raise ValueError("Independent run changed")
    for key, values in result.cols.items():
      np.testing.assert_array_equal(values, trial.cols[key])


def write(batches, root, out):
  from openpilot.tools.corolla_sil import crossing_pace_window as window
  rows, times, examples = [], [], []
  for pair, batch in zip(PAIRS, batches, strict=True):
    if batch[:2] != pair:
      raise ValueError("Out of order")
    rows.extend(table(batch, root))
    repeat(batch)
    summary, witness = window.table(batch)
    times.extend(summary)
    examples.extend(witness)
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_pace.csv", rows)
  moving_trace.write(out/"crossing_pace_window.csv", times)
  moving_trace.write(out/"crossing_pace_examples.csv", examples)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
    write(pool.map(study.batch, PAIRS), args.reports, args.out)


if __name__ == "__main__":
  main()
