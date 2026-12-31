"""Independent receipt reconstruction, full-body first contact and paired checks on desktop SIL."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_inward as policy, crossing_inward_sil as sim
from openpilot.tools.corolla_sil import crossing_side_score, crossing_station_score as prev
from openpilot.tools.corolla_sil import moving_clearance, moving_replay as replay, moving_trace, recovery_single


def reconstruct(frames, delay):
  """Rebuild from a timeline of distances. Look only at windows ending at the receipt."""
  received = [sim.EMPTY]*delay+frames[:-delay]
  veto = sim.old.sil.audit([f.original.original for f in frames], "margin", delay)
  prior, zone, pulse, guard = [], [], [], []
  towards, away = [], []
  patches = [{p.key: p.radius for p in f.patches} for f in received]
  for i, (item, flag) in enumerate(zip(received, veto, strict=True)):
    positions = {sim.old.rays.LINE} if flag else set()
    positions.update(l for l in (item.original.optical, item.original.corners) if l is not None)
    prior.append(tuple(sorted(positions)))
    zone.append(tuple(sorted(positions.union(line for _, line in patches[i]))))
    incoming, retreat = set(), set()
    for key, x in patches[i].items():
      for dt in range(1, min(3, i)+1):
        history = patches[i-dt:i+1]
        if any(key not in p for p in history):
          continue
        window = [p[key] for p in history]
        if max(abs(a-b) for a, b in pairwise(window)) > .50:
          continue
        if window[0]-x >= dt*.10-1e-9:
          incoming.add(key)
        if dt == 3 and x >= 3.30 and x-window[0] >= .30-1e-9:
          retreat.add(key)
    towards.append(incoming)
    away.append(retreat-incoming)
    for result, first in ((pulse, max(0, i-3)), (guard, 0)):
      candidates = set(positions)
      for j in range(first, i+1):
        for key in towards[j]:
          if all(key not in released for released in away[j:i+1]):
            candidates.add(key[1])
      result.append(tuple(sorted(candidates)))
  return {"spread": prior, "zone": zone, "pulse": pulse, "guard": guard}, towards, away


def audit(mode, delay, trace, frames, sent):
  result, choices = trace
  replay.validate(result)
  if not (len(frames) == len(sent) == sim.END+1 and len(result.t) == 10*sim.END+1 and len(choices) == 2*sim.END+1):
    raise ValueError("Incomplete simulation")
  plans, towards, away = reconstruct(frames, delay)
  if sent != plans[mode]:
    raise ValueError("Different candidates in receipt audit")
  for i, (x, choice) in enumerate(zip(result.cols["x"][::5], choices, strict=True)):
    if not set(plans["spread"][i//2]).issubset(sent[i//2]):
      raise ValueError("Lost a previous advisory")
    if choice != min((z for z in sent[i//2] if z > x), default=None):
      raise ValueError("Changed an admissible position")
  return plans["spread"], towards, away


def first(items, end):
  return next((i/10. for i, group in enumerate(items) if group and i/10. <= end+1e-10), None)


def measured(mode, delay, gt, edge, trace, frames, sent, control):
  result, choices = trace
  base, ref = control
  prior, towards, away = audit(mode, delay, trace, frames, sent)
  diff = next((i/20. for i, (a, b) in enumerate(zip(choices, ref, strict=True)) if a != b), None)
  recovery_single.check_prefix(result, base, diff)
  if diff is not None:
    j = round(diff*20)
    if choices[j] is None or (ref[j] is not None and ref[j] <= choices[j]):
      raise ValueError("First change did not add a nearer position")
  t, x = result.t, result.cols["x"]
  scored = replay.score(gt, result, -replay.BUMPER)
  end = scored["end_s"]
  gap = moving_clearance.closest(gt[gt[:, 1] == 2], x+replay.BUMPER)
  if gap is None or (gap[0] == 0.) != scored["contact"] or (scored["contact"] and abs(gap[1]-end) > 1e-9):
    raise ValueError("Inconsistent second-person clearance")
  changes = [(i/20., target) for i, target in enumerate(choices) if target is not None and i/20. <= end+1e-10
             and target not in prior[i//2]]
  active = changes[0][0] if changes else None
  if active != (diff if diff is not None and diff <= end+1e-10 else None):
    raise ValueError("Changed before first additional selection")
  used = next((i/20. for i, z in enumerate(choices) if z is not None and z > sim.old.rays.LINE and i/20. <= end+1e-10), None)
  moving = first(towards, end)
  flags = [f.original.corners for f in frames]
  current = prev.stopping(result, end)
  code = prev.outcome(scored, edge)
  tail = crossing_side_score.cross(t, x, edge+5.23, end)
  return {"result": code, "motion_s": moving, "outward_s": first(away, end), "probe_s": first([None]*delay+flags[:-delay], end),
          "use_s": used, "new_s": active, "line_m": changes[0][1] if changes else None,
          "remaining_m": None if active is None else float(edge-x[round(active*100)]),
          "kph": None if active is None else float(3.6*result.cols["v_true"][round(active*100)]),
          "extra": len(changes), "decel": current["decel"], "stop2_s": current["stop2_s"], "go2_s": current["go2_s"],
          "tail_s": tail, "contact_s": scored["contact_s"], "impact_kph": scored["impact_kph"],
          "gap_m": gap[0], "end_m": scored["advanced_m"]}


def previous(root):
  rows = bound_report.read(root/"crossing_station.csv")
  saved = {(r["plant"], int(r["delay"]), r["scene"]): r for r in rows if r["mode"] == "spread"}
  if len(saved) != 140 or len(rows) != 700:
    raise ValueError("Missing original station trials")
  return saved


def check_previous(trace, frames, delay, stats, saved):
  """Verify the selected spread positions and every prior output without requiring a fixed-only trajectory."""
  result, choices = trace
  end = stats["contact_s"] if stats["contact_s"] is not None else float(result.t[-1])
  active = prev.lines(choices, end)
  fixed = [time for time, z in active if z == sim.old.rays.LINE]
  extra = [(time, z) for time, z in active if z > sim.old.rays.LINE]
  camera = first([None]*delay+[f.original.optical for f in frames[:-delay]], end)
  common = {k: stats[k] for k in ("result", "probe_s", "decel", "stop2_s", "go2_s", "tail_s", "contact_s", "impact_kph", "end_m")}
  record = {**common, "cam_s": camera, "last18_s": fixed[-1] if fixed else None, "next_s": stats["use_s"],
            "next_m": extra[0][1] if extra else None, "last_s": extra[-1][0] if extra else None,
            "stop2_m": prev.stopping(result, end)["stop2_m"], "gap2_m": stats["gap_m"],
            "end_kph": float(np.interp(end, result.t, result.cols["v_true"])*3.6)}
  moving_trace.verify(record, saved)


def table(batch, reference):
  plant, delay, traces, records = batch
  rows = []
  for name in sim.CASES:
    world = sim.Sensor(name, {}, {}).scene
    gt = world.gt
    edge = float(gt[gt[:, 1] == 2][0, 8] - replay.BUMPER - .30)
    control = traces[records[name, "spread"][0]]
    for mode in policy.MODES:
      idx, frames, sent = records[name, mode]
      trace = traces[idx]
      if name in sim.old.GRID and not name.endswith("_0"):
        depth, start = name.split("_")
        k = int(start)+1
        other, obs, plan = records[depth+"_0", mode]
        if frames[:k] != obs[:k] or sent[:k+delay] != plan[:k+delay]:
          raise ValueError("Future scripted motion leaked into inputs")
        recovery_single.check_prefix(trace[0], traces[other][0], (k+delay)/10.)
      if name == "substitute":
        other, obs, plan = records["reverse", mode]
        if idx != other or frames != obs or sent != plan:
          raise ValueError("Different response to identical faulty observations")
      stats = measured(mode, delay, gt, edge, trace, frames, sent, control)
      if mode == "spread" and name in sim.old.CASES:
        check_previous(trace, frames, delay, stats, reference.pop((plant, delay, name)))
      rows.append({"plant": plant, "delay": delay, "scene": name, "mode": mode, "run": idx+1, **stats})
  return rows


def repeat(batch):
  plant, delay, traces, records = batch
  if (plant, delay) not in (("nominal", 2), ("slow", 5)):
    return
  for name, mode in (("z240_145", "pulse"), ("blank", "guard"), ("substitute", "guard")):
    live, (result, applied) = sim.simulate(sim.Sensor(name, {}, {}), plant, mode, delay)
    idx, frames, sent = records[name, mode]
    prior, selected = traces[idx]
    if (live.frames, live.sent, applied, result.sources) != (frames, sent, selected, prior.sources):
      raise ValueError("Independent replay changed")
    for field in result.cols:
      np.testing.assert_array_equal(result.cols[field], prior.cols[field])


def write(batches, root, out):
  reference = previous(root)
  rows = []
  for batch in batches:
    rows.extend(table(batch, reference))
    repeat(batch)
  if reference or len(rows) != 720:
    raise ValueError("Missing paired cases")
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_inward.csv", rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
    write(pool.map(sim.batch, sim.old.sil.prev.grid()), args.reports, args.out)


if __name__ == "__main__":
  main()
