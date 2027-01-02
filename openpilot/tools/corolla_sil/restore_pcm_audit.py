"""Check each R44 common window and identify identical histories before interpreting fresh ACC packets."""
from collections import Counter

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_restore as sim, crossing_restore_score as previous
from openpilot.tools.corolla_sil import crossing_side_score, moving_clearance, moving_replay as replay, moving_trace

HISTORIES = (240, 900)
LENGTH = 10
PREFIX = 50  # 100 Hz ticks after first status receipt. Even the shortest outage lasts longer.


def key_for(cm):
  return LENGTH, (240 if cm == 540 else cm), "still"


def prefix(result, reference, until):
  if (until < 1 or min(len(result.t), len(reference.t), len(result.sources), len(reference.sources)) < until
      or not np.array_equal(result.t[:until], reference.t[:until])
      or not np.array_equal(result.sources[:until], reference.sources[:until])):
    raise ValueError("Truncated history or different planner source")
  for name, col in reference.cols.items():
    if (name not in result.cols or min(len(col), len(result.cols[name])) < until
        or not np.array_equal(result.cols[name][:until], col[:until], equal_nan=True)):
      raise ValueError(f"Different history for {name}")


def trajectory(batch, key):
  _, archive, records = batch
  return archive[records[key][1]]


def compare(probe, reference):
  measured, steps, _ = probe
  old, controls = reference
  prefix(measured, old, len(measured.t))
  if len(steps) != 1+(len(measured.t)-1)//5 or steps != controls[:len(steps)]:
    raise ValueError("Observer changed synthetic inputs")


def reference(root, suffix, pair):
  rows = {}
  for row in bound_report.read(root/("crossing_restore"+suffix+".csv")):
    if (row["plant"], int(row["delay"])) == pair:
      key = int(row["lost_frames"]) if row["lost_frames"] else None, int(row["cm"]), row["kind"]
      if key in rows:
        raise ValueError("Duplicate R44 trial")
      rows[key] = row
  lengths = sim.LENGTHS[1:] if suffix == "_response" else sim.LENGTHS
  if set(rows) != {(n, cm, k) for n in lengths for cm in sim.study.CM for k in ("still", *sim.study.WALK)}:
    raise ValueError("Incomplete R44 trial list")
  return rows


def motion(result, gt, cm):
  metrics = replay.score(gt, result, -replay.BUMPER)
  t, x, end, edge = result.t, result.cols["x"], metrics["end_s"], 18.+cm/100.
  stops = sim.study.prior.base.stopping(result, end)
  gap = moving_clearance.closest(gt[gt[:, 1] == 2], x+replay.BUMPER)
  if gap is None or (gap[0] == 0.) != metrics["contact"] or (metrics["contact"] and abs(gap[1]-end) > 1e-8):
    raise ValueError("Unexpected second-person clearance")
  return {"result": sim.study.prior.base.outcome(metrics, edge), "contact_s": metrics["contact_s"], "impact_kph": metrics["impact_kph"],
          "end_m": metrics["advanced_m"], "end_kph": float(np.interp(end, t, result.cols["v_true"]))*3.6,
          "gap_m": gap[0], "decel": stops["decel"], "stop2_s": stops["stop2_s"], "go2_s": stops["go2_s"],
          "front_s": crossing_side_score.cross(t, x, edge, end), "tail_s": crossing_side_score.cross(t, x, edge+sim.study.BODY, end)}


def audit(pair, original, guarded, root):
  saved, after, response = (reference(root, tag, pair) for tag in ("", "_guard", "_response"))
  if any(batch[0] != pair or set(batch[2]) != set(saved) for batch in (original, guarded)):
    raise ValueError("Unpaired R44 records")
  cache, counts = {}, Counter()
  fault = (sim.CUT+pair[1])/10.
  j = round(fault*100)
  until = j+PREFIX
  for key, ref in saved.items():
    n, cm, kind = key
    start = original[2][key][0]
    if start != guarded[2][key][0]:
      raise ValueError("Different pedestrian timing")
    gt = sim.study.scene(cm, start, kind, cache).scene.gt
    baseline, _ = trajectory(original, key)
    result, steps = trajectory(guarded, key)
    a, b = motion(baseline, gt, cm), motion(result, gt, cm)
    moving_trace.verify({"start": start/10., **a}, ref)
    moving_trace.verify({"start": start/10., **b}, after[key])
    if n == 0:
      prefix(result, baseline, 3501)
      continue
    clear = fault+(n+1)/10. if n else 36.
    end = min(a["contact_s"] or 35., b["contact_s"] or 35.)
    stats = previous.response(result, baseline, fault, clear, end)
    moving_trace.verify({"start": start/10., "base": a["result"], "guard": b["result"], "cut_s": end, **stats}, response[key])
    base, controls = trajectory(guarded, key_for(cm))
    prefix(result, base, until)
    if min(clear, end) < until/100. or steps[:until//5] != controls[:until//5]:
      raise ValueError("Different observation history or early censoring")
    if any(item.degraded != (fault <= k/20. < round(clear, 2)) for k, item in enumerate(steps)):
      raise ValueError("Unexpected status interval")
    fresh = result.cols["acc_sent"][j:until] > 0.
    if int((fresh & (result.cols["pcm_cmd"][j:until] > 0.)).sum()) != stats["positive"]:
      raise ValueError("Missed positive packet outside the prefix")
    counts[key_for(cm)[1]] += 1
  return counts
