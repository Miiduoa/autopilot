"""Offline rear projection. Hold each single-glitch front trace fixed and vary only the follower."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_passage as study, crossing_passage_score as score
from openpilot.tools.corolla_sil import moving_trace, pace_follow_rear as rear, recovery_single

END = 35.
GENTLE = (.65, .70, .75, .80, .90)
TOL = 1e-8


def subset(pair):
  """Use the same closed loop and memoization as the complete trial, limited to roll/one."""
  traces, cache, records = [], {}, {}
  for cm, base, start, kind in study.designs(pair):
    if (base, kind) != ("roll", "one"):
      continue
    source = study.scene(cm, start, kind, cache)
    for mode in study.MODES:
      i, live = study.obtain(source, pair, base, mode, traces)
      records[cm, base, start, kind, mode] = i, live.frames, live.sent, live.history
  return pair, traces, records


def references(paths):
  result = {}
  for path in paths:
    for row in bound_report.read(path):
      if (row["baseline"], row["kind"]) != ("roll", "one"):
        continue
      key = (row["plant"], int(row["delay"])), int(row["cm"]), row["mode"]
      if key in result:
        raise ValueError("Duplicate single-frame case")
      result[key] = row
  return result


def approach(batch, cm, start, refs):
  pair, traces, records = batch
  gt = study.scene(cm, start, "one", {}).scene.gt
  evidence, trials = {}, {}
  for mode in study.MODES:
    i, frames, sent, history = records[cm, "roll", start, "one", mode]
    trial = traces[i]
    trials[mode] = trial
    result, entries = trial
    changes, inward, outward = score.audit(pair, "roll", mode, trial, frames, sent, history)
    used = [j for j, item in enumerate(entries) if item.hold]
    fields = score.timing(trial, gt, cm, start, "one")
    fields.update({"start": start/10., "motion_s": score.prior.old.first(inward, END), "outward_s": score.prior.old.first(outward, END),
                   "qualified_s": next((j/20. for j, (_, ok) in enumerate(history) if ok), None),
                   "change_s": changes[0]/20. if changes else None, "changed": len(changes),
                   "hold_s": used[0]/20. if used else None, "held": len(used)})
    # The subset can assign different run numbers. Compare all timings, flags, positions and speeds.
    moving_trace.verify(fields, refs[pair, cm, mode])
    if fields["contact_s"] is not None or fields["qualified_s"] is not None:
      raise ValueError("Expected a single false inward step without front contact")
    np.testing.assert_allclose(rear.driver.distance(result.cols["v_true"]), result.cols["x"], rtol=0., atol=1e-10)
    evidence[mode] = fields
  old, first = trials["base"]
  same, other = trials["twice"]
  kept, changed = trials["keep"]
  if first != other or evidence["base"] != evidence["twice"]:
    raise ValueError("Two-step confirmation diverged on a single-frame input")
  for k, values in old.cols.items():
    np.testing.assert_array_equal(values, same.cols[k])
  begin = evidence["keep"]["change_s"]
  use = evidence["base"]["use_s"]
  if (begin is None or use is None or not 0. < use < begin < END or
      first[:round(begin*20)] != changed[:round(begin*20)] or evidence["keep"]["use_s"] != use):
    raise ValueError("Expected an identical approach before the hold")
  recovery_single.check_prefix(old, kept, begin)
  keep, base = evidence["keep"], evidence["base"]
  key = {"plant": pair[0], "delay": pair[1], "cm": cm}
  front = {**key, "start_s": start/10., "use_s": use, "front_s": keep["front_s"], "change_s": begin,
           "stop2_s": keep["stop2_s"], "go2_s": keep["go2_s"], "keep_tail_s": keep["tail_s"], "base_tail_s": base["tail_s"],
           "keep_result": keep["result"], "base_result": base["result"], "keep_end_m": keep["end_m"], "base_end_m": base["end_m"]}
  # The generic two-arm routines name the first trajectory roll and the second close.
  return front, {"roll": old.cols["v_true"], "close": kept.cols["v_true"]}


def interval(leads, change, lag, cap):
  limits = rear.bounds(leads, lag, cap, change, END)
  pre, base, keep = (float(limits[k]) for k in ("pre_m", "roll_m", "close_m"))
  width = keep-max(base, pre)
  gaps = rear.driver.GAPS
  early = sum(g <= pre for g in gaps)
  both = sum(pre < g <= min(base, keep) for g in gaps)
  added = sum(max(base, pre) < g <= keep for g in gaps)
  removed = sum(max(keep, pre) < g <= base for g in gaps)
  return {"lag_s": lag, "cap": cap, "pre_m": pre, "base_m": base, "keep_m": keep,
          "added_mm": 1000.*width if width > TOL else 0., "early": early, "both": both, "added": added, "removed": removed}


def witness(leads, change, lag, cap, initial, *, feedback=False):
  paths = (rear.histories(leads, "spacing", lag, cap, initial, rear.driver.JAM) if feedback else
           rear.histories(leads, "speed", lag, cap, initial))
  info = rear.compare(paths, change, END, lag)
  pre, base, keep = (info[k] is not None for k in ("pre_kph", "roll_hit_s", "close_hit_s"))
  result = "early" if pre else {(False, True): "keep", (True, False): "base", (True, True): "both", (False, False): "neither"}[base, keep]
  cut = info["cut_s"]
  speed = None if cut is None else float(np.interp(cut, np.arange(len(leads["close"]))*rear.DT, leads["close"]))
  return {"lag_s": lag, "cap": cap, "initial_m": initial, "event": result, "pre_min_m": info["pre_min_m"],
          "pre_s": info["pre_s"], "pre_kph": info["pre_kph"], "change_m": info["use_m"], "cut_s": cut,
          "base_hit_s": info["roll_hit_s"], "base_kph": info["roll_kph"], "base_min_m": info["roll_min_m"],
          "base_cut_m": info["roll_end_m"], "keep_hit_s": info["close_hit_s"], "keep_kph": info["close_kph"],
          "keep_min_m": info["close_min_m"], "keep_cut_m": info["close_end_m"], "keep_cut_mps": speed}


def assess(batch, refs):
  pair = batch[0]
  fronts, bounds, examples = [], [], []
  for cm, start in zip(study.CM, study.NEAR[study.PAIRS.index(pair)], strict=True):
    front, leads = approach(batch, cm, start, refs)
    fronts.append(front)
    key = {k: front[k] for k in ("plant", "delay", "cm")}
    change = front["change_s"]
    for lag, cap in (*product(rear.driver.REACTIONS, rear.driver.CAPS), *product((.5,), GENTLE)):
      limits = interval(leads, change, lag, cap)
      bounds.append({**key, **limits})
      if limits["added_mm"] > 0.:
        mid = limits["keep_m"]-.0005*limits["added_mm"]
        row = witness(leads, change, lag, cap, mid)
        if row["event"] != "keep":
          raise ValueError("Continuous threshold contradicted by direct rear projection")
        examples.append({**key, "series": "mid", **row})
      for gap in rear.driver.GAPS:
        if limits["pre_m"] < gap <= max(limits["base_m"], limits["keep_m"]):
          hit = witness(leads, change, lag, cap, gap)
          event = "both" if gap <= min(limits["base_m"], limits["keep_m"]) else "keep" if gap <= limits["keep_m"] else "base"
          if hit["event"] != event:
            raise ValueError("Fixed grid disagrees with the continuous boundary")
          examples.append({**key, "series": "grid", **hit})
          examples.append({**key, "series": "grid_spacing", **witness(leads, change, lag, cap, gap, feedback=True)})
    examples.append({**key, "series": "fixed", **witness(leads, change, .5, .75, 13.5)})
    examples.append({**key, "series": "spacing", **witness(leads, change, .5, .75, 13.5, feedback=True)})
    if pair == ("slow", 2) and cm == 900:
      for initial in (13.20, 13.25, 13.30, 13.60):
        examples.append({**key, "series": "gap", **witness(leads, change, .5, .75, initial)})
      for cap in (.70, .80, .90, 1.):
        examples.append({**key, "series": "cap", **witness(leads, change, .5, cap, 13.5)})
  return fronts, bounds, examples


def write(batches, refs, out):
  tables = {"": [], "_bounds": [], "_examples": []}
  for pair, batch in zip(study.PAIRS, batches, strict=True):
    if pair != batch[0]:
      raise ValueError("Wrong pairing")
    for table, rows in zip(tables.values(), assess(batch, refs), strict=True):
      table.extend(rows)
    print(pair, flush=True)
  out.mkdir(exist_ok=True, parents=True)
  for suffix, table in tables.items():
    # Preserve sub-millimetre intervals and positive pre-event gaps, even for numerical edge cases.
    for row in table:
      for k in ("pre_m", "base_m", "keep_m", "initial_m", "pre_min_m"):
        if k in row:
          row[k] = f"{row[k]:.9f}"
    moving_trace.write(out/f"passage_follow{suffix}.csv", table)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  write(map(subset, study.PAIRS), references([args.reports/"crossing_passage.csv"]), args.out)


if __name__ == "__main__":
  main()
