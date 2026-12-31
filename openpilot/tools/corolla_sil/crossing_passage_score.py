"""Independent receipt, body overlap and first-contact audits for desktop passage trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_passage as study, crossing_pace as pace
from openpilot.tools.corolla_sil import crossing_pace_score as prior, crossing_passage_response, crossing_side_score
from openpilot.tools.corolla_sil import moving_clearance, moving_replay as replay
from openpilot.tools.corolla_sil import moving_trace, recovery_single


def audit(pair, baseline, mode, trace, frames, sent, history):
  _, delay = pair
  result, steps = trace
  _, towards, away = prior.audit(baseline, delay, trace, frames, sent)
  if (len(steps), len(history), len(frames)) != (701, 701, 351):
    raise ValueError("Incomplete 35-second experiment")
  delivered = [pace.prior.EMPTY]*delay+frames[:-delay]
  patches = [{r.key: r.radius for r in obs.patches} for obs in delivered]
  used, proven = {}, {}
  changes = []
  for j, item in enumerate(steps):
    i = j//2
    x, v, a = (result.cols[k][5*j] for k in ("x", "vEgo", "aEgo"))
    lines = sent[i]
    eligible = {line for line in lines if line > 18. and x-line < 5.23}
    for ledger in (used, proven):
      for line in list(ledger):
        if line not in eligible:
          del ledger[line]
    if item.line is not None and item.line > 18.:
      used[item.line] = j
    if i >= 2 and j % 2 == 0:
      earlier, last, now = patches[i-2:i+1]
      for k in earlier.keys() & last.keys() & now.keys():
        line = k[1]
        if (line in used and line > x and .10-1e-9 <= earlier[k]-last[k] <= .50 and .10-1e-9 <= last[k]-now[k] <= .50):
          proven[line] = j
    if history[j] != (tuple(sorted(used)), tuple(sorted(proven))):
      raise ValueError("Incorrect history ledger")
    required = {"base": (), "keep": tuple(used), "twice": tuple(proven)}[mode]
    expected = any(z <= x for z in required)
    if item.hold != expected:
      raise ValueError("Incorrect overlap flag")
    original, stop = pace.action(item, x, v, a)
    requested, halted = study.action(item, x, v, a)
    if requested > original or (stop and not halted):
      raise ValueError("Weakened input")
    ref = replay.forecast(x, v, a, x+.01, True, None)
    goal = (min(original, ref[0]), stop or ref[1]) if expected else (original, stop)
    if abs(requested-goal[0]) > 1e-10 or halted != goal[1]:
      raise ValueError("Changed the limiting model action")
    if (requested, halted) != (original, stop):
      changes.append(j)
  return changes, towards, away


def causal(pair, start, trace, data, control, wait, original, changes):
  result, inputs = trace
  before, still = control
  _, frames, sent, memory = data
  _, ref, messages, ledger = wait
  if start:
    n = start+1
    count = n+pair[1]
    if frames[:n] != ref[:n] or sent[:count] != messages[:count] or memory[:2*count] != ledger[:2*count]:
      raise ValueError("History differs before first possible motion receipt")
    if inputs[:2*count] != still[:2*count]:
      raise ValueError("Inputs anticipated a pedestrian")
    recovery_single.check_prefix(result, before, count/10.)
  old, old_inputs = original
  first = changes[0] if changes else len(inputs)
  recovery_single.check_prefix(result, old, first/20. if changes else None)
  for j in range(min(len(inputs), first+1)):
    if (inputs[j].line, inputs[j].pace) != (old_inputs[j].line, old_inputs[j].pace):
      raise ValueError("Different ordinary advisory before action divergence")


def timing(trace, gt, cm, start, kind):
  result, inputs = trace
  x, v, t = result.cols["x"], result.cols["v_true"], result.t
  edge = 18.+cm/100.
  summary = replay.score(gt, result, -replay.BUMPER)
  end = summary["end_s"]
  follow = prior.base.stopping(result, end)
  first = crossing_side_score.cross(t, x, edge, end)
  tail = crossing_side_score.cross(t, x, edge+5.23, end)
  other = gt[gt[:, 1] == 2]
  gap = moving_clearance.closest(other, x+replay.BUMPER)
  if gap is None or (gap[0] == 0.) != summary["contact"] or (summary["contact"] and abs(gap[1]-end) > 1e-8):
    raise ValueError("Clearance and contact disagree")
  entry = (start+(24 if kind == "walk" else 12))/10. if kind in study.WALK else None
  if entry is None:
    if summary["contact"]:
      raise ValueError("Contact in a sidewalk control")
  else:
    inside = first is not None and (tail is None or tail >= entry)
    if inside != summary["contact"] or (inside and abs(max(entry, first)-end) > 1e-8):
      raise ValueError("Entry inconsistent with whole-body geometry")
  n = int(end*20.+1e-8)+1
  use = next((j for j, step in enumerate(inputs[:n]) if step.line is not None and step.line > 18.), None)
  discard = next((j for j in range(use+1, n) if inputs[j].line is None), None) if use is not None else None
  passed = (t >= (first if first is not None else 36.)) & (t <= (tail if tail is not None else end)+1e-10)
  positive = passed & (result.cols["acc_sent"] > 0.) & (result.cols["pcm_cmd"] > 0.)
  return {"entry_s": entry, "use_s": use/20. if use is not None else None,
          "room_m": edge-float(x[5*use]) if use is not None else None, "discard_s": discard/20. if discard is not None else None,
          "front_s": first, "positive_s": moving_trace.first(positive, 100), "stop2_s": follow["stop2_s"],
          "go2_s": follow["go2_s"], "tail_s": tail, "result": prior.base.outcome(summary, edge),
          "contact_s": summary["contact_s"], "impact_kph": summary["impact_kph"],
          "gap_m": gap[0], "end_m": summary["advanced_m"], "end_kph": 3.6*float(np.interp(end, t, v))}


def reference(root):
  rows = {}
  for r in bound_report.read(root/"crossing_pace_late.csv"):
    if r["mode"] == "roll":
      kind = {"": "still", "1.5": "walk", "3.0": "run"}[r["mps"]]
      rows[int(r["cm"]), round(float(r["start"] or 0)*10), kind] = r
  for r in bound_report.read(root/"crossing_pace_response.csv"):
    if r["mode"] == "roll" and r["mps"] == "0.0":
      rows[int(r["cm"]), round(float(r["start"])*10), "one"] = r
  if len(rows) != 48:
    raise ValueError("Incomplete R42 reference")
  return rows


def table(batch, root):
  pair, traces, records = batch
  if pair not in study.PAIRS or len(records) != len(list(study.designs(pair)))*len(study.MODES):
    raise ValueError("Incomplete batch")
  saved = reference(root) if pair == study.PAIRS[0] else {}
  rows = []
  for cm, baseline, start, kind in study.designs(pair):
    scene = study.scene(cm, start, kind, {})
    original = traces[records[cm, baseline, start, kind, "base"][0]]
    for mode in study.MODES:
      data = records[cm, baseline, start, kind, mode]
      idx, frames, sent, history = data
      trace = traces[idx]
      changes, towards, away = audit(pair, baseline, mode, trace, frames, sent, history)
      waiting = records[cm, baseline, 0, "still", mode]
      causal(pair, start, trace, data, traces[waiting[0]], waiting, original, changes)
      stats = timing(trace, scene.scene.gt, cm, start, kind)
      end = stats["contact_s"] if stats["contact_s"] is not None else 35.
      used = [j for j, item in enumerate(trace[1]) if item.hold and j/20. <= end+1e-9]
      changed = [j for j in changes if j/20. <= end+1e-9]
      qualified = next((j/20. for j, (_, ok) in enumerate(history) if ok and j/20. <= end+1e-9), None)
      extra = {"motion_s": prior.old.first(towards, end), "outward_s": prior.old.first(away, end), "qualified_s": qualified,
               "hold_s": used[0]/20. if used else None, "change_s": changed[0]/20. if changed else None,
               "held": len(used), "changed": len(changed)}
      if stats["front_s"] is not None and extra["hold_s"] is not None and extra["hold_s"] < stats["front_s"]-1e-8:
        raise ValueError("Unexpected anticipation of passage")
      if mode == "base" and baseline == "roll" and (cm, start, kind) in saved:
        old = saved.pop((cm, start, kind))
        moving_trace.verify({k: v for k, v in (extra | stats).items() if k in old}, old)
      rows.append({"plant": pair[0], "delay": pair[1], "cm": cm, "baseline": baseline, "start": start/10.,
                   "kind": kind, "mode": mode, "run": idx+1, **extra, **stats})
  if saved:
    raise ValueError("Missed reference")
  return rows


def repeat(batch):
  pair, traces, records = batch
  i = study.PAIRS.index(pair)
  if i not in (0, 3):
    return
  for baseline, onset, kind, mode in (("roll", study.NEAR[i][0], "walk", "keep"), ("roll", study.NEAR[i][0], "one", "twice"),
                                      ("guard", study.FAST[i][0]-5, "walk", "twice")):
    key = 240, baseline, onset, kind, mode
    live, (other, inputs) = study.simulate(study.scene(240, onset, kind, {}), pair[0], baseline, mode, pair[1])
    idx, frames, sent, history = records[key]
    trial, choices = traces[idx]
    if (inputs, live.frames, live.sent, live.history, other.sources) != (choices, frames, sent, history, trial.sources):
      raise ValueError("Repetition changed")
    for k, values in trial.cols.items():
      np.testing.assert_array_equal(values, other.cols[k])


def write(out, root, batches):
  rows = []
  for pair, batch in zip(study.PAIRS, batches, strict=True):
    if batch[0] != pair:
      raise ValueError("Unexpected batch order")
    rows.extend(table(batch, root))
    repeat(batch)
    if pair == study.PAIRS[0]:
      out.mkdir(exist_ok=True, parents=True)
      crossing_passage_response.write(batch, out)
  moving_trace.write(out/"crossing_passage.csv", rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool:
    write(args.out, args.reports, pool.map(study.batch, study.PAIRS))


if __name__ == "__main__":
  main()
