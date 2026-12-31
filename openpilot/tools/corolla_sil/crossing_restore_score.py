"""Compare the same synthetic drives before and after an explicitly signalled loss response."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_passage as study, crossing_passage_close as close
from openpilot.tools.corolla_sil.crossing_passage_response import first
from openpilot.tools.corolla_sil import crossing_passage_score as score, crossing_restore as sim, moving_trace, recovery_single


def audit(trace, pair, frames, sent, source, length, guarded, *, cut=sim.CUT, monitor=False):
  """Check the raw observations against a separate projection, then the receipt and action histories."""
  result, steps = trace
  delay = pair[1]
  live_after = cut+length if length is not None else len(frames)
  _, towards = close.compare.check(trace, pair, "margin", frames, sent)
  for i, frame in enumerate(frames):
    original = source.capture(i, result.cols["x"][10*i])
    ok = i < cut or i >= live_after
    if (guarded or monitor) and (not isinstance(frame, sim.Packet) or frame.valid != ok):
      raise ValueError("Incorrect availability flag")
    if not ok:
      original = sim.loss.remove(original)
    if (frame.original, frame.patches) != (original.original, original.patches):
      raise ValueError("Unexpected change in projection")
  changes = []
  for j, item in enumerate(steps):
    x, v, a = (result.cols[k][5*j] for k in ("x", "vEgo", "aEgo"))
    n = j//2-delay
    lost = (guarded or monitor) and length != 0 and cut <= n <= live_after
    if getattr(item, "degraded", False) != lost:
      raise ValueError("Unexpected degradation interval")
    before, stop = close.combined(item, x, v, a)
    after, flag = (sim.cautious if guarded else close.combined)(item, x, v, a)
    if flag != stop or after != (min(before, -1.) if lost and guarded else before):
      raise ValueError("Unexpected change of control inputs")
    if before != after:
      changes.append(j)
  return towards, changes


def prefix(batch, key, reference, exposure):
  """Check raw and delayed traces up to their first possible difference, including over the outage."""
  pair, archive, rows = batch
  _, idx, frames, sent = rows[key]
  _, prior, old, choices = rows[reference]
  current, base = archive[idx], archive[prior]
  until = exposure+pair[1]
  recovery_single.check_prefix(current[0], base[0], until/10.)
  if frames[:exposure] != old[:exposure] or sent[:until] != choices[:until] or current[1][:2*until] != base[1][:2*until]:
    raise ValueError("Anticipated a change of observation")


def match(original, guarded, change):
  result, inputs = original
  changed, after = guarded
  recovery_single.check_prefix(result, changed, change/20. if change is not None else None)
  for j, (old, new) in enumerate(zip(inputs, after, strict=True)):
    if change is not None and j > change:
      break
    if (old.line, old.pace, old.close) != (new.line, new.pace, new.close):
      raise ValueError("Changed priority or pacing on identical observations")


def stationary_references(pair, root):
  refs = {}
  for name, mode, tag in (("margin", "margin", "full"), ("loss", "lost", "lost")):
    for row in bound_report.read(root/f"crossing_passage_{name}.csv"):
      if (row["plant"], int(row["delay"])) == pair and row["mode"] == mode and row["kind"] == "still":
        refs[int(row["cm"]), "still", tag] = row
  return refs


def table(batch, root, base=None):
  pair, archive, rows = batch
  delay = pair[1]
  guarded = base is not None
  refs = {**sim.references(pair, root), **stationary_references(pair, root)}
  cache, summary = {}, []
  for key, (start, idx, frames, sent) in rows.items():
    length, cm, kind = key
    source = study.scene(cm, start, kind, cache)
    result, steps = archive[idx]
    towards, changes = audit(archive[idx], pair, frames, sent, source, length, guarded)
    prefix(batch, key, (0, cm, kind), sim.CUT)
    if length is not None:
      prefix(batch, key, (None, cm, kind), sim.CUT+length)
    same = None
    if base is not None:
      match(base[1][base[2][key][1]], archive[idx], changes[0] if changes else None)
    stats = score.timing(archive[idx], source.scene.gt, cm, start, kind)
    end = float(stats["contact_s"] or 35.)
    last = int(end*20.+1e-8)
    if kind != "still":
      control = (length, cm, "still")
      prefix(batch, key, control, start+1)
      prior, inputs = archive[rows[control][1]]
      same = int(steps[:last+1] == inputs[:last+1])
      if same:
        np.testing.assert_array_equal(prior.cols["x"][:5*last+1], result.cols["x"][:5*last+1])
    if length == 0 or (length is None and not guarded):
      ref = refs[cm, kind, "lost" if length is None else "full"]
      moving_trace.verify({"start": start/10., **stats}, ref)
      if same is not None:
        moving_trace.verify({"same_inputs": same}, ref)
    back = sim.CUT+length+delay if length else None
    recovered = back if back is not None and back*2 <= last else None
    patch = next((i/10. for i in range(recovered, last//2+1) if frames[i-delay].patches), None) if recovered is not None else None
    change = changes[0]/20. if changes and changes[0] <= last else None
    current = study.prior.base.stopping(result, end)
    summary.append({"plant": pair[0], "delay": delay, "cm": cm, "kind": kind, "start": start/10.,
                    "lost_frames": length, "run": idx+1, "change_s": change, "same_inputs": same,
                    "back_s": recovered/10. if recovered is not None else None,
                    "back_room_m": 18.+cm/100.-float(result.cols["x"][10*recovered]) if recovered is not None else None,
                    "patch_s": patch, "motion_s": study.prior.old.first(towards, end), "decel": current["decel"], **stats})
  return summary


def response(result, previous, fault, clear, end):
  """Use only common, observable times. A lower prediction need not produce an immediate deceleration."""
  t, c, old = result.t, result.cols, previous.cols
  sent = (c["acc_sent"] > 0.) | (old["acc_sent"] > 0.)
  target = first(t, np.abs(c["a_target"]-old["a_target"]) > 1e-8, fault, end)
  cmd = first(t, sent & (c["pcm_cmd"] != old["pcm_cmd"]), fault, end)
  physical = first(t, np.abs(c["v_true"]-old["v_true"]) > 1e-8, fault, end)
  if physical is not None and (cmd is None or cmd >= physical):
    raise ValueError("Vehicle response without prior command")
  mask = (t >= fault-1.e-8) & (t < clear-1.e-8) & (t <= end+1.e-8)
  new = mask & (c["acc_sent"] > 0.)
  k = round(100*fault)
  gain = (c["v_true"]-c["v_true"][k])*3.6
  return {"fault_s": fault, "new_target_s": target, "new_pcm_s": cmd, "new_speed_s": physical,
          "start_kph": float(c["v_true"][k])*3.6, "peak_gain_kph": float(gain[mask].max(initial=0.)),
          "new": int(new.sum()), "positive": int((new & (c["pcm_cmd"] > 0.)).sum()),
          "negative_s": first(t, new & (c["pcm_cmd"] < 0.), fault, end),
          "distance_m": float(np.interp(end, t, old["x"]-c["x"]))}


def paired(original, guarded, base_rows, guard_rows):
  rows = []
  for a, b in zip(base_rows, guard_rows, strict=True):
    labels = ("plant", "delay", "cm", "kind", "start", "lost_frames")
    key = {k: b[k] for k in labels}
    if any(a[k] != v for k, v in key.items()):
      raise ValueError("Mismatched labels")
    n = b["lost_frames"]
    if n == 0:
      if a != b:
        raise ValueError("Unjustified difference on a healthy channel")
      continue
    control = original[1][a["run"]-1][0]
    changed = guarded[1][b["run"]-1][0]
    fault = (sim.CUT+b["delay"])/10.
    clear = fault+(n+1)/10. if n else 36.
    end = min(float(a["contact_s"] or 35.), float(b["contact_s"] or 35.))
    stats = response(changed, control, fault, clear, end)
    rows.append({**key, "base": a["result"], "guard": b["result"], "cut_s": end, **stats})
  return rows


def run(pair, root):
  original = sim.batch(pair, root)
  guarded = sim.batch(pair, root, guarded=True)
  base, results = table(original, root), table(guarded, root, original)
  return base, results, paired(original, guarded, base, results)


def write(out, data):
  out.mkdir(parents=True, exist_ok=True)
  names = ("crossing_restore", "crossing_restore_guard", "crossing_restore_response")
  for name, groups in zip(names, zip(*data, strict=True), strict=True):
    rows = []
    for pair, group in zip(study.PAIRS, groups, strict=True):
      lengths = sim.LENGTHS[1:] if name == names[2] else sim.LENGTHS
      expected = {(*pair, n, cm, k) for n in lengths for cm in study.CM for k in ("still", *study.WALK)}
      if len(group) != len(expected) or {(r["plant"], r["delay"], r["lost_frames"], r["cm"], r["kind"]) for r in group} != expected:
        raise ValueError("Incomplete group")
      rows.extend(group)
    moving_trace.write(out/(name+".csv"), rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool:
    futures = [pool.submit(run, pair, args.reports) for pair in study.PAIRS]
    write(args.out, (f.result() for f in futures))


if __name__ == "__main__":
  main()
