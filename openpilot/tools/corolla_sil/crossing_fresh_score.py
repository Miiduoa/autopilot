"""Audit sensor provenance, arrival, fallback and first contact in the R45 desktop trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from openpilot.tools.corolla_sil import crossing_fresh as sim, crossing_passage_score as score, crossing_restore as prior
from openpilot.tools.corolla_sil import crossing_restore_score as checks, moving_trace


def verify_filter(frames, rule):
  """Reconstruct with indexes into the raw history rather than mutable sensor state."""
  good, anchor = [], None
  for i, frame in enumerate(frames):
    h = frame.header
    decision = ""
    if abs(i*100-h.time_ms) > 25 or (i-h.counter) % 16:
      decision = "time"
    if not decision and good and rule != "clock":
      first = frames[good[max(0, len(good)-5)]]
      travel = h.registered_cm-first.header.registered_cm
      observed = frame.wheel_cm-first.wheel_cm
      if abs(travel-observed) > 12:
        decision = "pose"
    if not decision and rule == "copy":
      if anchor is None or sim.values(anchor.received) != sim.values(frame.received):
        anchor = frame
      if abs(frame.wheel_cm-anchor.wheel_cm) > 12:
        decision = "copy"
    if not decision:
      good.append(i)
    if decision != frame.cause or frame.valid != (not decision):
      raise ValueError("Wrong transport decision")


def projection(frames, source, result, name, cut, until, *, odometer=None):
  """Recompute both projections: current optical, plus current or held corner information."""
  for i, frame in enumerate(frames):
    x = result.cols["x"][10*i]
    clean = source.capture(i, x)
    current, wheel = sim.measure(i, x)
    if odometer is not None:
      wheel = odometer[i]
    held = name != "clean" and cut <= i < until
    old = frames[cut-1] if held else frame
    expected = old.received if held else clean
    active = frame.received
    if (frame.wheel_cm != wheel or sim.values(active) != sim.values(expected)
        or prior.loss.remove(active).original != prior.loss.remove(clean).original):
      raise ValueError("Unexpected source or change of optical channel")
    h = frame.header
    clock = old.header if held and name == "repeat" else current
    pose = old.header if held and name in ("repeat", "retag") else current
    if (h.counter, h.time_ms, h.registered_cm) != (clock.counter, clock.time_ms, pose.registered_cm):
      raise ValueError("Unexpected metadata")
    accepted = active if frame.valid else prior.loss.remove(clean)
    if (frame.original, frame.patches) != (accepted.original, accepted.patches):
      raise ValueError("Stale field in filtered observation")


def audit(pair, trace, frames, sent, end, *, hold=()):
  result, steps = trace
  _, motion = prior.close.compare.check(trace, pair, "margin", frames, sent)
  changes, active = [], []
  for j, item in enumerate(steps):
    i = j//2-pair[1]
    expected = i in hold or any(k >= 0 and not frames[k].valid for k in (i, i-1))
    if item.degraded != expected:
      raise ValueError("Used metadata before receipt or recovered without two packets")
    x, v, a = (result.cols[k][5*j] for k in ("x", "vEgo", "aEgo"))
    normal, stop = prior.close.combined(item, x, v, a)
    forecast, flag = prior.cautious(item, x, v, a)
    if flag != stop or forecast != (min(-1., normal) if expected else normal):
      raise ValueError("Inconsistent speed prediction")
    if j/20. <= end+1e-9:
      if expected:
        active.append(j)
      if forecast != normal:
        changes.append(j)
  return {"change_s": changes[0]/20. if changes else None, "gated": len(active), "modified": len(changes),
          "motion_s": prior.study.prior.old.first(motion, end)}


def receipts(frames, delay, end, fault, cut, until):
  """Count only the packets received by first contact or end. False rejections include post-recovery errors."""
  last = int(end*10.+1e-8)-delay
  lost = {i for i in range(cut, min(last+1, until)) if fault != "clean"}
  rejected = {i for i in range(last+1) if frames[i].cause}
  detect = min(lost & rejected) if lost & rejected else None
  first = min(rejected) if rejected else None
  resume = next((i for i in range(until+1, last+1) if i not in rejected and i-1 not in rejected), None) if detect is not None else None
  return {"first_s": (first+delay)/10. if first is not None else None, "reason": frames[first].cause if first is not None else "",
          "caught_s": (detect+delay)/10. if detect is not None else None,
          "resume_s": (resume+delay)/10. if resume is not None else None, "stale": len(lost),
          "miss": len(lost-rejected), "false": len(rejected-lost)}


def previous(root, pair):
  rows = {}
  for label, file, value in (("full", "guard", "0"), ("lost", "guard", ""), ("stale", "repeat", "stale")):
    for r in prior.bound_report.read(root/f"crossing_restore_{file}.csv"):
      if (r["plant"], int(r["delay"])) == pair and r.get("lost_frames", r.get("fault")) == value:
        rows[label, int(r["cm"]), r["kind"]] = r
  if len(rows) != 27:
    raise ValueError("Missing previous trials")
  return rows


def reference(fault, rule):
  if rule != "copy":
    if fault == "clean":
      return "full"
    if fault == "repeat":
      return "lost"
    if fault == "rebind" or (fault == "retag" and rule == "clock"):
      return "stale"
  return None


def table(batch, root):
  pair, archive, cases = batch
  rows, cache, refs = [], {}, previous(root, pair)
  for key, (start, index, frames, sent) in cases.items():
    name, rule, cm, kind = key
    trace = archive[index]
    source = prior.study.scene(cm, start, kind, cache)
    result, steps = trace
    verify_filter(frames, rule)
    projection(frames, source, result, name, sim.CUT, len(frames))
    checks.prefix(batch, key, ("clean", rule, cm, kind), sim.CUT)
    stats = score.timing(trace, source.scene.gt, cm, start, kind)
    end = float(stats["contact_s"] or 35.)
    info = audit(pair, trace, frames, sent, end)
    counts = receipts(frames, pair[1], end, name, sim.CUT, len(frames))
    same = None
    if kind != "still":
      control = name, rule, cm, "still"
      checks.prefix(batch, key, control, start+1)
      n = int(end*20.+1e-8)+1
      same = int(steps[:n] == archive[cases[control][1]][1][:n])
    old = reference(name, rule)
    if old is not None:
      ref = refs[old, cm, kind]
      moving_trace.verify({"start": start/10., "same_inputs": same, **stats, **{k: v for k, v in info.items() if k in ref}}, ref)
    rows.append({"plant": pair[0], "delay": pair[1], "fault": name, "rule": rule, "cm": cm, "kind": kind,
                 "start": start/10., "run": index+1, "same_inputs": same, **counts, **info, **stats})
  return rows


def run(pair, root):
  return table(sim.batch(pair, root), root)


def write(out, groups):
  rows = []
  for pair, group in zip(prior.study.PAIRS, groups, strict=True):
    if len(group) != 108 or any((r["plant"], r["delay"]) != pair for r in group):
      raise ValueError("Incomplete pair")
    rows.extend(group)
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_fresh.csv", rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool:
    futures = [pool.submit(run, pair, args.reports) for pair in prior.study.PAIRS]
    write(args.out, (f.result() for f in futures))


if __name__ == "__main__":
  main()
