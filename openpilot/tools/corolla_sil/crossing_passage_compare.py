"""Paired simulation, response bounds and phase-aligned trials for approach-speed forecasts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_pace as pace, crossing_passage as study
from openpilot.tools.corolla_sil import crossing_passage_margin as margin, crossing_passage_score as score
from openpilot.tools.corolla_sil import crossing_pace_window as window
from openpilot.tools.corolla_sil import moving_trace, recovery_single

MODES = ("roll", "margin")


def check(trace, pair, mode, frames, sent):
  result, inputs = trace
  _, towards, _ = study.prior.audit("roll", pair[1], trace, frames, sent)
  changes = []
  for j, item in enumerate(inputs):
    x, v, a = (result.cols[k][j*5] for k in ("x", "vEgo", "aEgo"))
    if mode == "roll":
      if item.hold:
        raise ValueError("Unexpected post-passage forecast")
      continue
    index = j//2-pair[1]
    distances = [p.line-x for p in frames[index].patches] if index >= 0 else []
    if item.close != (item.line is None and any(0. < d <= 2. for d in distances)):
      raise ValueError("Used a stale or unreceived position")
    previous, stop = pace.action(item, x, v, a)
    received, flag = margin.action(item, x, v, a)
    expected = min(previous, np.clip(.6-v, -1., .5)) if item.close else previous
    if flag != stop or received > previous or abs(received-expected) > 1e-9:
      raise ValueError("Unexpected speed prediction")
    if received != previous:
      changes.append(j)
  return changes, towards


def verify(original, changed, first):
  recovery_single.check_prefix(changed[0], original[0], first)
  end = round(first*20) if first is not None else len(changed[1])-1
  for j in range(end+1):
    a, b = original[1][j], changed[1][j]
    if (a.line, a.pace) != (b.line, b.pace):
      raise ValueError("Changed sensor use before forecast")


def repeated(i, cm, mode, tag, start, kind, stats, reference):
  if mode == "roll" and tag in ("one", "fixed"):
    key = (*study.PAIRS[i], cm, start/10., kind)
    existing = reference.pop(key)
    moving_trace.verify({k: v for k, v in stats.items() if k in existing}, existing)


def table(pair, batches, root):
  i = study.PAIRS.index(pair)
  data = {mode: (traces, cases) for mode, traces, cases in batches}
  if set(data) != set(MODES) or any(len(by_case) != 24 for _, by_case in data.values()):
    raise ValueError("Incomplete speed comparison")
  ref = {}
  for r in bound_report.read(root/"crossing_passage.csv"):
    if (r["plant"], int(r["delay"])) != pair or r["baseline"] != "roll" or r["mode"] != "base":
      continue
    cm = int(r["cm"])
    if r["kind"] in ("one", "walk", "run") and round(10*float(r["start"])) == study.NEAR[i][study.CM.index(cm)]:
      ref[*pair, cm, float(r["start"]), r["kind"]] = r
  if len(ref) != 9:
    raise ValueError("Incorrect first experiment subset")
  control_ref = {(int(r["cm"]), float(r["mps"])): r for r in bound_report.read(root/"crossing_pace_envelope.csv")
                 if (r["plant"], int(r["delay"])) == pair and r["mode"] == "roll"}
  outcomes, exclusions = [], []
  for cm in study.CM:
    points, waits = {}, {}
    for mode in MODES:
      traces, cases = data[mode]
      idx, frames, sent = cases[cm, "still", 0, "still"]
      wait, acts = traces[idx]
      waits[mode] = wait, acts, frames, sent
      timeline = score.timing(traces[idx], study.scene(cm, 0, "still", {}).scene.gt, cm, 0, "still")
      if timeline["result"] != "P" or timeline["tail_s"] >= 30.5:
        raise ValueError("Incomplete passage of waiting actor")
      for speed in window.SPEEDS:
        info = margin.conflict(wait, pair, cm, speed)
        n, spans = margin.spans(info)
        if mode == "roll":
          moving_trace.verify({"tail_s": timeline["tail_s"], "lag": n, "spans": spans}, control_ref[cm, speed])
        points[mode, speed] = info
        exclusions.append({"plant": pair[0], "delay": pair[1], "cm": cm, "mode": mode, "mps": speed,
                           "front_s": timeline["front_s"], "tail_s": timeline["tail_s"], "tested": len(info),
                           "lag": n, "spans": spans})
    for group, start, kind in margin.designs(pair, cm, waits["margin"][0]):
      source = study.scene(cm, start, kind, {})
      ordinary = None
      for mode in MODES:
        traces, cases = data[mode]
        idx, frames, sent = cases[cm, group, start, kind]
        trace = traces[idx]
        changes, towards = check(trace, pair, mode, frames, sent)
        new = changes[0]/20. if changes else None
        if ordinary is None:
          ordinary = trace
        else:
          verify(ordinary, trace, new)
        stats = score.timing(trace, source.scene.gt, cm, start, kind)
        end = stats["contact_s"] if stats["contact_s"] is not None else 35.
        motion = study.prior.old.first(towards, end)
        repeated(i, cm, mode, group, start, kind, stats | {"motion_s": motion}, ref)
        if new is not None and new > end:
          new = None
        info = {}
        room = None
        if start:
          wait, choices, blank, messages = waits[mode]
          first = start+1+pair[1]
          if (frames[:start+1] != blank[:start+1] or sent[:first] != messages[:first] or
              trace[1][:2*first] != choices[:2*first]):
            raise ValueError("Anticipated lateral motion")
          recovery_single.check_prefix(trace[0], wait, first/10.)
          room = 18.+cm/100.-float(wait.cols["x"][first*10])
          if group == "aligned" and mode == "margin":
            if not 0. < room <= .45+1e-8 or 18.+cm/100.-wait.cols["x"][first*10-10] <= .45:
              raise ValueError("Bad approach alignment")
          if kind in study.WALK:
            speed = 1.5 if kind == "walk" else 3.
            info = points[mode, speed][start]
            hit = window.verify(info, wait, trace[0], source.scene.gt)
            if info["lag"] and not hit:
              raise ValueError("Avoided a physically excluded event")
        outcomes.append({"plant": pair[0], "delay": pair[1], "cm": cm, "group": group, "start": start/10., "kind": kind,
                         "mode": mode, "run": idx+1, "change_s": new, "motion_s": motion, "receipt_room_m": room,
                         "lag": info.get("lag"), **stats})
  if ref:
    raise ValueError("Omitted primary comparison")
  return outcomes, exclusions


def compare(pair):
  waiting = margin.controls(pair)
  return [margin.batch(pair, waiting, mode) for mode in MODES]


def write(root, out, batches):
  outcomes, exclusions = [], []
  for pair, batch in zip(study.PAIRS, batches, strict=True):
    rows, spans = table(pair, batch, root)
    outcomes.extend(rows)
    exclusions.extend(spans)
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_passage_margin.csv", outcomes)
  moving_trace.write(out/"crossing_passage_spans.csv", exclusions)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool:
    write(args.reports, args.out, pool.map(compare, study.PAIRS))


if __name__ == "__main__":
  main()
