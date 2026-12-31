"""Desktop-only removal of supplemental alerts at the KITTI 0015 crossing.

Primary alerts and the full tracking histories are never edited. Ground-truth
matches are attached only after the anonymous alert schedules are complete.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, brake_window_geometry, crowd_score, edge_replay, focus_drift, focus_pair
from openpilot.tools.corolla_sil import focus_replay, focus_trace, kitti_labels, kitti_motion, moving_eval, moving_trace
from openpilot.tools.corolla_sil import plane_replay, receipt_trace, recheck_response
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.recovery_single import check_prefix

RUNS = ("78", "86", "88", "89")
# L groups all remaining, later reports. These partitions apply to alert
# packets, not the raw crops or the tracker state that produced them.
ARMS = ("prior", "A", "B", "AB", "L", "AL", "BL", "extra", "single", "head", "tail", "late")


def partitions(stream, selected, start, end, delay):
  inside = selected & (stream.frames >= start) & (stream.frames + delay <= end)
  a = inside & (stream.tracks == 4)
  b = inside & (stream.tracks == 5)
  later = inside & ~(a | b)
  if (not np.array_equal(stream.frames[a], np.arange(52, 64)) or not np.array_equal(stream.frames[b], [67])
      or not later.any() or np.any(stream.frames[later] < 89)):
    raise ValueError("Unexpected supplemental tracking history")
  return {"prior": np.zeros_like(inside), "A": a, "B": b, "AB": a | b, "L": later, "AL": a | later, "BL": b | later,
          "extra": inside, "single": a & (stream.frames == 52), "head": a & (stream.frames <= 57), "tail": a & (stream.frames > 57)}


def prepare(directory, cache, focus, reports):
  seq = kitti_labels.load(directory)[15]
  motion = kitti_motion.load(directory, keys=[15])[15]
  wide, center = focus_replay.streams(15, cache, focus)
  a, obs_a = focus_pair.track(wide, seq.frames, seq.p2)
  b, obs_b = focus_pair.track(center, seq.frames, seq.p2)
  cases = []
  for case in focus_replay.study(directory, reports, cache, focus, (15,)):
    if case.name not in RUNS:
      continue
    start, end, delay = case.scene.start, case.scene.end, case.delay
    flags = focus_pair.select(a, b, motion, seq.p2, start)
    masks = partitions(b, flags.new, start, end, delay)
    plans, decisions = {}, {}
    for name, mask in masks.items():
      decision = replace(flags, focus=mask)
      schedules = focus_pair.schedules(a, b, decision, start, end, delay)
      if schedules["prior"] != case.plans["prior"]:
        raise ValueError("Changed primary stream")
      plans[name], decisions[name] = schedules["extra"], decision
    plans["late"], decisions["late"] = case.plans["late"], flags
    if any(plans[k] != case.plans[k] for k in ("prior", "extra")) or len(set(plans.values())) != len(ARMS):
      raise ValueError("Unexpected reference schedules")
    cases.append((replace(case, plans=plans), decisions))
  if tuple(case.name for case, _ in cases) != RUNS:
    raise ValueError("Missing recorded comparison")
  return cases, {"square": (a, moving_eval.owners(seq, obs_a)), "focus": (b, moving_eval.owners(seq, obs_b))}


def crossing(gt, result, end):
  """Signed centre Z relative to the front bumper at two lateral transitions."""
  out = {}
  for person, phase in ((5, "end"), (8, "begin")):
    track = gt[gt[:, 1] == person][:, [0, 6, 8]]
    event, = brake_window_geometry.intervals(track)
    t = event[phase+"_s"]
    z = np.interp(t, track[:, 0]/10., track[:, 2])
    front = np.interp(t, result.t, result.cols["x"]) + BUMPER
    out[f"p{person}_{phase}_s"] = t
    out[f"p{person}_relative_m"] = float(z-front) if t <= end + 1e-10 else None
  return out


def tags(case, name, trace, decision, streams):
  """Link exact depth choices to anonymous source indices, retaining all ties."""
  inputs = [(s, np.arange(len(s.frames))) for s, _ in streams.values()]
  mode = name if name in ("prior", "late") else "extra"
  boxes, keys = focus_trace.packets(case, mode, *inputs, decision)
  _, result, log = trace
  plan = Virtual(case.plans[name], False, stopped_hold=12, recheck=True)
  ticks = receipt_trace.tag(boxes, plan, result.cols["x"], log, result.t[-1])
  chosen = {key: [] for key in keys}
  for tick, choice in enumerate(ticks):
    for item in choice.chosen:
      chosen[item.owner].append(tick)
  packets = []
  for group in boxes:
    for item in group:
      source, frame, index = keys[item.owner]
      stream, owners = streams[source]
      packets.append({"source": source, "frame": frame, "receipt_s": item.received/10., "track": int(stream.tracks[index]),
                      "owner": int(owners[index]), "score": float(stream.score[index]), "line_m": item.bound,
                      "chosen": chosen[item.owner]})
  return packets


def attribute(packets, end):
  rows, picked = [], []
  for packet in packets:
    if packet["receipt_s"] > end + 1e-10:
      continue
    ticks = [i for i in packet["chosen"] if i/20. <= end + 1e-10]
    picked.extend((i, packet["owner"]) for i in ticks)
    rows.append({**{k: v for k, v in packet.items() if k != "chosen"}, "ticks": len(ticks),
                 "pick_s": ticks[0]/20. if ticks else None, "last_s": ticks[-1]/20. if ticks else None})
  out = {}
  for person in (5, 8):
    when = [i/20. for i, p in picked if p == person]
    out[f"pick{person}_s"] = min(when, default=None)
    out[f"last{person}_s"] = max(when, default=None)
  return out, rows


def cuts(scene, base, result):
  a, b = [focus_drift.displacement(scene, x) for x in (base, result)]
  return {f"m{limit}_paired_s": min(focus_drift.prefix(a, limit), focus_drift.prefix(b, limit))/10. for limit in focus_drift.LIMITS}


def evaluate(case, name, baseline, trace, packets):
  metrics, result, log = trace
  before, base, prior_log = baseline
  first = plane_replay.divergence(Virtual(case.plans[name], False, stopped_hold=12, recheck=True), base, prior_log)
  check_prefix(result, base, first)
  if plane_replay.divergence(Virtual(case.plans["prior"], False, stopped_hold=12, recheck=True), result, log) != first:
    raise ValueError("Changed divergence time")
  scene = case.scene
  limits = cuts(scene, base, result)
  added = sum(map(len, case.plans[name])) - sum(map(len, case.plans["prior"]))
  for pose, prefix, gt in (("integrated", "", scene.gt), ("gps", "gps_", scene.gps_gt)):
    stats = crowd_score.score(gt, result, -BUMPER)
    until = stats["end_s"]
    common = min(until, before[prefix+"contact_s"] if before[prefix+"contact"] else float(base.t[-1]))
    ids = {"run": case.name, "arm": name, "pose": pose}
    origins, detail = attribute(packets, until)
    keep = result.t <= common + 1e-10
    drift = focus_drift.displacement(scene, result)
    clipped = drift[np.arange(len(drift))/10. <= until + 1e-10]
    row = {**ids, "start": scene.start, "plant": case.plant, "delay_s": case.delay/10., "added": added,
           "first_s": first, "wait_s": metrics["wait_s"], **origins, **recheck_response.deceleration(result, until),
           "common_s": common, "slower_kph": float(-np.min(3.6*(result.cols["v_true"][keep]-base.cols["v_true"][keep]))),
           **limits, "max_abs_m": float(np.abs(clipped).max()), **crossing(gt, result, until),
           **{k: stats[k] for k in ("peak_decel", "end_s", "contact_ids", "contact_type", "contact_s", "impact_kph")},
           "nearest": metrics[prefix+"nearest_id"], "gap_m": metrics[prefix+"gap_m"], "nearest_s": metrics[prefix+"nearest_s"]}
    if not any(r["pick_s"] == row["wait_s"] and r["ticks"] for r in detail) or row["nearest_s"] > until + 1e-9:
      raise ValueError("Unexplained choice or uncensored proximity")
    yield row, [{**ids, **r} for r in detail]


def run(directory, cache, focus, reports):
  cases, streams = prepare(directory, cache, focus, reports)
  saved = {(r["run"], r["mode"]): r for r in bound_report.read(reports / "focus_replay.csv")}
  drift = {(r["run"], r["mode"]): r for r in bound_report.read(reports / "focus_drift.csv")}
  rows, packets = [], []
  for case, decisions in cases:
    baseline = None
    for name in ARMS:
      # Fresh SIL for each arm, including the controls. Use the single-plan
      # execution path so re-tagging validates all candidate lists too.
      isolated = replace(case, plans={"prior": case.plans[name]})
      _, trace = focus_replay.simulation(isolated, "prior", None)
      if name == "prior":
        baseline = trace
      tagged = tags(case, name, trace, decisions[name], streams)
      for row, detail in evaluate(case, name, baseline, trace, tagged):
        if name in ("prior", "extra", "late"):
          if row["pose"] == "integrated":
            ref = {k: trace[0][k] for k in edge_replay.FIELDS + focus_replay.FIELDS}
            ref.update({k: row[k] for k in ("added", "first_s", "slower_kph")})
            moving_trace.verify(ref, saved[case.name, name])
            if name != "prior":
              moving_trace.verify({k: v for k, v in row.items() if k.endswith("_paired_s")}, drift[case.name, name])
          packets.extend(detail)
        rows.append(row)
      print(case.name, name, row["added"], [(r["contact_ids"], r["impact_kph"]) for r in rows[-2:]], flush=True)
  return rows, packets


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--focus", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  rows, packets = run(args.directory, args.cache, args.focus, args.reports)
  args.out.mkdir(parents=True, exist_ok=True)
  moving_trace.write(args.out/"focus_origin.csv", rows)
  moving_trace.write(args.out/"focus_origin_packets.csv", packets)


if __name__ == "__main__":
  main()
