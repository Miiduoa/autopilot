"""Replay and attribute the supplemental track ablation on desktop only."""
import argparse
from dataclasses import replace
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, crossing_replay, edge_replay, focus_drift, focus_pair, focus_replay, focus_trace
from openpilot.tools.corolla_sil import focus_unmatched, kitti_labels, kitti_motion, moving_eval, moving_replay, moving_trace, plane_replay, receipt_trace
from openpilot.tools.corolla_sil.moving_gate import Virtual
from openpilot.tools.corolla_sil.recovery_single import check_prefix

FIELDS = ("wait_s", "decel_s", "peak_decel", "contact_s", "contact_id", "impact_kph", "gap_m", "gps_contact_s", "gps_impact_kph", "gps_gap_m")


def score(case, mode, data, baseline, selection, streams):
  metrics, result, log = data
  _, before, prior_log = baseline
  plan = Virtual(case.plans[mode], False, stopped_hold=12, recheck=True)
  first = plane_replay.divergence(plan, before, prior_log)
  check_prefix(result, before, first)
  packets, tags = focus_trace.packets(case, mode, *streams, selection)
  ticks = receipt_trace.tag(packets, plan, result.cols["x"], log, metrics["end_s"])
  chosen = [(i, tags[box.owner]) for i, row in enumerate(ticks) for box in row.chosen]
  if any(len(t.chosen) > 1 for t in ticks):
    raise ValueError("Ambiguous owner in selected example")
  source, capture, owner = chosen[0][1] if chosen else (None, None, None)
  if chosen and chosen[0][0]/20 != metrics["wait_s"]:
    raise ValueError("Unexpected first choice")
  end = min(baseline[0]["end_s"], metrics["end_s"])
  rear = edge_replay.rear(baseline, data, end)
  cut = min(end, *(focus_drift.prefix(focus_drift.displacement(case.scene, r), 2.)/10. for r in (before, result)))
  dv = 3.6*(result.cols["v_true"] - before.cols["v_true"])
  return {"run": case.name, "mode": mode, "boxes": sum(map(len, case.plans["prior"])),
          "added": sum(map(len, plan.depths))-sum(map(len, case.plans["prior"])), "first_s": first,
          "first_source": source, "first_frame": capture, "first_person": owner, "chosen_ticks": len(chosen),
          "focus_ticks": sum(tag[0] == "focus" for _, tag in chosen),
          **{k: metrics[k] for k in FIELDS},
          "common_end_s": end, "slower_kph": float(-dv[result.t <= end + 1e-10].min()),
          "paired_2m_s": cut, "slower_2m_kph": float(-dv[result.t <= cut + 1e-10].min()),
          "rear_base_min_gap_m": rear["rear_base_min_gap_m"], "rear_min_gap_m": rear["rear_edge_min_gap_m"],
          "rear_contact_s": rear["rear_edge_contact_s"]}


def replay(seq, motion, image, prior, *, remaining=False):
  start, end, delay = (int(prior[k]) for k in ("start", "end", "delay_frames"))
  key = int(prior["seq"])
  a, obs_a = focus_pair.track(image[0], seq.frames, seq.p2)
  b, obs_b = focus_pair.track(image[1], seq.frames, seq.p2)
  flags = focus_pair.select(a, b, motion, seq.p2, start)
  check = focus_unmatched.check(b, motion, seq.p2, start)
  plans, masks = focus_unmatched.alternatives(a, b, flags, check.keep, start, end, delay, split=prior["run"] == "c04_188_slow_2")
  if remaining:
    if plans["plane"] in (plans["prior"], plans["confirmed"]):
      raise ValueError("Expected a distinct candidate")
    del plans["confirmed"]
  window = moving_replay.window(key, start, end, seq.people, motion)
  case = focus_replay.Case(prior["run"], prior["plant"], delay, window, plans, None)
  streams = (a, moving_eval.owners(seq, obs_a)), (b, moving_eval.owners(seq, obs_b))
  traces = {}
  old = Virtual(plans["prior"], False, stopped_hold=12, recheck=True)
  for name, schedule in plans.items():
    if schedule not in traces:
      plan = replace(old, depths=schedule)
      trial = crossing_replay.Trial(window, case.plant, old, plan, {}, {})
      traces[schedule] = (name, crossing_replay.execute(trial, plan))
    alias, data = traces[schedule]
    row = score(case, name, data, traces[plans["prior"]][1], replace(flags, confirmed=masks[name]), streams)
    yield {**row, "reused": None if name == alias else alias}


def rows(directory, cache, focus, extra, reports, *, remaining=False):
  data = kitti_labels.load(directory)
  small, large = (13, 19) if remaining else (4, 15)
  motion = kitti_motion.load(directory, keys=(small, large))
  samples = {small: focus_replay.streams(small, extra, extra), large: focus_replay.streams(large, cache, focus)}
  source = bound_report.read(reports/"focus_replay.csv")
  saved = {(r["run"], r["mode"]): r for r in source}
  for row in source:
    run = row["run"]
    applies = ((int(row["seq"]), int(row["start"])) in ((13, 279), (19, 155), (19, 580)) if remaining
               else run.startswith("c04_188_") or run in ("77", "86"))
    if row["mode"] != "prior" or not applies:
      continue
    key = int(row["seq"])
    settings = {**row, "delay_frames": round(float(row["delay_s"])*10)}
    for current in replay(data[key], motion[key], samples[key], settings, remaining=remaining):
      if current["mode"] in ("prior", "confirmed"):
        ref = saved[run, current["mode"]]
        moving_trace.verify({k: current[k] for k in current.keys() & ref.keys()}, ref)
      print(run, current["mode"], current["added"], current["peak_decel"], current["reused"], flush=True)
      yield current


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--remaining", action="store_true", help="Replay the other windows with distinct candidate schedules")
  for key in ("cache", "focus", "extra", "reports", "csv"):
    parser.add_argument("--"+key, type=Path, required=True)
  args = parser.parse_args()
  moving_trace.write(args.csv, list(rows(args.directory, args.cache, args.focus, args.extra, args.reports, remaining=args.remaining)))


if __name__ == "__main__":
  main()
