"""Pair both grid spacings and an additive rounding test on each 10 Hz moving view."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, edge_support, lattice, lattice_loss, moving_trace, view_replay, view_stream, view_stress

ARMS = {"live40": (2, False), "dense": (1, False), "env2": (2, True), "env1": (1, True)}
PAIRS = (("live40", "dense"), ("env2", "env1"), ("live40", "env2"), ("dense", "env1"))
FIELDS = ("run", "seq", "start", "end", "plant", "delay_s", "profile", "until_s", "frames", "visible", "received",
          "initial_kph", "min_kph", "wait_s", "plan_s", "pcm_s", "decel_s", "stop_s", "restarts", "occupied_restarts",
          "contact_s", "contact_id", "impact_kph", "gap_m", "gps_contact_s", "gps_impact_kph", "gps_gap_m")


def added(stream, delivered):
  """Additional reports vs the original rule on this arm's own observations."""
  cloud = np.concatenate(stream.points)
  raw = edge_support.predict(cloud, view_stream.motion(stream.poses), stream.world.p2, start=0)
  n = sum(map(len, stream.reports[:delivered]))-int((raw.selected & (cloud[:, 0] < delivered)).sum())
  if n < 0:
    raise ValueError("Original reports lost")
  return n


def clear(control):
  """No-report control free of pedestrian contacts under all recorded position offsets."""
  masks = [control[k+"contact_mask"] for k in ("", "gps_")]
  if any(len(m) != 25 or set(m)-set("01") for m in masks):
    raise ValueError("Unexpected offset test")
  return all("1" not in mask for mask in masks)


def summarize(case, name, trial, control):
  stream, (_, result, _) = trial
  summary = view_replay.summarize(case, name, trial)
  follow = view_replay.follower(case, name, trial)
  use = (result.t <= summary["until_s"]+1e-10) & (result.cols["v_true"] > .3)
  peak = float((-result.cols["a_true"][use]).max(initial=0.))
  count = added(stream, max(0, summary["frames"]-case.delay)) if ARMS[name][1] else 0
  return {**{k: summary[k] for k in FIELDS}, "extra_reports": count, "peak_common": peak,
          "empty_clear": clear(control), "check_braking": clear(control) and peak >= 2.,
          **{k: v for k, v in follow.items() if k.startswith("d15_") or k in ("last_tick_s", "d10_contact_s", "d20_contact_s")}}


def verify(case, trials, reports, pairs):
  """Regression checks against saved, rounded fields. No CSV is used for online decisions."""
  name = case.name
  for table, actual in (
    ("view_replay", view_replay.summarize(case, "live40", trials["live40"])),
    ("view_follow", view_replay.follower(case, "live40", trials["live40"])),
  ):
    saved, = [r for r in bound_report.read(reports/(table+".csv")) if r["run"] == name and r["profile"] == "live40"]
    moving_trace.verify(actual, saved)
  if name in view_stress.RUNS:
    saved, = [r for r in bound_report.read(reports/"view_stress.csv") if r["run"] == name and r["profile"] == "dense"]
    row = view_replay.summarize(case, "dense", trials["dense"])
    inputs = view_stress.inputs(trials["live40"][0], trials["dense"][0], pairs[0]["frames"], row["frames"])
    part = {k: v for k, v in pairs[0].items() if k not in ("base", "other", "frames", "run")}
    start = case.world.scene.start+view_stress.first_capture(trials["live40"])
    expected = {**row, "reference_capture": start, **part, **inputs}
    if set(expected) != set(saved):
      raise ValueError("Incomplete dense comparison")
    moving_trace.verify(expected, saved)


def report(case, trials, reports):
  pairs = [view_replay.compare(case, a, b, trials[a], trials[b]) for a, b in PAIRS]
  verify(case, trials, reports, pairs)
  scene = case.world.scene
  control, = [r for r in bound_report.read(reports/"focus_control.csv")
              if (int(r["seq"]), int(r["start"]), int(r["end"]), r["plant"]) == (scene.key, scene.start, scene.end, case.plant)]
  rows = [summarize(case, name, trials[name], control) for name in ARMS]
  for pair in pairs:
    change = pair["line_s"]
    if change is not None and change < case.delay/10.:
      raise ValueError("Effect before earliest possible delivery")
  return rows, pairs


def simulate(case, reports):
  trials = {name: lattice.run(case, *settings) for name, settings in ARMS.items()}
  return *report(case, trials, reports), *lattice_loss.report(case, trials), lattice.trace(case, trials)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  if args.out.resolve() == args.reports.resolve():
    parser.error("Use a temporary output directory")
  args.out.mkdir(parents=True, exist_ok=True)
  cases = view_replay.study(args.directory, args.reports)
  rows, pairs, budget, events, trace = [], [], [], [], []
  with ProcessPoolExecutor(args.jobs) as pool:
    for i, (results, matched, costs, timeline, early) in enumerate(pool.map(simulate, cases, [args.reports]*len(cases)), 1):
      rows.extend(results)
      pairs.extend(matched)
      budget.extend(costs)
      events.extend(timeline)
      trace.extend(early)
      print(i, results[0]["run"], flush=True)
  moving_trace.write(args.out/"lattice_replay.csv", rows)
  moving_trace.write(args.out/"lattice_pairs.csv", pairs)
  moving_trace.write(args.out/"lattice_budget.csv", budget)
  moving_trace.write(args.out/"lattice_event.csv", events)
  moving_trace.write(args.out/"lattice_trace.csv", trace)


if __name__ == "__main__":
  main()
