"""Paired simulation for a supplementary image stream. No real camera, vehicle or actuation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, crossing_replay, edge_replay, focus_drift, focus_image, focus_new, focus_pair
from openpilot.tools.corolla_sil import kitti_detect, kitti_labels, kitti_motion, moving_replay, moving_trace, plane_replay
from openpilot.tools.corolla_sil.moving_gate import Schedule, Virtual

# Fixed supplemental controls. Each start is chosen from historical reports or by clock, never by the new detections.
CONTROLS = ((4, 188, 248), (13, 6, 66), (13, 100, 160), (13, 190, 250), (13, 279, 339), (14, 7, 67))
FIELDS = ("initial_kph", "plan_s", "pcm_s", "max_path_x_m", "max_path_z_error_m", "max_heading_deg")


@dataclass(frozen=True)
class Case:
  name: str
  plant: str
  delay: int
  scene: moving_replay.Window
  plans: dict[str, Schedule]
  saved: dict | None


def streams(key, cache, focus):
  sample = focus_new.SAMPLES[key] if key in focus_new.SAMPLES else focus_image.SAMPLES[key]
  if len(sample.frames) != sample.frames[-1]+1 or sample.frames[0] != 0:
    raise ValueError("Complete sequences required")
  a = kitti_detect.cached(cache, key, "square", sample=sample)
  b = focus_image.cached(focus, key, sample=sample)
  return a, b


def study(directory, reports, cache, focus, keys):
  data = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, keys=sorted(keys))
  rows = [r for r in bound_report.read(reports / "edge_replay.csv") if r["source"] == "square"]
  if [int(r["run"]) for r in rows] != list(range(72, 108)):
    raise ValueError("Missing primary references")
  for key in sorted(keys):
    seq, motion = data[key], motions[key]
    wide, center = streams(key, cache, focus)
    a, _ = focus_pair.track(wide, seq.frames, seq.p2)
    b, _ = focus_pair.track(center, seq.frames, seq.p2)
    for k, start, end in moving_replay.WINDOWS + CONTROLS:
      if k != key:
        continue
      scene = moving_replay.window(key, start, end, seq.people, motion)
      decision = focus_pair.select(a, b, motion, seq.p2, start)
      for plant in ("nominal", "slow"):
        for delay in (2, 3, 5):
          saved = None
          if key in (15, 19):
            saved, = (r for r in rows if (int(r["seq"]), int(r["start"]), int(r["end"]), r["plant"], r["method"])
                      == (key, start, end, plant, f"approach_plus_{delay-2}"))
            name = saved["run"]
          else:
            name = f"c{key:02d}_{start}_{plant}_{delay}"
          plans = focus_pair.schedules(a, b, decision, start, end, delay)
          yield Case(name, plant, delay, scene, plans, saved)


def simulation(case, mode, before):
  primary = Virtual(case.plans["prior"], False, stopped_hold=12, recheck=True)
  current = Virtual(case.plans[mode], False, stopped_hold=12, recheck=True)
  trial = crossing_replay.Trial(case.scene, case.plant, primary, current, {}, {})
  if mode == "prior":
    return None, crossing_replay.execute(trial, primary)
  return edge_replay.compare(trial, current, primary, before)


def evaluate(case, baseline=None):
  if baseline is None:
    _, baseline = simulation(case, "prior", None)
  primary = case.plans["prior"]
  if case.saved is not None:
    moving_trace.verify({k: baseline[0][k] for k in edge_replay.FIELDS}, case.saved)
    if sum(map(len, primary)) != int(case.saved["prior_boxes"])+int(case.saved["added_boxes"]):
      raise ValueError("Original report count changed")
  results = []
  traces = {}
  for mode in focus_pair.MODES:
    plan = case.plans[mode]
    count = plane_replay.count((primary, primary, plan))
    if plan not in traces:
      first, trace = (None, baseline) if mode == "prior" else simulation(case, mode, baseline)
      traces[plan] = (mode, first, trace)
    source, first, trace = traces[plan]
    metrics = trace[0]
    row = {"run": case.name, "seq": case.scene.key, "start": case.scene.start, "end": case.scene.end,
           "plant": case.plant, "delay_s": case.delay/10., "mode": mode, "same_as": None if source == mode else source,
           "boxes": count["original_boxes"], "added": count["extended_extra"], "first_s": first,
           **{k: metrics[k] for k in FIELDS}}
    scores = edge_replay.outcomes(case.scene, baseline, trace)
    rear = edge_replay.rear(baseline, trace, scores["common_end_s"])
    results.append({**row, **scores, **{k.replace("rear_edge_", "rear_"): v for k, v in rear.items()}})
  return results, traces


def run(case):
  rows, traces = evaluate(case)
  return rows, focus_drift.evaluate(case, traces)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--focus", type=Path, required=True)
  parser.add_argument("--extra", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  if args.csv.name != "focus_replay.csv" or args.csv.resolve().parent == args.reports.resolve():
    parser.error("Use a separate temporary CSV")
  cases = list(study(args.directory, args.reports, args.cache, args.focus, (15, 19)))
  cases.extend(study(args.directory, args.reports, args.extra, args.extra, (4, 13, 14)))
  rows, drift = [], []
  with ProcessPoolExecutor(args.jobs) as pool:
    for result, limits in pool.map(run, cases):
      rows.extend(result)
      drift.extend(limits)
      print(len(rows), result[0]["run"], flush=True)
  moving_trace.write(args.csv, rows)
  moving_trace.write(args.csv.with_name("focus_drift.csv"), drift)


if __name__ == "__main__":
  main()
