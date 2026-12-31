"""Rebuild selected live-camera examples and isolate sampling, masking and occlusion sensitivity."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import moving_trace, receipt_trace, view_camera, view_replay, view_stream
from openpilot.tools.corolla_sil.moving_gate import Virtual

RUNS = ("77", "78", "86", "88", "89", "104", "c04_188_slow_2", "c13_279_nominal_5")
MODES = ("live40", "dense", "quarter", "three_quarters", "drop_three", "live32", "people_only")


def first_capture(trial):
  stream, (m, result, log) = trial
  n = len(stream.images)
  schedule = (((),)*stream.delay + tuple(stream.reports))[:n]
  plan = Virtual(schedule, False, stopped_hold=12, recheck=True)
  boxes = [[moving_trace.Box(i, -1, depth, None) for depth in row] for i, row in enumerate(schedule)]
  ticks = receipt_trace.tag(boxes, plan, result.cols["x"], log, m["end_s"])
  index, chosen = next((i, t.chosen) for i, t in enumerate(ticks) if t.chosen)
  if index/20. != m["wait_s"] or len({b.received for b in chosen}) != 1:
    raise ValueError("Inconsistent first selection")
  frame = chosen[0].received-stream.delay
  if not 0 <= frame < n-2:
    raise ValueError("Expected a complete three-frame outage")
  return frame


def people_only(group):
  keep = group.pedestrian
  return view_camera.Actors(group.centers[keep], group.axes[keep], group.radius[keep], group.pedestrian[keep])


def perturb(world, start, name):
  normal = view_replay.PROFILES["live40"]
  if name == "dense":
    sample = view_camera.SAMPLES[world.scene.key]
    return replace(world, camera=view_camera.Camera(world.p2, sample.width, sample.height, 1)), normal
  if name == "people_only":
    return replace(world, actors=[people_only(g) for g in world.actors]), normal
  if name == "drop_three":
    return world, replace(normal, missing=tuple(range(start, start+3)))
  if name == "live32":
    return world, replace(normal, pixels=32)
  if name not in ("quarter", "three_quarters"):
    raise ValueError("Unknown perturbation")
  return world, replace(normal, fraction=.25 if name == "quarter" else .75)


def inputs(primary, trial, common_frames, frames):
  """Distinguish physical visibility from frames delivered to the tracker."""
  def boxes(stream, index):
    b = stream.images[index].boxes
    return b[:0] if index in stream.profile.missing else b

  changed = [i for i in range(common_frames) if not np.array_equal(boxes(primary, i), boxes(trial, i))]
  return {"common_frames": common_frames, "tracker_boxes": sum(len(boxes(trial, i)) for i in range(frames)),
          "tracker_different": len(changed), "tracker_first_s": changed[0]/10. if changed else None}


def evaluate(case):
  primary = view_stream.run(case.world, view_replay.PROFILES["live40"], case.plant, case.delay)
  capture = first_capture(primary)
  rows = []
  for name in MODES:
    if name == "live40":
      trial = primary
    else:
      world, profile = perturb(case.world, capture, name)
      trial = view_stream.run(world, profile, case.plant, case.delay)
    summary = view_replay.summarize(case, name, trial)
    comp = view_replay.compare(case, "live40", name, primary, trial)
    if name == "drop_three":
      expected = (capture+case.delay)/10.
      if comp["line_s"] is not None and comp["line_s"] < expected-1e-10:
        raise ValueError("Effect before first missing delivery")
    rows.append({**summary, "reference_capture": case.world.scene.start+capture,
                 **{k: val for k, val in comp.items() if k not in ("base", "other", "frames", "run")},
                 **inputs(primary[0], trial[0], comp["frames"], summary["frames"])})
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  cases = {c.name: c for c in view_replay.study(args.directory, args.reports)}
  rows = []
  with ProcessPoolExecutor(args.jobs) as pool:
    for run, part in zip(RUNS, pool.map(evaluate, [cases[k] for k in RUNS]), strict=True):
      rows.extend(part)
      print(run, len(rows), flush=True)
  moving_trace.write(args.out/"view_stress.csv", rows)


if __name__ == "__main__":
  main()
