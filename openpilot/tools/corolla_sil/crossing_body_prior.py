"""Replay all R38 onsets on the held trajectory; reject any input mismatch instead of assuming a stop."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_body as body, crossing_body_scene as scenes, crossing_body_sil as sil
from openpilot.tools.corolla_sil import crossing_rays as rays, crossing_side as side, crossing_side_phase as phase, crossing_side_sil as prev
from openpilot.tools.corolla_sil import moving_replay, moving_trace


def check(plant, delay, result, expected, controls):
  cache = {}
  data = []
  if np.any(expected != (np.arange(len(expected)) >= 2*delay)):
    raise ValueError("Expected continuous hold from first delivery")
  for name in phase.ENDS:
    for tick in (*phase.TICKS, 0):
      subject = phase.turning(name, tick) if tick else side.Sensor(name)
      world = scenes.extend(subject.world)
      frames = []
      for i, x in enumerate(result.cols["x"][::10]):
        boxes = world.frames[i]
        if (boxes, x) not in cache:
          cache[boxes, x] = body.observe(subject.camera, boxes, boxes, x)
        frames.append(cache[boxes, x])
      measured = moving_replay.score(world.scene.gt, result, -moving_replay.BUMPER)
      if measured["contact"] or not measured["terminal_stop"] or measured["restarts"]:
        raise ValueError("Unexpected result on stationary trace")
      peaks = []
      for rule, (field, _) in body.CHECKS.items():
        gate = body.Gate(rule, delay)
        delivered = [body.Frame(rays.Evidence())]*delay+frames[:-delay]
        flags = np.array([gate.step(f) for f in delivered])
        np.testing.assert_array_equal(sil.audit(frames, rule, delay), flags)
        np.testing.assert_array_equal(prev.actual(flags, result), expected)
        peaks.append(max(getattr(f, field) for f in delivered[60:]))
      prior = controls[plant, str(delay), name]
      data.append({"plant": plant, "delay": delay, "scene": name, "turn": tick or None,
                   "watch": prior["outcomes"][tick-80] if tick else "P", "result": "S",
                   "stop_s": measured["stop_s"], "gap_m": rays.LINE-measured["advanced_m"],
                   "max_image": peaks[0], "max_short": peaks[2], "max_long": peaks[3]})
  return data


def run(reports):
  for r in bound_report.read(reports/"crossing_side.csv"):
    if r["rule"] == "watch" and r["scene"] in phase.ENDS and not r["passed_s"]:
      raise ValueError("Expected passing control")
  controls = {(r["plant"], r["delay"], r["scene"]): r for r in bound_report.read(reports/"crossing_side_phase.csv") if r["rule"] == "watch"}
  rows = []
  for plant, delay in prev.grid():
    _, result, applied = sil.simulate(scenes.Sensor("x240_0"), plant, delay, "tail")
    rows.extend(check(plant, delay, result, applied, controls))
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  rows = run(args.reports)
  args.out.mkdir(parents=True, exist_ok=True)
  moving_trace.write(args.out/"crossing_body_prior.csv", rows)


if __name__ == "__main__":
  main()
