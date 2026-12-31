"""Ablate transverse sight checks when another person is further along the road. Pure SIL."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_body as body, crossing_body_scene as scenes, crossing_body_sil as sil
from openpilot.tools.corolla_sil import crossing_body_score as report, crossing_rays as rays
from openpilot.tools.corolla_sil import moving_replay, moving_trace, recovery_single

OFFSETS = (0, 60, 120, 180, 240, 300)
STARTS = (0, 115, 125, 135)
OTHER = ("alone", "floor", "visible", "missing", "phantom", "stationary")
SLICES = (-.5, 0., .5, 1., 1.5)
RULES = ("buffer", "tail", "margin")


def cases():
  return (*OTHER, *(f"z{offset}_{start}" for offset in OFFSETS for start in STARTS))


def make(name):
  t = np.arange(body.N)
  if name in ("floor", "visible"):
    height = np.interp(t, [50, 58], [1.7, .20 if name == "floor" else .35])
    return scenes.walker(np.zeros(body.N), height)
  if name in ("missing", "phantom", "stationary"):
    return scenes.extend(rays.world("stay"))
  first = scenes.walker(scenes.path(1140, 0))
  if name == "alone":
    return first
  z, start = map(int, name[1:].split("_"))
  x = np.clip(.15*(t-start), 0., 4.8)-4.8 if start else np.full(body.N, -4.8)
  second = scenes.walker(x, offset=z/100.)
  second.scene.gt[:, 1] = 2
  labels = np.vstack((first.scene.gt, second.scene.gt))
  frames = tuple(a+b for a, b in zip(first.frames, second.frames, strict=True))
  return rays.World(replace(first.scene, gt=labels, gps_gt=labels.copy()), frames)


def corridor(boxes, travel):
  """Possible centre locations at several sections. Same 12 m ray measurements for all sections."""
  if boxes is None or travel >= rays.LINE:
    return 0.
  front = travel+moving_replay.BUMPER
  measured = [(s, body.beams(boxes, front, s)) for s in (-1, 1)]
  radius = np.inf
  for offset in SLICES:
    if front >= body.MID+offset:
      return 0.
    cross = np.concatenate([body.view(front-offset, s, depth, 12.) for s, depth in measured])
    radius = min(radius, body.span(cross))
  return radius


class Sweep(scenes.Sensor):
  def __init__(self, name, wide):
    super().__init__(name+("_strip" if wide else "_line"), make(name))
    self.wide = wide
    # The simulator supplies a flagged dropout, or a falsely valid clear image/scan.
    if name in ("missing", "phantom"):
      blank = None if name == "missing" else ()
      self.image[55:120] = [blank]*65
      self.surface[55:120] = [blank]*65

  def capture(self, i, travel):
    key = i, travel
    if not self.wide or key in self.memory:
      return super().capture(i, travel)
    frame = super().capture(i, travel)
    width = corridor(self.surface[i], travel)
    if width > frame.long+1e-9:
      raise ValueError("A multi-section observation added unsupported visibility")
    self.memory[key] = replace(frame, long=width)
    return self.memory[key]


def group(pair):
  return sil.trial(pair, (Sweep(name, wide) for name in cases() for wide in (False, True)), RULES)


def tables(batches):
  rows = []
  for plant, delay, archive, tests in batches:
    records = {(tag, rule): (archive[idx][0], commands) for tag, rule, idx, _, commands in tests}
    for tag, rule, idx, frames, commands in tests:
      name, mode = tag.rsplit("_", 1)
      result = archive[idx][0]
      base, ordinary = records[name+"_line", rule]
      diff = report.compare(result, commands, base, ordinary)
      if rule == "buffer" and mode == "strip":
        if diff is not None:
          raise ValueError("Changed buffer control")
        continue
      if name.startswith("z"):
        offset, start = name.split("_")
        if int(start):
          control = records[offset+"_0_"+mode, rule][0]
          recovery_single.check_prefix(result, control, (int(start)+delay+1)/10.)
      scene = make(name)
      stats = report.score(scene, delay, frames, commands, result)
      raw = moving_replay.score(scene.scene.gt, result, -moving_replay.BUMPER)
      sight = report.sight(frames, commands, delay, stats, rule)
      if raw["contact"] and name.startswith("z") and raw["contact_id"] != 2:
        raise ValueError("Unexpected first pedestrian contact")
      # Tail at +5.23 m belongs only to the original line, not to the second person.
      end = raw["end_s"]
      shift = float(name[1:].split("_")[0])/100. if name.startswith("z") else 0.
      beyond = raw["advanced_m"] > rays.LINE+shift+5.23
      code = stats["result"]
      if not raw["contact"] and not beyond and code == "P":
        code = "U"
      rows.append({"plant": plant, "delay": delay, "scene": name, "mode": mode, "rule": rule, "run": idx+1,
                   "diff_s": diff, "result": code, "release_s": stats["release_s"], "seen_m": sight["seen_m"],
                   "restart_s": stats["restart_s"], "rearm_s": stats["rearm_s"], "front_s": stats["front_s"],
                   "tail_s": report.prior.cross(result.t, result.cols["x"], rays.LINE+shift+5.23, end),
                   "contact_s": raw["contact_s"], "impact_kph": raw["impact_kph"], "min_m": stats["min_m"]})
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--jobs", type=int, default=2)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
    rows = tables(pool.map(group, sil.prev.grid()))
  args.out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(args.out/"crossing_corridor.csv", rows)


if __name__ == "__main__":
  main()
