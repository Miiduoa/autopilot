"""Desktop counterfactuals: replay recorded moving-camera alerts into a straight longitudinal SIL.

The virtual car follows its own speed trajectory. It neither alters what the
recording sees nor steers with the camera. Contact only refers to pedestrian
annotations mapped to the starting camera axes. No feedback to a vehicle.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_moving, kitti_regionlets
from openpilot.tools.corolla_sil.crowd import occupied, validate
from openpilot.tools.corolla_sil.crowd_score import score
from openpilot.tools.corolla_sil.junction import PLANTS, forecast
from openpilot.tools.corolla_sil.kitti_motion import Motion
from openpilot.tools.corolla_sil.moving_eval import reference
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Schedule, Selection, Virtual, compare
from openpilot.tools.corolla_sil.moving_projection import Prediction, anticipate, apply, points, predictions
from openpilot.tools.corolla_sil.sim import ClosedLoop, Result, Scenario, isolated_params

# Retrospective diagnostic windows including three overlapping approaches
# to the same crossing. The last annotated frame is included.
WINDOWS = ((15, 30, 165), (15, 40, 165), (15, 50, 165), (19, 155, 225), (19, 580, 740), (19, 900, 1058))
COMPARISONS = (("stale", 0), ("integrated", 0), ("trend", 0), ("either", 0), ("either", 3), ("either", 12))
EARLY = (("far", 0), ("cross", 0), ("cross", 3))


@dataclass(frozen=True)
class Window:
  key: int
  start: int
  end: int
  speed: float
  poses: np.ndarray
  gt: np.ndarray
  gps_gt: np.ndarray


def relative(poses: np.ndarray, start: int, end: int) -> np.ndarray:
  """Each current camera to the camera at the window start."""
  return np.linalg.inv(poses[start]) @ poses[start:end + 1]


def window(key: int, start: int, end: int, gt: np.ndarray, motion: Motion) -> Window:
  if not 0 <= start < end < len(motion.speed):
    raise ValueError("Window outside the motion record")
  poses = relative(motion.integrated, start, end)
  data = gt[(gt[:, 0] >= start) & (gt[:, 0] <= end)].copy()
  data[:, 0] -= start
  ticks = data[:, 0].astype(int)
  gps_gt = data.copy()
  gps_gt[:, 6:9] = apply(relative(motion.gps, start, end)[ticks], data[:, 6:9])
  data[:, 6:9] = apply(poses[ticks], data[:, 6:9])
  return Window(key, start, end, float(motion.speed[start]), poses, data, gps_gt)


def schedule(start: int, poses: np.ndarray, captures: np.ndarray, prediction: Prediction, hold: int) -> Schedule:
  """Alert selection uses the recorded view. Map each selected capture's depth once.

  Tracked history can be warm, but exclude captures before the start. A new
  nonempty set replaces the previous set. Empty frames expire it after hold.
  """
  if hold < 0:
    raise ValueError("Nonnegative hold expected")
  times = prediction.frame - start
  orig = captures[prediction.index, 0].astype(int) - start
  if np.any(times < orig):
    raise ValueError("Receipt before capture")
  use = (orig >= 0) & (times < len(poses)) & prediction.selected
  local = apply(poses[orig[use]], captures[prediction.index[use], 2:5])
  active: list[list[float]] = [[] for _ in poses]
  for t, z in zip(times[use], local[:, 2], strict=True):
    active[t].append(float(z) - BUMPER - .30)
  lines = []
  saved: tuple[float, ...] = ()
  expires = -1
  for i, values in enumerate(active):
    if values:
      saved, expires = tuple(sorted(values)), i + hold
    lines.append(saved if i <= expires else ())
  return tuple(lines)


@dataclass(frozen=True)
class Decision:
  candidates: tuple[float, ...]
  line: float | None
  acceleration: float
  stop: bool


class Replay(ClosedLoop):
  def __init__(self, lines: Schedule | Virtual, speed: float, plant: str):
    self.lines = lines if isinstance(lines, tuple) else ()
    self.selection = Selection(lines) if isinstance(lines, Virtual) else None
    self.log: list[Decision] = []
    super().__init__(Scenario("moving", (len(lines) - 1) * .1 + .01, v0=speed, set_speed_kph=max(30, round(speed * 3.6))),
                     plant=PLANTS[plant])

  def _perceive(self, t: float, v_ego: float, a_ego: float, states: list):
    tick = round(t * 20.)
    if tick != len(self.log):
      raise RuntimeError("Discontinuous perception clock")
    x = self.car.plant.x
    candidates = self.lines[tick // 2] if self.selection is None else self.selection.at(tick, x)
    line = next((bound for bound in candidates if bound > x), None)
    acceleration, stop = forecast(x, v_ego, a_ego, line or 0., line is not None, None)
    self.log.append(Decision(candidates, line, acceleration, stop))
    self.sc.e2e_accel = ([t], [acceleration])
    radar, model = super()._perceive(t, v_ego, a_ego, states)
    model.action.shouldStop = stop
    return radar, model


def evaluate(scene: Window, lines: Schedule | Virtual, plant: str) -> dict:
  return execute(scene, lines, plant)[0]


def execute(scene: Window, lines: Schedule | Virtual, plant: str, *, loop_factory=Replay) -> tuple[dict, Result, list[Decision]]:
  """Retain the unrounded trajectory and actual anonymous 20 Hz decisions for offline audits."""
  with isolated_params():
    loop = loop_factory(lines, scene.speed, plant)
    result = loop.run()
  validate(result)
  n = scene.end - scene.start
  if len(result.t) != n * 10 + 1 or len(loop.log) != 2 * n + 1 or len(lines) != n + 1:
    raise RuntimeError("Incomplete trajectory")
  stats = score(scene.gt, result, -BUMPER)
  gps = score(scene.gps_gt, result, -BUMPER)
  end = stats["end_s"]
  times = [i / 20. for i, d in enumerate(loop.log) if d.candidates and i / 20. <= end + 1e-10]
  waits = [i / 20. for i, d in enumerate(loop.log) if d.line is not None and i / 20. <= end + 1e-10]
  v = result.cols["v_true"]
  starts = np.flatnonzero((v[:-1] == 0.) & (v[1:] > 0.) & (result.t[1:] <= end + 1e-10)) + 1
  front = result.cols["x"] + BUMPER
  occupied_starts = sum(occupied(scene.gt, result.t[i], front[i]) for i in starts)
  # Divergence is sampled only where a real recorded pose exists, through first contact.
  j = min(math.floor(10. * end + 1e-9), n)
  recorded = scene.poses[:j + 1]
  dz = result.cols["x"][:10 * j + 1:10] - recorded[:, 2, 3]
  differences = compare(lines, result.cols["x"], scene.poses, end) if isinstance(lines, Virtual) and lines.reference is not None else {}
  return {
    "seq": scene.key, "start": scene.start, "end": scene.end, "plant": plant,
    "initial_kph": 3.6 * scene.speed, "set_kph": loop.sc.set_speed_kph, "frames_scored": j + 1,
    "max_path_x_m": float(np.abs(recorded[:, 0, 3]).max()), "max_path_z_error_m": float(np.abs(dz).max()),
    "max_heading_deg": float(np.rad2deg(np.abs(np.arctan2(recorded[:, 0, 2], recorded[:, 2, 2]))).max()),
    "alert_s": times[0] if times else None, "wait_s": waits[0] if waits else None, "waiting_ticks": len(waits),
    "passed_ticks": len(times) - len(waits), "occupied_restarts": occupied_starts,
    **stats, "gps_contact": gps["contact"], "gps_contact_s": gps["contact_s"], "gps_impact_kph": gps["impact_kph"],
    **differences,
  }, result, loop.log


def cases(directory: Path, cache: Path | None, source: str, *, early=False):
  data = kitti_labels.load(directory)
  motion = kitti_motion.load(directory)
  raw = kitti_regionlets.load(directory) if source == "public" else {}
  for key in motion:
    seq = data[key]
    if source == "public":
      annotated = seq.people[:, [0, 1, 6, 7, 8]].copy()
      annotated[:, 1] += 1
      arms = {"labels": annotated, "regionlets": points(seq.p2, reference(seq, raw[key]))}
    else:
      if cache is None:
        raise ValueError("Expected full image caches")
      arms = {source: points(seq.p2, kitti_moving.track(cache, key, source))}
    forecasts = {}
    for name, values in arms.items():
      projected = predictions(values, motion[key])
      forecasts[name] = {p.method: p for p in (anticipate(projected) if early else projected)}
    for k, start, end in WINDOWS:
      if k != key:
        continue
      scene = window(k, start, end, seq.people, motion[k])
      groups = defaultdict(list)
      if source == "public" and not early:
        groups[((),) * (end - start + 1)].append(("blind", "none", 0))
      for name, captures in arms.items():
        for method, hold in EARLY if early else COMPARISONS:
          lines = schedule(start, scene.poses, captures, forecasts[name][method], hold)
          groups[lines].append((name, method, hold))
      for lines, names in groups.items():
        for plant in PLANTS:
          yield scene, lines, plant, names


def run(tasks: list, jobs: int, output: Path, *, evaluator=evaluate) -> None:
  print(f"{len(tasks)} distinct simulations", flush=True)
  with ProcessPoolExecutor(jobs) as pool, output.open("w", newline="") as f:
    writer = None
    inputs = zip(*(task[:3] for task in tasks), strict=True)
    for i, (task, metrics) in enumerate(zip(tasks, pool.map(evaluator, *inputs), strict=True)):
      for name, method, hold in task[3]:
        row = {"run": i, "source": name, "method": method, "hold": hold, **metrics}
        if writer is None:
          writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
          writer.writeheader()
        writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--source", choices=("public", "square", "faster"), default="public")
  parser.add_argument("--cache", type=Path)
  parser.add_argument("--anticipate", action="store_true")
  parser.add_argument("--jobs", type=int, default=2)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  tasks = list(cases(args.directory, args.cache, args.source, early=args.anticipate))
  run(tasks, args.jobs, args.csv)


if __name__ == "__main__":
  main()
