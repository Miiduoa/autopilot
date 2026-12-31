"""Recreate additional warnings on other sequences with a straight virtual vehicle.

Use one second of synthetic warm-up, then align longitudinal positions at
the selected capture. Selection is retrospective. All subsequent responses
use detector inputs alone. No camera feedback or steering is modeled.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_pedestrian, crossing_forecast, crossing_other, crossing_replay
from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_regionlets, moving_eval, moving_recheck, moving_replay, moving_trace
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_gate import Schedule, Virtual
from openpilot.tools.corolla_sil.moving_projection import points
from openpilot.tools.corolla_sil.recovery_single import check_prefix

WARM = 10
HORIZON = crossing_other.EXTENDED


@dataclass(frozen=True)
class Stress:
  scene: moving_replay.Window
  plant: str
  negative: int
  extra: int
  baseline: Schedule
  extended: Schedule
  checked: Schedule


def anchors(frames, negative, speed):
  """Include every known negative, then cover extra frames with nonoverlapping samples where possible."""
  kept = {int(t) for t in frames if speed[t] >= .5 and t + HORIZON < len(speed)}
  chosen = kept.intersection(negative)
  for t in sorted(kept):
    if all(abs(t - prior) > HORIZON for prior in chosen):
      chosen.add(t)
  return sorted(chosen)


def trials(directory: Path):
  data = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, keys=crossing_other.KEYS)
  raw = kitti_regionlets.load(directory)
  work = []
  selection = []
  for key, motion in motions.items():
    seq = data[key]
    observations = moving_eval.reference(seq, raw[key])
    cloud = points(seq.p2, observations)
    pred = crossing_forecast.forecast(cloud, motion)
    extra = np.flatnonzero(pred.proposed & ~pred.original & (pred.z <= 35.))
    # Archived labels are used solely for selection and grading of stress cases.
    owners = moving_eval.owners(seq, observations)
    entry = crossing_other.first_inside(seq, motion, HORIZON)
    labels = {(int(t), int(pid)): value for (t, pid), value in zip(seq.people[:, :2], entry, strict=True)}
    frames = cloud[extra, 0].astype(int)
    negative = [int(t) for t, i in zip(frames, extra, strict=True)
                if labels.get((t, owners[i])) == crossing_other.CLEAR]
    chosen = anchors(frames, negative, motion.speed)
    counts = {
      "seq": key, "extra": len(extra), "negative": len(negative),
      "slow": int((motion.speed[frames] < .5).sum()),
      "short": int(((motion.speed[frames] >= .5) & (frames + HORIZON >= seq.frames)).sum()),
      "eligible_frames": len({int(t) for t in frames if motion.speed[t] >= .5 and t + HORIZON < seq.frames}),
      "starts": len(chosen), "negative_included": sum(negative.count(t) for t in chosen),
    }
    selection.append(counts)
    for start in chosen:
      end = start + HORIZON
      scene = moving_replay.window(key, start, end, seq.people, motion)
      old, new = crossing_replay.schedules(cloud, motion, start, end)
      if len(new[LAG]) <= len(old[LAG]):
        raise ValueError("Expected extra observations at the selected capture")
      _, checked = crossing_replay.schedules(cloud, motion, start, end, require_prior=True)
      if checked[LAG] != old[LAG]:
        raise ValueError("Cannot confirm before the second in-window capture")
      for plant in moving_replay.PLANTS:
        work.append(Stress(scene, plant, negative.count(start), int((frames == start).sum()), old, new, checked))
  return selection, work


def align(scene: moving_replay.Window, shift: float) -> moving_replay.Window:
  def labels(gt):
    shifted = gt.copy()
    shifted[:, 0] += WARM
    shifted[:, 8] += shift
    return shifted

  poses = scene.poses.copy()
  poses[:, 2, 3] += shift
  prefix = np.repeat(np.eye(4)[None], WARM, axis=0)
  prefix[:, 2, 3] = np.linspace(0., shift, WARM, endpoint=False)
  return replace(scene, start=0, end=WARM+HORIZON, poses=np.concatenate((prefix, poses)),
                 gt=labels(scene.gt), gps_gt=labels(scene.gps_gt))


def prepare(case: Stress):
  clip = case.scene
  # Use a short independent warm-up to obtain actual simulated displacement.
  empty = np.empty((0, 11))
  warm = moving_replay.Window(-1, 0, WARM, clip.speed, np.repeat(np.eye(4)[None], WARM+1, axis=0), empty, empty)
  trace = moving_replay.execute(warm, ((),)*(WARM+1), case.plant)[1]
  shift = float(trace.cols["x"][-1])
  scene = align(clip, shift)
  first = case.baseline[:LAG] + (case.extended[LAG],) + case.baseline[LAG+1:]
  plans = {}
  for name, schedule in (("original", case.baseline), ("first", first), ("extended", case.extended), ("confirmed", case.checked)):
    levels = ((),)*WARM + tuple(tuple(z + shift for z in row) for row in schedule)
    plans[name] = Virtual(levels, False, stopped_hold=12, recheck=True)
  return scene, shift, plans


def speed_metrics(base, result, end_s: float) -> dict:
  c = result.cols
  use = (result.t >= WARM/10.) & (result.t <= end_s + 1e-10)
  dv = 3.6 * (base.cols["v_true"][use] - c["v_true"][use])
  da = base.cols["a_true"][use] - c["a_true"][use]
  at = int(np.flatnonzero(use)[np.argmax(dv)])
  speed = 3.6 * c["v_true"][use]
  return {"peak_decel": float((-c["a_true"][use & (c["v_true"] > .3)]).max(initial=0.)),
          "speed_loss_kph": float(dv.max()), "speed_gain_kph": float(-dv.min()), "extra_decel": float(da.max()),
          "max_difference_s": at / 100., "original_at_difference_kph": 3.6*float(base.cols["v_true"][at]),
          "at_difference_kph": 3.6*float(c["v_true"][at]), "minimum_kph": float(speed.min()),
          "largest_drop_kph": float((np.maximum.accumulate(speed) - speed).max())}


def evaluate(case: Stress):
  clip = case.scene
  scene, shift, plans = prepare(case)
  rows = []
  ref = None
  cache = {}
  for name, plan in plans.items():
    if plan not in cache:
      cache[plan] = moving_replay.execute(scene, plan, case.plant)
    metrics, result, decisions = cache[plan]
    c = result.cols
    moving_recheck.audit(plan, c["x"], decisions, metrics["end_s"])
    camera_pedestrian.startup(c["can_valid"], c["enabled"])
    if c["x"][WARM*10] != shift:
      raise ValueError("Capture position mismatch")
    if ref is None:
      ref = (result, metrics["end_s"])
    base, cutoff = ref
    check_prefix(result, base, (WARM+LAG)/10.)
    fields = ("contact_id", "contact_s", "impact_kph", "gps_contact", "gps_contact_s", "wait_s", "stop_s", "restarts",
              "terminal_stop", "max_heading_deg", "max_path_x_m", "max_path_z_error_m")
    rows.append({"seq": clip.key, "start": clip.start, "plant": case.plant, "negative": case.negative, "extra": case.extra,
                 "method": name, "initial_kph": 3.6*clip.speed, "capture_kph": 3.6*float(c["v_true"][WARM*10]),
                 "same_as_first": plan == plans["first"], **{k: metrics[k] for k in fields},
                 **speed_metrics(base, result, min(cutoff, metrics["end_s"]))})
  for row in rows:
    row["distinct"] = len(cache)
  return rows, scene, plans, cache


def run(case: Stress) -> list[dict]:
  return evaluate(case)[0]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  selection, work = trials(args.directory)
  moving_trace.write(args.out / "crossing_selection.csv", selection)
  print(len(work), "plant/window comparisons", flush=True)
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = []
    for trial in pool.map(run, work):
      rows.extend(trial)
      print(len(rows)//4, trial[0]["seq"], trial[0]["start"], flush=True)
  moving_trace.write(args.out / "crossing_stress.csv", rows)


if __name__ == "__main__":
  main()
