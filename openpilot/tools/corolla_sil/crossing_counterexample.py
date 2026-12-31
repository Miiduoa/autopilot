"""Toggle only the first extra report for a newly observed side contact (run 111).

Compare the actual anonymous schedules with and without that single detection.
Annotations identify owners and score first contacts only after freezing inputs.
No external controls or vehicle I/O.
"""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_pedestrian, crossing_forecast, crossing_replay, kitti_labels, kitti_motion, kitti_moving
from openpilot.tools.corolla_sil import moving_eval, moving_recheck, moving_replay, moving_trace, recheck_response
from openpilot.tools.corolla_sil.crowd_score import score
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.moving_projection import points
from openpilot.tools.corolla_sil.recovery_single import check_prefix


def flip(base, extended, confirmed):
  """Hold the rest of each schedule fixed in a two by three comparison."""
  if not len(base) == len(extended) == len(confirmed):
    raise ValueError("Different replay horizons")
  index = next((i for i, (a, b) in enumerate(zip(base, extended, strict=True)) if a != b), None)
  if index is None or confirmed[index] != base[index]:
    raise ValueError("Need an unconfirmed first extra report")
  before, after = base[index], extended[index]
  diff = list(after)
  for z in before:
    diff.remove(z)
  if len(diff) != 1:
    raise ValueError("Expected exactly one additional box")
  arms = {}
  for name, rows in (("original", base), ("extended", extended), ("confirmed", confirmed)):
    for enabled, reports in ((False, before), (True, after)):
      arms[name, enabled] = rows[:index] + (reports,) + rows[index+1:]
  return index, diff[0], arms


def at_entry(track, person, t, result):
  """Relative longitudinal location at a fixed evaluation instant. No interpolation through missing annotations."""
  frames = track[track[:, 1] == person]
  before = int(np.floor(10*t))
  if sum((frames[:, 0] == before) | (frames[:, 0] == before + 1)) != 2:
    raise ValueError("Missing pedestrian at lateral entry")
  z = float(np.interp(t, frames[:, 0]/10., frames[:, 8]))
  x = float(np.interp(t, frames[:, 0]/10., frames[:, 6]))
  if abs(abs(x) - 1.2) > 1e-7:
    raise ValueError("Expected lateral contact")
  front = BUMPER + float(np.interp(t, result.t, result.cols["x"]))
  return {"entry_s": t, "front_m": front, "person_z_m": z, "relative_z_m": z-front}


def investigate(directory: Path, cache: Path) -> list[dict]:
  seq = kitti_labels.load(directory)[15]
  motion = kitti_motion.load(directory, keys=[15])[15]
  start, end = 30, 165
  obs = kitti_moving.track(cache, 15, "faster")
  cloud = points(seq.p2, obs)
  base, extended = crossing_replay.schedules(cloud, motion, start, end)
  _, confirmed = crossing_replay.schedules(cloud, motion, start, end, require_prior=True)
  frame, z, plans = flip(base, extended, confirmed)
  capture = frame - LAG + start
  pred = crossing_forecast.forecast(cloud, motion, start)
  i, = np.flatnonzero((cloud[:, 0] == capture) & pred.proposed & ~pred.original)
  if z != pred.z[i]:
    raise ValueError("Unexpected depth of additional report")
  owner = int(moving_eval.owners(seq, obs)[i])
  window = moving_replay.window(15, start, end, seq.people, motion)
  runs = {}
  for key, schedule in plans.items():
    plan = Virtual(schedule, False, stopped_hold=12, recheck=True)
    metrics, result, choices = moving_replay.execute(window, plan, "slow")
    moving_recheck.audit(plan, result.cols["x"], choices, metrics["end_s"])
    camera_pedestrian.startup(result.cols["can_valid"], result.cols["enabled"])
    runs[key] = metrics, result, choices
  ref = runs["original", False][1]
  probe = runs["extended", True][0]
  if probe["contact_type"] != "side" or probe["contact_id"] != 8:
    raise ValueError("Did not reproduce the observed side contact")
  instant = probe["contact_s"]
  rows = []
  for (name, enabled), (metrics, result, choices) in runs.items():
    check_prefix(result, ref, frame/10.)
    gps = score(window.gps_gt, result, -BUMPER)
    observation = choices[2*frame]
    if observation.line != (z-BUMPER-.30 if enabled else None):
      raise ValueError("Incorrect first line")
    fields = ("contact_id", "contact_type", "contact_s", "impact_kph")
    precontact = metrics["end_s"] >= instant
    rows.append({"run": 111, "rest": name, "include_first": enabled, "capture": capture, "receipt_s": frame/10.,
                 "track": int(cloud[i, 1]), "person": owner, "estimate_x_m": float(pred.x[i]), "estimate_z_m": z,
                 "vx": float(pred.vx[i]), "median": float(pred.slope[i]), "first_line_m": observation.line,
                 "wait_s": metrics["wait_s"], **recheck_response.deceleration(result, metrics["end_s"]),
                 **{k: metrics[k] for k in fields}, **{"gps_" + k: gps[k] for k in fields},
                 **(at_entry(window.gt, 8, instant, result) if precontact else
                    dict.fromkeys(("entry_s", "front_m", "person_z_m", "relative_z_m")))})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected CSV output")
  moving_trace.write(args.csv, investigate(args.directory, args.cache))


if __name__ == "__main__":
  main()
