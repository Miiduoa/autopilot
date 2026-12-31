"""Test additional forecasts on 19 non-development Regionlets clips and offline pressure cases.

All forecasts use recorded detections, with a current camera axis for still
scoring and a fixed axis for replay. Keep original depths for all deliveries.
Scores and annotation matches never feed back into selection.
"""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, camera_pedestrian, crossing_other, crossing_stress, edge_support, factor_replay
from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_regionlets, moving_eval, moving_projection, moving_recheck
from openpilot.tools.corolla_sil import moving_replay, moving_trace, plane_replay
from openpilot.tools.corolla_sil.crossing_stress import HORIZON, LAG, WARM
from openpilot.tools.corolla_sil.recovery_single import check_prefix

MAX_NEW = 6
FIELDS = ("contact_id", "contact_s", "impact_kph", "gps_contact", "gps_contact_s", "wait_s", "stop_s", "restarts",
          "terminal_stop", "max_heading_deg", "max_path_x_m", "max_path_z_error_m")


def added(check):
  if np.any(check.base.selected & ~check.selected):
    raise ValueError("Lost baseline warning")
  return check.selected & ~check.base.selected


def anchor(frames, existing, speed):
  """Choose the earliest additional eligible frame per clip outside all earlier pressure windows."""
  frames = [t for t in frames if all(abs(int(t)-s) > HORIZON for s in existing)]
  picks = crossing_stress.anchors(frames, [], speed)
  return picks[0] if picks else None


def capture(key, seq, obs, points, motion, check, saved):
  owners = moving_eval.owners(seq, obs)
  early = crossing_other.first_inside(seq, motion)
  later = crossing_other.first_inside(seq, motion, HORIZON)
  pred = check.base.reference

  def score(mask, comparison):
    return crossing_other.score(seq, points, owners, early, later, mask, comparison)

  old = score(check.base.selected, pred.original)
  lost = score(pred.proposed & ~check.base.selected, pred.original)
  moving_trace.verify({"seq": key, **old, "lost": lost["warnings"], "lost_early": lost["hits"], "lost_later": lost["later_hits"],
                       "lost_clear": lost["extended_negative_warn"], "lost_unknown": lost["extended_unknown_warn"],
                       "lost_unmatched": lost["unmatched_warn"]}, saved)
  extra = added(check) & (points[:, 4] <= 35.)
  gain = score(extra, check.base.selected)
  row = {"seq": key, **score(check.selected, check.base.selected), "added": gain["warnings"], "added_early": gain["hits"],
         "added_later": gain["later_hits"], "added_clear": gain["extended_negative_warn"],
         "added_unknown": gain["extended_unknown_warn"], "added_unmatched": gain["unmatched_warn"],
         "added_outside_extended": int((extra & ~pred.proposed).sum()), "added_taller": int((extra & check.taller).sum()),
         "added_shorter": int((extra & check.shorter).sum()), "added_both": int((extra & check.taller & check.shorter).sum())}
  # Identity and timing are post-hoc checks. An unknown outcome is distinct
  # both from an observed absence of entry and from an unmatched detection.
  by_id = {(int(t), int(pid)): i for i, (t, pid) in enumerate(seq.people[:, :2])}
  details = []
  for i in np.flatnonzero(extra):
    t, track, person = int(points[i, 0]), int(points[i, 1]), int(owners[i])
    j = by_id[t, person] if person >= 0 else None
    offset = int(later[j]) if j is not None else None
    outcome = ("unmatched" if offset is None else "unknown" if offset == crossing_other.UNKNOWN else "clear" if offset == crossing_other.CLEAR
               else "early" if offset <= crossing_other.HORIZON else "later")
    details.append({"seq": key, "frame": t, "track": track, "person": person if person >= 0 else None,
                    "speed_mps": float(motion.speed[t]), "x_m": float(pred.x[i]), "z_m": float(pred.z[i]),
                    "taller": bool(check.taller[i]), "shorter": bool(check.shorter[i]), "extended": bool(pred.proposed[i]),
                    "outcome": outcome, "entry_s": offset/10. if offset is not None and offset >= 0 else None})
  return row, details


def schedules(points, check, start):
  """Use only original depth, even for a detection restored by a different height assumption."""
  added(check)
  pred = check.base.reference
  return tuple(factor_replay.deliver(points[:, 0], mask, pred.z, start, start+HORIZON, LAG)
               for mask in (pred.original, check.base.selected, check.selected, pred.proposed))


def design(directory: Path, reports: Path, *, captures_only=False):
  data = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, keys=crossing_other.KEYS)
  raw = kitti_regionlets.load(directory)

  def prior(name, column, value):
    return [r for r in bound_report.read(reports / (name+".csv")) if r[column] == value]

  saved = {int(r["seq"]): r for r in prior("near_capture", "limit_m", "20")}
  old = prior("crossing_stress", "method", "original")
  near = prior("near_stress", "limit_m", "20")
  rows, details, previous, extra = [], [], {}, []
  selected = 0
  for key in crossing_other.KEYS:
    seq, motion = data[key], motions[key]
    obs = moving_eval.reference(seq, raw[key])
    points = moving_projection.points(seq.p2, obs)
    current = edge_support.predict(points, motion, seq.p2)
    starts = sorted({int(r["start"]) for r in old if int(r["seq"]) == key})
    candidates = points[added(current) & (points[:, 4] <= 35.), 0].astype(int)
    pick = anchor(candidates, starts, motion.speed) if selected < MAX_NEW else None
    selected += int(pick is not None)
    row, boxes = capture(key, seq, obs, points, motion, current, saved[key])
    rows.append({**row, "pressure_start": pick})
    details.extend(boxes)
    if captures_only:
      continue
    for start in starts + ([] if pick is None else [pick]):
      check = edge_support.predict(points, motion, seq.p2, start)
      plans = schedules(points, check, start)
      scene = moving_replay.window(key, start, start+HORIZON, seq.people, motion)
      if start == pick:
        if len(plans[2][LAG]) <= len(plans[1][LAG]):
          raise ValueError("No additional delivery at the selected capture")
        extra.append((scene, plans))
      else:
        previous[key, start] = scene, plans

  if captures_only:
    return rows, details, [], []
  work = []
  for a, b in zip(old, near, strict=True):
    moving_trace.verify({k: a[k] for k in ("seq", "start", "plant")}, b)
    work.append((*previous[int(a["seq"]), int(a["start"])], a["plant"], a, b))
  if len(previous) != 17 or len(work) != 34 or len({(s.key, s.start, p) for s, _, p, _, _ in work}) != 34:
    raise ValueError("Changed pressure controls")
  return rows, details, work, [(scene, plans, plant, None, None) for scene, plans in extra for plant in moving_replay.PLANTS]


def run(window, schedules, plant, saved, near_saved):
  original, near, edge, extended = schedules
  prior = plane_replay.count((original, near, extended))
  count = plane_replay.count((original, near, edge))
  case = crossing_stress.Stress(window, plant, 0, 0, original, edge, near)
  scene, shift, plans = crossing_stress.prepare(case)
  cache, rows = {}, []
  for name in ("original", "confirmed", "extended"):  # helper slot names for original, near20 and edge, respectively
    plan = plans[name]
    if plan not in cache:
      cache[plan] = moving_replay.execute(scene, plan, plant)
    metrics, result, decisions = cache[plan]
    camera_pedestrian.startup(result.cols["can_valid"], result.cols["enabled"])
    moving_recheck.audit(plan, result.cols["x"], decisions, metrics["end_s"])
    if result.cols["x"][10*WARM] != shift:
      raise ValueError("Capture position mismatch")
    ref, base, _ = cache[plans["original"]]
    check_prefix(result, base, (WARM+LAG)/10.)
    rows.append({"seq": window.key, "start": window.start, "plant": plant, "initial_kph": window.speed*3.6,
                 "capture_kph": float(3.6*result.cols["v_true"][10*WARM]), **{k: metrics[k] for k in FIELDS},
                 **crossing_stress.speed_metrics(base, result, min(metrics["end_s"], ref["end_s"]))})
  if saved is not None:
    moving_trace.verify(rows[0], saved)
    moving_trace.verify({**rows[1], **prior, "extra_initial": len(near[LAG])-len(original[LAG])}, near_saved)
  a, before, _ = cache[plans["confirmed"]]
  b, after, _ = cache[plans["extended"]]
  first = next(((WARM+i)/10. for i, (x, y) in enumerate(zip(near, edge, strict=True)) if x != y), None)
  check_prefix(after, before, first)
  common = min(a["end_s"], b["end_s"])
  diff = crossing_stress.speed_metrics(before, after, common)
  return {**rows[2], "original_boxes": count["original_boxes"], "near_extra": count["kept_extra"],
          "added": count["extended_extra"]-count["kept_extra"], "added_initial": len(edge[LAG])-len(near[LAG]),
          "first_added_s": first, "distinct": len(cache),
          **{"near_"+k: rows[1][k] for k in (*FIELDS, "peak_decel", "speed_loss_kph")},
          "common_end_s": common, **{"vs_near_"+k: diff[k] for k in ("speed_loss_kph", "speed_gain_kph", "max_difference_s", "extra_decel")}}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--captures-only", action="store_true")
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  captures, details, controls, extra = design(args.directory, args.reports, captures_only=args.captures_only)
  moving_trace.write(args.out / "edge_capture.csv", captures)
  moving_trace.write(args.out / "edge_capture_added.csv", details)
  if args.captures_only:
    return
  print(len(controls), "previous and", len(extra), "additional comparisons", flush=True)
  for name, tasks in (("edge_stress", controls), ("edge_stress_extra", extra)):
    rows = []
    for case in tasks:
      rows.append(run(*case))
      print(name, len(rows), rows[-1]["seq"], rows[-1]["start"], rows[-1]["plant"], flush=True)
    if rows:
      moving_trace.write(args.out / (name + ".csv"), rows)


if __name__ == "__main__":
  main()
