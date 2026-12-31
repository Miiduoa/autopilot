"""Plane consistency check on additional KITTI captures and the earlier 17 selected warning windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, camera_pedestrian, crossing_other, crossing_stress, factor_plane, factor_replay
from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_regionlets, moving_eval, moving_projection, moving_recheck
from openpilot.tools.corolla_sil import moving_replay, moving_trace, plane_replay
from openpilot.tools.corolla_sil.recovery_single import check_prefix


def capture(key, seq, motion, obs, points, previous, *, predict=factor_plane.predict):
  check = predict(points, motion, seq.p2)
  pred = check.reference
  owners = moving_eval.owners(seq, obs)
  early = crossing_other.first_inside(seq, motion)
  later = crossing_other.first_inside(seq, motion, crossing_other.EXTENDED)

  def score(mask):
    return crossing_other.score(seq, points, owners, early, later, mask, pred.original)

  moving_trace.verify(score(pred.proposed), previous)
  removed = score(pred.proposed & ~check.selected)
  return {"seq": key, **score(check.selected), "lost": removed["warnings"], "lost_early": removed["hits"],
          "lost_later": removed["later_hits"], "lost_clear": removed["extended_negative_warn"],
          "lost_unknown": removed["extended_unknown_warn"], "lost_unmatched": removed["unmatched_warn"]}


def cases(directory, reports, *, predict=factor_plane.predict):
  data = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, keys=crossing_other.KEYS)
  archive = kitti_regionlets.load(directory)
  past = {int(r["seq"]): r for r in bound_report.read(reports / "crossing_other.csv") if r["method"] == "proposed"}
  old = [r for r in bound_report.read(reports / "crossing_stress.csv") if r["method"] == "original"]
  rows, inputs = [], {}
  for key in crossing_other.KEYS:
    seq, motion = data[key], motions[key]
    obs = moving_eval.reference(seq, archive[key])
    points = moving_projection.points(seq.p2, obs)
    rows.append(capture(key, seq, motion, obs, points, past[key], predict=predict))
    starts = sorted({int(r["start"]) for r in old if int(r["seq"]) == key})
    for start in starts:
      end = start + crossing_stress.HORIZON
      scene = moving_replay.window(key, start, end, seq.people, motion)
      check = predict(points, motion, seq.p2, start)
      pred = check.reference
      plans = tuple(factor_replay.deliver(points[:, 0], mask, pred.z, start, end, crossing_stress.LAG)
                    for mask in (pred.original, check.selected, pred.proposed))
      inputs[key, start] = scene, plans
  work = [(*inputs[int(r["seq"]), int(r["start"])], r) for r in old]
  if len(inputs) != 17 or len(work) != 34 or len({(s.key, s.start, r["plant"]) for s, _, r in work}) != 34:
    raise ValueError("Incomplete extra-warning cases")
  return rows, work


def run(args):
  window, schedules, saved = args
  plant = saved["plant"]
  baseline, reduced, expanded = schedules
  # Only the warm-up and original schedule are used from this helper.
  case = crossing_stress.Stress(window, plant, int(saved["negative"]), int(saved["extra"]), baseline, expanded, baseline)
  scene, shift, plans = crossing_stress.prepare(case)
  original = plans["original"]
  candidate = replace(original, depths=((),)*crossing_stress.WARM + tuple(tuple(z+shift for z in row) for row in reduced))
  ref = moving_replay.execute(scene, original, plant)
  fields = ("contact_id", "contact_s", "impact_kph", "gps_contact", "gps_contact_s", "wait_s", "stop_s", "restarts",
            "terminal_stop", "max_heading_deg", "max_path_x_m", "max_path_z_error_m")
  base = ref[1]
  result_row = {}
  for plan in dict.fromkeys((original, candidate)):
    metrics, result, decisions = ref if plan == original else moving_replay.execute(scene, plan, plant)
    camera_pedestrian.startup(result.cols["can_valid"], result.cols["enabled"])
    moving_recheck.audit(plan, result.cols["x"], decisions, metrics["end_s"])
    if result.cols["x"][10*crossing_stress.WARM] != shift:
      raise ValueError("Capture position mismatch")
    check_prefix(result, base, (crossing_stress.WARM+crossing_stress.LAG)/10.)
    end = min(metrics["end_s"], ref[0]["end_s"])
    result_row = {"seq": window.key, "start": window.start, "plant": plant, "initial_kph": window.speed*3.6,
                  "capture_kph": float(3.6*result.cols["v_true"][10*crossing_stress.WARM]),
                  **{k: metrics[k] for k in fields}, **crossing_stress.speed_metrics(base, result, end)}
    if plan == original:
      moving_trace.verify(result_row, saved)
  return {**result_row, **plane_replay.count(schedules), "extra_initial": len(reduced[crossing_stress.LAG])-len(baseline[crossing_stress.LAG])}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  rows, work = cases(args.directory, args.reports)
  moving_trace.write(args.out / "plane_capture.csv", rows)
  with ProcessPoolExecutor(args.jobs) as pool:
    result = []
    for r in pool.map(run, work):
      result.append(r)
      print(len(result), r["seq"], r["start"], r["plant"], flush=True)
  moving_trace.write(args.out / "plane_stress.csv", result)


if __name__ == "__main__":
  main()
