"""Repeat the two sensitive slow-plant windows with and without distance rechecking."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_pedestrian, moving_recheck, moving_trace, moving_virtual
from openpilot.tools.corolla_sil import recheck_response, recovery_probe as probe
from openpilot.tools.corolla_sil.crowd_score import HIGH, LOW
from openpilot.tools.corolla_sil.moving_gate import BUMPER

CASES = (("public", "regionlets", 1, 22), ("faster", "faster", 0, 111))


def at_rest(gt: np.ndarray, result, decisions, start: float | None, end: float) -> dict:
  """Score available labelled positions on the 100 Hz grid from stop through first motion."""
  c = result.cols
  kept = (result.t >= (float("inf") if start is None else start - 1e-10)) & (result.t <= end + 1e-10)
  moving = np.flatnonzero(kept & (c["v_true"] > 0.))
  if moving.size:
    kept[moving[0] + 1:] = False
  ticks = np.flatnonzero(kept)
  covered = 0
  nearest = None
  for i in ticks:
    frame, part = divmod(int(i), 10)
    now = gt[gt[:, 0] == frame]
    people = now[:, [1, 6, 8]]
    if part:
      after = gt[gt[:, 0] == frame + 1]
      _, left, right = np.intersect1d(now[:, 1], after[:, 1], return_indices=True)
      people = people[left] + (after[right][:, [1, 6, 8]] - people[left]) * (part / 10.)
    if not len(people):
      continue
    covered += 1
    offsets = people[:, 1:] - [0., c["x"][i] + BUMPER]
    gaps = np.linalg.norm(offsets - offsets.clip(LOW, HIGH), axis=1)
    for gap, person, (x, dz) in zip(gaps, people[:, 0], offsets, strict=True):
      record = (float(gap), int(i)/100., int(person), float(x), float(dz))
      if nearest is None or record < nearest:
        nearest = record
  columns = ("rest_gap_m", "rest_nearest_s", "rest_person", "rest_x_m", "rest_dz_m")
  return {
    "rest_ticks": len(ticks), "labeled_ticks": covered,
    "rest_line_ticks": sum(kept[5*i] and d.line is not None for i, d in enumerate(decisions)),
    "rest_target_s": moving_trace.first(kept & (c["a_target"] > 0.), 100),
    "rest_pcm_s": moving_trace.first(kept & (c["acc_sent"] > 0.) & (c["pcm_cmd"] > 0.), 100),
    **dict(zip(columns, nearest or (None,)*5, strict=True)),
  }


def events(gt: np.ndarray, result, decisions, end: float) -> dict:
  """Audit the final loss of a selected line up to the first stop or end of scoring."""
  c = result.cols
  keep = (result.t >= 1.) & (result.t <= end + 1e-10)
  stop = moving_trace.first(keep & (c["v_true"] == 0.), 100)
  through = end if stop is None else stop
  times = [i for i, d in enumerate(decisions) if d.line is not None and i/20. <= through + 1e-10]
  last = times[-1] if times else None
  release = None if last is None or (last + 1)/20. > through + 1e-10 else last + 1
  earliest_min = int(np.flatnonzero(keep)[np.argmin(c["v_true"][keep])])
  before = keep & (result.t <= through + 1e-10)
  after_release = before & (result.t >= (release/20. if release is not None else float("inf")))
  counts = np.flatnonzero(after_release & (c["a_target"] > 0.))
  return {
    **at_rest(gt, result, decisions, stop, end),
    "min_kph": float(c["v_true"][earliest_min])*3.6, "min_s": earliest_min/100.,
    "last_line_s": None if last is None else last/20.,
    "loss_s": None if release is None else release/20.,
    "passed_at_loss": None if release is None else bool(decisions[release].candidates),
    "positive_target_s": int(counts[0])/100. if counts.size else None,
    "positive_pcm_s": moving_trace.first(after_release & (c["acc_sent"] > 0.) & (c["pcm_cmd"] > 0.), 100),
  }


def run(directory: Path, cache: Path, reports: Path) -> list[dict]:
  def read(name: str):
    with (reports / f"{name}.csv").open(newline="") as f:
      return list(csv.DictReader(f))
  original, tested, paired = (read(f) for f in ("camera_pedestrian", "moving_recheck", "recovery_recorded"))
  rows = []
  for src, name, delay, index in CASES:
    scene, prior, plant, _ = next(task for task in moving_virtual.cases(directory, cache, src, None, restart=True)
                                  if (task[0].key, task[0].start, task[2], task[3][0][0]) == (15, 30, "slow", name))
    for recheck in (False, True):
      plan = replace(camera_pedestrian.delayed(prior, delay), recheck=recheck)
      for duration in probe.DURATIONS:
        metrics, result, decisions = probe.trial(scene, plan, plant, duration)
        info = {"run": index, "source": name, "method": f"approach_plus_{delay}"}
        if duration == 0:
          moving_trace.verify({**info, **metrics}, (tested if recheck else original)[index])
        if recheck and duration in (0, 60):
          extra = moving_recheck.audit(plan, result.cols["x"], decisions, metrics["end_s"])
          moving_trace.verify({**info, **metrics, **extra, **probe.count(result, metrics["end_s"])}, paired[2*index + int(duration == 60)])
        fields = ("stop_s", "restart_s", "restarts", "occupied_restarts", "contact_s", "impact_kph", "gps_contact_s", "gps_impact_kph",
                  "max_path_z_error_m")
        near = recheck_response.separation(scene.gt, result, metrics["contact"])
        gps = recheck_response.separation(scene.gps_gt, result, metrics["gps_contact"])
        rows.append({**info, "recheck": recheck, "duration_s": duration//20, **{k: metrics[k] for k in fields},
                     "gap_m": near["gap_m"], "gps_gap_m": gps["gap_m"],
                     **events(scene.gt, result, decisions, metrics["end_s"])})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  inputs = ("camera_pedestrian", "moving_recheck", "recovery_recorded")
  if args.csv.suffix != ".csv" or args.csv.resolve() in {(args.reports / f"{n}.csv").resolve() for n in inputs}:
    parser.error("Expected separate CSV output")
  moving_trace.write(args.csv, run(args.directory, args.cache, args.reports))


if __name__ == "__main__":
  main()
