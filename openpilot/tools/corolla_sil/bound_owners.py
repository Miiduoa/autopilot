"""Offline attribution of the six crossing comparisons with lost shadow bounds.

The original gate observes the same simulated positions as the tested proposal.
It does not drive a second vehicle. Match IDs are attached only after replay.
"""
import argparse
import csv
from dataclasses import dataclass
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from openpilot.tools.corolla_sil import camera_pedestrian, crossing_forecast, crossing_replay, kitti_labels, kitti_motion, kitti_moving
from openpilot.tools.corolla_sil import kitti_regionlets, moving_eval, moving_projection, moving_replay, moving_trace, receipt_trace
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual
from openpilot.tools.corolla_sil.moving_trace import Box, Tick
from openpilot.tools.corolla_sil.pedestrian_eval import verified

REPORTS = Path(__file__).resolve().parents[3] / "docs/altis/research"
FILES = {"extended": "crossing_replay.csv", "confirmed": "crossing_checked.csv"}
DELAY = LAG + 1  # approach_plus_1 on 10 Hz images


@dataclass(frozen=True)
class Detection(Box):
  track: int
  added: bool


def boxes(scene: moving_replay.Window, cloud: np.ndarray, owner: np.ndarray, pred: crossing_forecast.Forecast,
          mask: np.ndarray) -> list[list[Box]]:
  """Independently assign each selected capture to its delayed receipt, preserving ties."""
  labels = {(int(r[0]), int(r[1])): float(r[8]) for r in scene.gt}
  result: list[list[Box]] = [[] for _ in scene.poses]
  for i in np.flatnonzero(mask):
    frame = int(cloud[i, 0]) - scene.start
    if not 0 <= frame < len(result) - DELAY:
      continue
    pid = int(owner[i])
    z = float(pred.z[i])
    error = z - labels[frame, pid] if pid >= 0 else None
    result[frame + DELAY].append(Detection(frame + DELAY, pid, z, error, int(cloud[i, 1]), not pred.original[i]))
  return result


def shadow(plan: Virtual, travel: np.ndarray) -> list[moving_replay.Decision]:
  """Reconstruct only the old candidate set and line. No planning or acceleration simulation."""
  selector = Selection(plan)
  result = []
  for i, x in enumerate(travel[::5]):
    candidates = selector.at(i, float(x))
    line = next((v for v in candidates if v > x), None)
    result.append(moving_replay.Decision(candidates, line, 0., False))
  return result


def describe(tick: int, start: int, travel: np.ndarray, old: list[Tick], new: list[Tick]) -> dict:
  """Require an unambiguous ordinary replacement. Fail on unexpected causes or ties."""
  x = float(travel[5 * tick])
  if len(old[tick].chosen) != 1 or new[tick].chosen or len(new[tick].candidates) != 1:
    raise ValueError("Expected one former line and a unique replacement without an active line")
  a, b = old[tick].chosen[0], new[tick].candidates[0]
  if not isinstance(a, Detection) or not isinstance(b, Detection) or a.added or not b.added:
    raise ValueError("Expected an original and a newly admitted detection")
  at = 2 * b.received
  if not (a.received < b.received and at <= tick and a in new[at - 1].candidates and b in new[at].candidates and
          a.bound > x >= b.bound and 0. < b.depth - travel[5 * at] <= 35.):
    raise ValueError("Not explained by replacing a still-valid row with a passed bound")
  chosen_on_receipt = b in new[at].chosen
  if chosen_on_receipt != (b.bound > travel[5 * at]):
    raise ValueError("Unexpected line at receipt")
  row = {
    "tick": tick, "time_s": tick / 20., "travel_m": x,
    "cause": "passed_after_receipt" if chosen_on_receipt else "passed_at_receipt",
    "old_chosen_before_replace": a in new[at - 1].chosen,
  }
  for prefix, box in (("old", a), ("new", b)):
    receipt = float(travel[10 * box.received])
    fields = {
      "capture": start + box.received - DELAY, "receipt_s": box.received / 10., "track": box.track,
      "owner": box.owner, "depth_m": box.depth, "depth_error_m": box.error,
      "receipt_range_m": box.depth - receipt, "range_m": box.depth - x, "bound_m": box.bound, "gap_m": box.bound - x,
    }
    row.update({f"{prefix}_{k}": v for k, v in fields.items()})
  return row


def build_trial(scene: moving_replay.Window, motion: kitti_motion.Motion, obs: list[np.ndarray], seq: kitti_labels.Sequence,
                saved: dict, arm: str):
  cloud = moving_projection.points(seq.p2, obs)
  start, end = scene.start, scene.end
  checked = arm == "confirmed"
  base, changed = crossing_replay.schedules(cloud, motion, start, end, require_prior=checked)
  cross = next(p for p in moving_projection.anticipate(moving_projection.predictions(cloud, motion)) if p.method == "cross")
  reference = moving_replay.schedule(start, scene.poses, cloud, cross, 3)
  old, new = (camera_pedestrian.delayed(Virtual(rows, False, reference=reference, stopped_hold=12, recheck=True), 1)
              for rows in (base, changed))
  trial = crossing_replay.Trial(scene, saved["plant"], old, new, {}, saved)
  return trial, cloud


def inspect(scene: moving_replay.Window, motion: kitti_motion.Motion, obs: list[np.ndarray], seq: kitti_labels.Sequence,
            saved: dict, arm: str) -> list[dict]:
  trial, cloud = build_trial(scene, motion, obs, seq, saved, arm)
  old, new, start = trial.old, trial.new, scene.start
  checked = arm == "confirmed"
  metrics, result, decisions = crossing_replay.execute(trial, new)
  end_s = metrics["end_s"]
  audit = crossing_replay.shadow(old, result, decisions, end_s)
  extra = [len(b) - len(a) for a, b in zip(old.depths, new.depths, strict=True)]
  moving_trace.verify({**metrics, **audit, "extra_boxes": sum(extra), "extra_frames": sum(n > 0 for n in extra),
                       "method": "approach_plus_1", "hold": 12}, saved)

  owner = moving_eval.owners(seq, obs)
  pred = crossing_forecast.forecast(cloud, motion, start)
  mask = crossing_forecast.confirmed(cloud, pred) if checked else pred.proposed
  travel = result.cols["x"]
  before = receipt_trace.tag(boxes(scene, cloud, owner, pred, pred.original), old, travel, shadow(old, travel), end_s)
  after = receipt_trace.tag(boxes(scene, cloud, owner, pred, mask), new, travel, decisions, end_s)
  rows = []
  for tick, (a, b) in enumerate(zip(before, after, strict=True)):
    if a.chosen and not b.chosen:
      rows.append({"run": saved["run"], "arm": arm, "source": saved["source"], "plant": saved["plant"],
                   "seq": scene.key, "start": start, "end_s": end_s, **describe(tick, start, travel, before, after)})
  if len(rows) != audit["shadow_missing"]:
    raise ValueError("Incomplete shadow attribution")
  return rows


def affected_scenes(directory: Path, cache: Path, reports: Path):
  seq = kitti_labels.load(directory)[15]
  motion = kitti_motion.load(directory, keys=[15])[15]
  archive = verified(directory / "data_tracking_det_2_regionlets.zip", kitti_regionlets.REGIONLETS_SHA)
  with ZipFile(io.BytesIO(archive)) as z:
    raw = kitti_regionlets._pedestrians(z.read("training/det_02/0015.txt"), *kitti_regionlets._EXPECTED[15])
  obs = {"regionlets": moving_eval.reference(seq, raw), "square": kitti_moving.track(cache, 15, "square")}
  for arm, name in FILES.items():
    with (reports / name).open(newline="") as stream:
      affected = [r for r in csv.DictReader(stream) if r["extended"] == "True" and int(r["shadow_missing"])]
    if sorted(int(r["run"]) for r in affected) != [25, 85, 88]:
      raise ValueError("Unexpected set of lost bounds")
    for r in affected:
      scene = moving_replay.window(15, int(r["start"]), int(r["end"]), seq.people, motion)
      yield scene, motion, obs[r["source"]], seq, r, arm


def investigate(directory: Path, cache: Path, reports: Path) -> list[dict]:
  return [row for args in affected_scenes(directory, cache, reports) for row in inspect(*args)]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, default=REPORTS)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() in {(args.reports / f).resolve() for f in FILES.values()}:
    parser.error("Expected separate CSV output")
  rows = investigate(args.directory, args.cache, args.reports)
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
