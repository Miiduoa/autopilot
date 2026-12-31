"""Post-hoc diagnosis of the complete 3.2 s pedestrian negatives in crossing_stress.

Each row is one capture, shared across simulated plants. Freeze all proposals
before matching pedestrian annotations. Frame/ID lists describe captures with
in-window delivery, before virtual distance filtering or any control response.
The diagnostic does not run a vehicle simulation.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_forecast as cf
from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_regionlets, moving_eval
from openpilot.tools.corolla_sil.kitti_motion import DT
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_projection import apply, points
from openpilot.tools.corolla_sil.road_eval import write

STRESS = Path(__file__).resolve().parents[3] / "docs/altis/research/crossing_stress.csv"
STEPS = round(cf.EXTENDED / DT)


def geometry(labels: np.ndarray, poses: np.ndarray, start: int, person: int) -> dict:
  """Minimum |X| uses all depths. Other pedestrian occupancy uses 0 < Z <= 35 m."""
  t, ids = labels[:, :2].astype(int).T
  target = ids == person
  if not np.array_equal(t[target], np.arange(start, start + STEPS + 1)):
    raise ValueError("Expected a complete track through the last frame")
  x, _, z = apply(np.linalg.inv(poses[start]) @ poses[t], labels[:, 6:9]).T
  inside = (abs(x) <= cf.BAND) & (z > 0.) & (z <= 35.)
  other = inside & ~target
  return {
    "min_abs_x_m": float(np.min(abs(x[target]))), "inside_frames": int(inside[target].sum()),
    "other_frames": len(np.unique(t[other])), "other_people": "+".join(map(str, np.unique(ids[other]))),
  }


def fit(x: np.ndarray) -> tuple[float, float]:
  """Unclipped ordinary least squares and median pairwise slopes over consecutive captures."""
  if len(x) < 3:
    raise ValueError("Need at least three captures")
  t = np.arange(len(x)) * DT
  left, right = np.triu_indices(len(t), 1)
  return float(np.polyfit(t, x, 1)[0]), float(np.median((x[right] - x[left]) / (t[right] - t[left])))


def at_depth(p2: np.ndarray, xyz: np.ndarray, z: np.ndarray) -> np.ndarray:
  """Scoring ablation only. Hold detected box rays fixed, substitute labeled Z."""
  center = -np.linalg.solve(p2[:, :3], p2[:, 3])
  scale = (z - center[2]) / (xyz[:, 2] - center[2])
  return center + (xyz - center) * scale[:, None]


def history(seq: kitti_labels.Sequence, poses: np.ndarray, cloud: np.ndarray, pred: cf.Forecast,
            ids: np.ndarray, rows: tuple[int, ...]) -> dict:
  """Compare the warm fit with the suffix matched continuously to the same person."""
  i = rows[-1]
  start, person = int(cloud[i, 0]), ids[i]
  a = np.array(rows)
  vx, median = fit(pred.x[a])
  if len(rows) != pred.count[i] or not np.allclose(np.clip([vx, median], -2.5, 2.5), [pred.vx[i], pred.slope[i]]):
    raise ValueError("Warm history does not reproduce the forecast")
  different = np.flatnonzero(ids[a] != person)
  suffix = a[different[-1] + 1:] if len(different) else a
  stats = {
    "history_ids": " ".join(map(str, ids[a])), "raw_vx": vx, "raw_median": median,
    "vx": float(pred.vx[i]), "median": float(pred.slope[i]), "matched_suffix": len(suffix),
    "suffix_vx": None, "suffix_median": None, "label_vx": None, "depth_substituted_vx": None,
  }
  if len(suffix) >= 3:
    frames = cloud[suffix, 0].astype(int)
    gt = seq.people
    matched = gt[(gt[:, 1] == person) & np.isin(gt[:, 0], frames)]
    if not np.array_equal(matched[:, 0], frames):
      raise ValueError("Missing labels for matched history")
    transform = np.linalg.inv(poses[start]) @ poses[frames]
    corrected = at_depth(seq.p2, cloud[suffix, 2:], matched[:, 8])
    stats["suffix_vx"], stats["suffix_median"] = fit(pred.x[suffix])
    stats["label_vx"] = fit(apply(transform, matched[:, 6:9])[:, 0])[0]
    stats["depth_substituted_vx"] = fit(apply(transform, corrected)[:, 0])[0]
  return stats


def reports(frames: np.ndarray, ids: np.ndarray, histories: list[tuple[int, ...]],
            original: np.ndarray, extra: np.ndarray, confirmed: np.ndarray, start: int) -> dict:
  """Use absolute capture frame=person tokens. -1 means unmatched, never a new identity."""
  def show(mask):
    return " ".join(f"{frames[j]}={ids[j]}" for j in np.flatnonzero(mask))

  later = extra & (frames > start) & (frames + LAG <= start + STEPS)
  mixed = []
  for i in np.flatnonzero(later):
    owners = ids[list(histories[i])]
    if len(np.unique(owners[owners >= 0])) > 1:
      mixed.append(f"{frames[i]}=" + "/".join(map(str, owners)))
  return {
    "original_at_start": show(original & (frames == start)), "later_extra": show(later),
    "later_confirmed": show(later & confirmed), "mixed_histories": " ".join(mixed),
  }


def evaluate(key: int, starts: list[int], seq: kitti_labels.Sequence, motion: kitti_motion.Motion, raw: np.ndarray) -> list[dict]:
  obs = moving_eval.reference(seq, raw)
  cloud = points(seq.p2, obs)
  frames, tracks = cloud[:, :2].astype(int).T
  histories = list(cf.histories(frames, tracks))
  plans = [cf.forecast(cloud, motion, start) for start in starts]
  checked = [cf.confirmed(cloud, pred) for pred in plans]
  ids = moving_eval.owners(seq, obs)
  rows = []
  for start, pred, confirmed in zip(starts, plans, checked, strict=True):
    extra = pred.proposed & ~pred.original
    hits = np.flatnonzero(extra & (frames == start) & (pred.z <= 35.))
    if len(hits) != 1 or ids[hits[0]] < 0 or confirmed[hits[0]]:
      raise ValueError("Expected one matched addition at the start without prior in-window support")
    i = int(hits[0])
    person = int(ids[i])
    labels = seq.people[(seq.people[:, 0] >= start) & (seq.people[:, 0] <= start + STEPS)]
    row = {"seq": key, "start": start, "person": person, "track": int(tracks[i]),
           "est_x_m": float(pred.x[i]), "est_z_m": float(pred.z[i])}
    for name in ("integrated", "gps"):
      result = geometry(labels, getattr(motion, name), start, person)
      row.update({f"{name}_{field}": value for field, value in result.items()})
    if row["integrated_inside_frames"]:
      raise ValueError("Selected track is not a complete negative")
    row.update(history(seq, motion.integrated, cloud, pred, ids, histories[i]))
    row.update(reports(frames, ids, histories, pred.original, extra, confirmed, start))
    rows.append(row)
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--stress", type=Path, default=STRESS)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == args.stress.resolve():
    parser.error("Expected a separate CSV output")
  with args.stress.open(newline="") as stream:
    cases = sorted({(int(r["seq"]), int(r["start"])) for r in csv.DictReader(stream) if int(r["negative"])})
  keys = sorted({k for k, _ in cases})
  labels = kitti_labels.load(args.directory)
  motions = kitti_motion.load(args.directory, keys=keys)
  raw = kitti_regionlets.load(args.directory)
  rows = []
  for key in keys:
    starts = [s for k, s in cases if k == key]
    rows.extend(evaluate(key, starts, labels[key], motions[key], raw[key]))
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, rows)


if __name__ == "__main__":
  main()
