"""Post-hoc KITTI label diagnostics for receipt-clear, swept-same-person cases.

One row per (sequence, start, person). Visibility, box size and camera distance
cover every label from the first in-window annotation through the latest source
capture behind a first swept report, inclusive. Windows can share a track.
Lateral entry uses the whole in-window track, in the axes at the window start.
Neither labels nor later poses are supplied to the detector or controller.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels, kitti_motion
from openpilot.tools.corolla_sil.crowd_score import HIGH
from openpilot.tools.corolla_sil.kitti_motion import DT
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_projection import apply
from openpilot.tools.corolla_sil.road_eval import write

POSES = ("integrated", "gps")
Key = tuple[int, int, int]


def groups(rows: list[dict]) -> dict[Key, list[dict]]:
  result: dict[Key, list[dict]] = {}
  seen = set()
  for row in rows:
    if row["receipt_outcome"] != "0" or row["swept_outcome"] != "S":
      continue
    pair = int(row["run"]), row["pose"]
    if pair in seen or pair[1] not in POSES:
      raise ValueError("Duplicate or invalid run and pose")
    seen.add(pair)
    key = int(row["seq"]), int(row["start"]), int(row["person"])
    result.setdefault(key, []).append(row)
  if not result:
    raise ValueError("No receipt-clear, swept-same-person comparisons")
  return result


def entry(track: np.ndarray, poses: np.ndarray, start: int) -> tuple[str, float | None, float | None]:
  """First interpolated crossing of |X| <= 1.20 m. No depth or bumper test.

  A first label already in the strip gives no known crossing instant. Use
  consecutive annotations only, as in the continuous contact scorer.
  """
  frames = track[:, 0].astype(int)
  if not len(track) or np.any(np.diff(frames) != 1) or np.any(track[:, 1] != track[0, 1]):
    raise ValueError("Expected one continuous pedestrian track")
  xyz = apply(np.linalg.inv(poses[start]) @ poses[frames], track[:, 6:9])
  x, z = xyz[:, 0], xyz[:, 2]
  if abs(x[0]) <= HIGH[0]:
    return "already_inside", None, None
  # Orient the initial side outwards. Even a crossing between two outside
  # samples on opposite sides passes the boundary on the initial side.
  outward = x * np.sign(x[0])
  hits = np.flatnonzero(outward <= HIGH[0])
  if not len(hits):
    return "unobserved", None, None
  i = int(hits[0])
  fraction = (outward[i-1] - HIGH[0]) / (outward[i-1] - outward[i])
  t = (frames[i-1] - start + fraction) * DT
  depth = z[i-1] + fraction * (z[i] - z[i-1])
  return "left" if x[0] < 0. else "right", float(t), float(depth)


def visibility(prefix: np.ndarray, start: int) -> dict:
  """Raw tracking codes. Pixel extents are floating box spans, not visible pixels."""
  result = {"frames": len(prefix)}
  for name, col, count in (("occ", 10, 4), ("trunc", 9, 3)):
    labels = prefix[:, col]
    if not np.isin(labels, np.arange(count)).all():
      raise ValueError("Unexpected KITTI tracking code")
    for k in range(count):
      result[f"{name}{k}"] = int((labels == k).sum())
  obscured = prefix[np.isin(prefix[:, 10], [1, 2]), 0]
  result["first_obscured_s"] = float((obscured[0] - start) * DT) if len(obscured) else None
  result["last_obscured_s"] = float((obscured[-1] - start) * DT) if len(obscured) else None
  for name, values in (("width_px", prefix[:, 4] - prefix[:, 2]), ("height_px", prefix[:, 5] - prefix[:, 3]),
                       ("camera_z_m", prefix[:, 8]), ("camera_xz_range_m", np.hypot(prefix[:, 6], prefix[:, 8]))):
    result[f"min_{name}"] = float(values.min())
    result[f"max_{name}"] = float(values.max())
  return result


def summarize(key: Key, rows: list[dict], people: np.ndarray, motion: kitti_motion.Motion) -> dict:
  seq, start, person = key
  end = int(rows[0]["end"])
  if not 0 <= start < end < len(motion.speed) or any(int(r["end"]) != end for r in rows):
    raise ValueError("Inconsistent window")
  track = people[(people[:, 0] >= start) & (people[:, 0] <= end) & (people[:, 1] == person)]
  if not len(track):
    raise ValueError("Missing in-window pedestrian labels")
  first = int(track[0, 0]) - start
  stamps = []
  for r in rows:
    times = np.array([r[f"{field}_s"] for field in ("label", "capture", "receipt", "swept")], dtype=float)
    if not np.isfinite(times).all() or not np.allclose(times, np.rint(times / DT) * DT, rtol=0., atol=1e-8):
      raise ValueError("Expected 10 Hz timestamps")
    label, capture, receipt, swept = np.rint(times / DT).astype(int)
    delay = LAG + int(r["method"].removeprefix("approach_plus_"))
    if (label != first or delay < LAG or receipt - capture != delay or
        not label <= capture <= receipt <= swept <= end - start or swept - delay > track[-1, 0] - start):
      raise ValueError("Stages do not agree with the track or delivery delay")
    stamps.append((capture, receipt, swept, swept - delay))

  result = {"seq": seq, "start": start, "end": end, "person": person, "runs": len({r["run"] for r in rows}),
            "sources": "+".join(sorted({r["source"] for r in rows})), "label_s": first * DT}
  for name, ticks in zip(("capture", "receipt", "swept", "swept_capture"), np.array(stamps).T, strict=True):
    result[f"min_{name}_s"] = float(ticks.min() * DT)
    result[f"max_{name}_s"] = float(ticks.max() * DT)
  prefix = track[track[:, 0] <= start + max(stamp[-1] for stamp in stamps)]
  result.update(visibility(prefix, start))
  # Keep unknown occlusion separate even when it occurs only after the prefix.
  result.update(window_labels=len(track), window_occ3=int((track[:, 10] == 3).sum()))
  for pose in POSES:
    side, t, z = entry(track, getattr(motion, pose), start)
    result[f"{pose}_rows"] = sum(r["pose"] == pose for r in rows)
    result[f"{pose}_from"] = side
    result[f"{pose}_entry_s"] = t
    result[f"{pose}_entry_z_m"] = z
  return result


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--probe", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == args.probe.resolve():
    parser.error("Expected a separate output CSV")
  with args.probe.open(newline="") as f:
    selected = groups(list(csv.DictReader(f)))
  labels = kitti_labels.load(args.directory)
  motions = kitti_motion.load(args.directory, keys=sorted({k[0] for k in selected}))
  rows = [summarize(k, selected[k], labels[k[0]].people, motions[k[0]]) for k in sorted(selected)]
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, rows)


if __name__ == "__main__":
  main()
