"""Offline KITTI label sensitivity to category, lateral extent and camera-relative band limits.

All masks refer to sampled instants. A false entry does not establish free space.
No ego trajectory, collision geometry or output to a vehicle is modeled.
"""
import argparse
import csv
from dataclasses import dataclass
import io
import math
from pathlib import Path
import zipfile

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels
from openpilot.tools.corolla_sil.pedestrian_eval import verified


@dataclass(frozen=True)
class Band:
  """Frame masks. Class columns are Pedestrian, Cyclist, and all other named labels."""
  center: np.ndarray
  extent: np.ndarray
  expanded_x: np.ndarray
  expanded_z: np.ndarray
  annotated: np.ndarray
  ignored: np.ndarray
  distant: np.ndarray  # same categories, 20 < center depth <= 35 m, |X| <= 1.20 m

  @property
  def people(self) -> np.ndarray:
    return self.center[:, 0]

  @property
  def other(self) -> np.ndarray:
    return self.center[:, 1:].any(axis=1)

  @property
  def wider(self) -> np.ndarray:
    return (self.center | self.extent).any(axis=1)

  @property
  def near(self) -> np.ndarray:
    return self.expanded_x | self.expanded_z


def _band(text: str, frames: int) -> Band:
  center = np.zeros((frames, 3), dtype=bool)
  extent = np.zeros_like(center)
  distant = np.zeros_like(center)
  expanded_x, expanded_z, annotated, ignored = np.zeros((4, frames), dtype=bool)
  for line in text.splitlines():
    fields = line.split()
    if len(fields) != 17:
      raise ValueError("Expected 17 KITTI label fields")
    t, kind = int(fields[0]), fields[2]
    if not 0 <= t < frames:
      raise ValueError("Frame outside the KITTI sequence")
    annotated[t] = True
    if kind == "DontCare":
      ignored[t] = True
      continue

    values = tuple(map(float, fields[10:17]))
    height, width, length, x, _, z, yaw = values
    if not all(map(math.isfinite, values)) or min(height, width, length) <= 0. or abs(yaw) > math.pi:
      raise ValueError("Invalid KITTI box geometry")
    # Some named vehicles have centers at or behind the camera.
    category = 0 if kind == "Pedestrian" else 1 if kind == "Cyclist" else 2
    distant[t, category] |= 20. < z <= 35. and abs(x) <= 1.20
    if not 0. < z <= 24.:
      continue
    x = abs(x)
    if kind == "Pedestrian":
      expanded_x[t] |= x <= 1.50 and z <= 20.
      expanded_z[t] |= x <= 1.20
    if z <= 20.:
      center[t, category] |= x <= 1.20
      # KITTI devkit/readme.txt defines local X along length and Z along width.
      # Project the rotated box on X, retaining the center depth test.
      half_span = (abs(math.cos(yaw)) * length + abs(math.sin(yaw)) * width) / 2.
      extent[t, category] |= x <= .90 + half_span

  # The pinned sequences have labels at both ends but may have internal gaps.
  if not annotated[0] or not annotated[-1]:
    raise ValueError("Incomplete KITTI timeline")
  return Band(center, extent, expanded_x, expanded_z, annotated, ignored, distant)


def load(directory: Path) -> dict[int, Band]:
  """Read every training sequence in the pinned KITTI Tracking annotation archive."""
  data = verified(directory / "data_tracking_label_2.zip", kitti_labels.LABELS_SHA)
  with zipfile.ZipFile(io.BytesIO(data)) as archive:
    return {key: _band(archive.read(f"training/label_02/{key:04d}.txt").decode("ascii"), frames)
            for key, (frames, _, _) in enumerate(kitti_labels._EXPECTED)}


def summary(key: int, band: Band) -> dict:
  person, other = band.people, band.other
  occupied = np.flatnonzero(person)
  # Do not infer a transition outside the clip or across a frame with no annotation rows.
  observed = band.annotated[:-1] & band.annotated[1:]
  return {
    "seq": key, "frames": len(person), "unannotated_frames": int((~band.annotated).sum()), "dontcare_frames": int(band.ignored.sum()),
    "people_frames": len(occupied), "first_people_frame": int(occupied[0]) if occupied.size else None,
    "last_people_frame": int(occupied[-1]) if occupied.size else None,
    "people_at_start": int(person[0]), "people_at_end": int(person[-1]),
    "entries": int((observed & ~person[:-1] & person[1:]).sum()), "exits": int((observed & person[:-1] & ~person[1:]).sum()),
    "cyclist_frames": int(band.center[:, 1].sum()), "remaining_frames": int(band.center[:, 2].sum()),
    "other_frames": int(other.sum()), "other_without_people": int((other & ~person).sum()),
    "cyclist_without_people": int((band.center[:, 1] & ~person).sum()),
    "people_extent_frames": int(band.extent[:, 0].sum()), "cyclist_extent_frames": int(band.extent[:, 1].sum()),
    "remaining_extent_frames": int(band.extent[:, 2].sum()), "wider_frames": int(band.wider.sum()),
    "extent_without_center": int((band.wider & ~(person | other)).sum()),
    "expanded_x_frames": int(band.expanded_x.sum()), "expanded_z_frames": int(band.expanded_z.sum()),
    "near_frames": int(band.near.sum()), "near_without_people": int((band.near & ~person).sum()),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  rows = [summary(key, band) for key, band in load(args.directory).items()]
  args.csv.parent.mkdir(exist_ok=True, parents=True)
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  main()
