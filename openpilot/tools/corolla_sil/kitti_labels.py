"""Offline KITTI tracking training annotations and left color camera projections."""
from dataclasses import dataclass
import io
import math
from pathlib import Path
import zipfile

import numpy as np

from openpilot.tools.corolla_sil.pedestrian_eval import verified

# https://s3.eu-central-1.amazonaws.com/avg-kitti/ tracking archives
LABELS_SHA = "6ad1fa0125e3cddcbe4d182e41cd12a854a11b0c733b26c706595f6db5c254e0"
CALIB_SHA = "281b8824e82a0710685d0ab641d3f243cffb7af05aebfda550ecfa225742c463"

# Per sequence: training seqmap frame count, unique Pedestrian IDs, pedestrian boxes.
# The last column of evaluate_tracking.seqmap.training equals max(label frame) + 1.
_EXPECTED = (
  (154, 2, 22), (447, 3, 112), (233, 1, 180), (144, 0, 0), (314, 5, 65),
  (297, 0, 0), (270, 0, 0), (800, 2, 67), (390, 0, 0), (803, 1, 29),
  (294, 2, 30), (373, 5, 201), (78, 1, 64), (340, 42, 929), (106, 2, 122),
  (376, 11, 752), (209, 19, 2027), (145, 9, 782), (339, 0, 0), (1059, 62, 6088), (837, 0, 0),
)


@dataclass(frozen=True)
class Sequence:
  """Camera P2 and rows [frame, id, x0, y0, x1, y1, x, y, z, truncated, occluded].

  Frames and image coordinates are zero-based. XYZ is the 3D box's bottom
  center in camera coordinates (metres). Occlusion code 3 denotes unknown.
  """
  p2: np.ndarray
  frames: int
  people: np.ndarray


def _projection(text: str, camera: int = 2) -> np.ndarray:
  if camera not in (2, 3):
    raise ValueError("Expected a color camera")
  rows = [line.split()[1:] for line in text.splitlines() if line.split()[:1] == [f"P{camera}:"]]
  if len(rows) != 1 or len(rows[0]) != 12:
    raise ValueError(f"Expected one 3 by 4 P{camera} matrix")
  p2 = np.array(rows[0], dtype=float).reshape(3, 4)
  if (not np.isfinite(p2).all() or not np.array_equal(p2[2, :3], [0., 0., 1.]) or
      p2[0, 0] <= 0. or p2[1, 1] <= 0. or p2[0, 1] != 0. or p2[1, 0] != 0.):
    raise ValueError("Invalid rectified camera projection")
  return p2


def _people(text: str, frames: int, tracks: int, boxes: int) -> np.ndarray:
  rows = []
  classes: dict[int, str] = {}
  seen: set[tuple[int, int]] = set()
  timeline: set[int] = set()
  for line in text.splitlines():
    fields = line.split()
    if len(fields) != 17:
      raise ValueError("Expected 17 KITTI tracking fields")
    frame, identity = map(int, fields[:2])
    kind = fields[2]
    if not 0 <= frame < frames:
      raise ValueError("Frame outside training sequence")
    timeline.add(frame)
    if kind == "DontCare":
      if identity != -1:
        raise ValueError("Unexpected DontCare identity")
      continue
    if identity < 0 or classes.setdefault(identity, kind) != kind or (frame, identity) in seen:
      raise ValueError("Invalid, reused or duplicate track identity")
    seen.add((frame, identity))
    if kind != "Pedestrian":
      continue

    truncated, occluded = map(int, fields[3:5])
    values = list(map(float, fields[5:]))
    alpha, x0, y0, x1, y1, h, w, length, x, y, z, yaw = values
    if (truncated not in (0, 1, 2) or occluded not in (0, 1, 2, 3) or not all(map(math.isfinite, values)) or
        min(h, w, length, z) <= 0. or max(abs(yaw), abs(alpha)) > math.pi or not (0. <= x0 < x1 and 0. <= y0 < y1)):
      raise ValueError("Invalid pedestrian annotation")
    # Preserve the original floating boundaries, including slight frame overhang.
    rows.append((frame, identity, x0, y0, x1, y1, x, y, z, truncated, occluded))

  # There can be unlabeled frames inside a sequence, including frames without DontCare.
  if 0 not in timeline or frames - 1 not in timeline:
    raise ValueError("Incomplete tracking sequence")
  rows.sort()
  last: dict[int, int] = {}
  for frame, identity, *_ in rows:
    if identity in last and frame != last[identity] + 1:
      raise ValueError("Discontinuous pedestrian track")
    last[identity] = frame
  if (len(last), len(rows)) != (tracks, boxes):
    raise ValueError("Unexpected pedestrian counts")
  return np.asarray(rows, dtype=float).reshape(-1, 11)


def load(directory: Path) -> dict[int, Sequence]:
  """Verify the pinned training archives, including sequences without pedestrians."""
  labels = verified(directory / "data_tracking_label_2.zip", LABELS_SHA)
  calib = verified(directory / "data_tracking_calib.zip", CALIB_SHA)
  result = {}
  with zipfile.ZipFile(io.BytesIO(labels)) as gt, zipfile.ZipFile(io.BytesIO(calib)) as camera:
    for key, (frames, tracks, boxes) in enumerate(_EXPECTED):
      p2 = _projection(camera.read(f"training/calib/{key:04d}.txt").decode("ascii"))
      people = _people(gt.read(f"training/label_02/{key:04d}.txt").decode("ascii"), frames, tracks, boxes)
      result[key] = Sequence(p2, frames, people)
  return result
