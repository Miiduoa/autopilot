"""Offline KITTI Tracking Regionlets 2D detections. Requires no images, labels or calibration."""
import io
from pathlib import Path
import zipfile

import numpy as np

from openpilot.tools.corolla_sil.pedestrian_eval import verified

# https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_det_2_regionlets.zip
REGIONLETS_SHA = "aa3fd1d98ea62f86add57a9e65e739bfd2df238f1fea9085e1cc5829c7a3c2f3"

# Frame and unfiltered Pedestrian candidate counts in the reference archive.
_EXPECTED = (
  (154, 13588), (447, 22252), (233, 15965), (144, 7651), (314, 11352),
  (297, 13468), (270, 11854), (800, 32754), (390, 7436), (803, 32331),
  (294, 10446), (373, 31191), (78, 6368), (340, 36683), (106, 5106),
  (376, 20386), (209, 24708), (145, 18343), (339, 12776), (1059, 119566), (837, 19834),
)


def _pedestrians(data: bytes, frames: int, candidates: int) -> np.ndarray:
  rows = []
  for line in data.splitlines():
    fields = line.split()
    if len(fields) != 18:
      raise ValueError("Expected 18 KITTI detection fields")
    if fields[2] != b"Pedestrian":
      continue
    # This release has no track IDs, occlusion labels, orientation or 3D estimates.
    if (fields[1] != b"-1" or fields[3:6] != [b"-1", b"-1", b"-10"] or
        fields[10:17] != [b"-1", b"-1", b"-1", b"-1000", b"-1000", b"-1000", b"-10"]):
      raise ValueError("Unexpected metadata in 2D Regionlets detection")
    left, top, right, bottom = map(float, fields[6:10])
    rows.append((int(fields[0]), left, top, right, bottom, float(fields[17])))

  if len(rows) != candidates:
    raise ValueError("Unexpected Regionlets candidate count")
  boxes = np.asarray(rows, dtype=float)
  frame, x0, y0, x1, y1, _ = boxes.T
  if not np.isfinite(boxes).all() or np.any((x0 < 0) | (y0 < 0) | (x1 <= x0) | (y1 <= y0)):
    raise ValueError("Invalid Regionlets detection")
  # Even frames without annotated pedestrians have proposals in this archive.
  if not np.array_equal(np.unique(frame), np.arange(frames)):
    raise ValueError("Incomplete or out-of-range Regionlets timeline")
  return boxes[np.argsort(frame, kind="stable")]


def load(directory: Path) -> dict[int, np.ndarray]:
  """Load all training sequences as [frame, x0, y0, x1, y1, raw_score] rows.

  Frame and pixel coordinates are zero-based. Higher scores indicate more
  confidence (KITTI devkit/readme.txt). The scores are not probabilities.
  """
  data = verified(directory / "data_tracking_det_2_regionlets.zip", REGIONLETS_SHA)
  with zipfile.ZipFile(io.BytesIO(data)) as archive:
    return {key: _pedestrians(archive.read(f"training/det_02/{key:04d}.txt"), frames, count)
            for key, (frames, count) in enumerate(_EXPECTED)}
