"""Read prerecorded MOT17 public FRCNN detections for a separate offline comparison.

MOTChallenge supplied the detections separately from the WebM previews.
Only the sequence metadata and anonymous detection table are opened in the archive.
"""
import configparser
import io
from pathlib import Path
import zipfile

import numpy as np

from openpilot.tools.corolla_sil.pedestrian_eval import verified
from openpilot.tools.corolla_sil.video_detect import CLIPS
from openpilot.tools.corolla_sil.video_labels import LABELS_SHA
from openpilot.tools.corolla_sil.video_tracker import LOW


def public_boxes(archive: Path, key: str) -> list[np.ndarray]:
  """One [x0, y0, x1, y1, score] array per frame, including empty frames.

  Boxes use zero-based, half-open preview coordinates. Sort by descending
  confidence within a frame, retaining file order for equal scores.
  """
  if key not in CLIPS:
    raise ValueError(f"Unknown MOT17 train sequence {key}")
  clip = CLIPS[key]
  name = f"MOT17-{key}-FRCNN"
  with zipfile.ZipFile(io.BytesIO(verified(archive, LABELS_SHA))) as source:
    config = configparser.ConfigParser()
    config.read_string(source.read(f"train/{name}/seqinfo.ini").decode("ascii"))
    info = config["Sequence"]
    width, height = int(info["imWidth"]), int(info["imHeight"])
    expected_size = (640, 480) if key == "05" else (1920, 1080)
    if (info["name"] != name or int(info["frameRate"]) != clip.fps or int(info["seqLength"]) != clip.count or
        (width, height) != expected_size or width * clip.height != height * clip.width):
      raise ValueError(f"Unexpected sequence metadata for {name}")
    data = source.read(f"train/{name}/det/det.txt")

  # In this release the seven columns end with confidence. The ID field is always -1.
  rows = np.loadtxt(io.BytesIO(data), delimiter=",", comments=None, ndmin=2) if data.strip() else np.empty((0, 7))
  if rows.shape[1] != 7 or not np.isfinite(rows).all():
    raise ValueError("Malformed FRCNN detections")
  frame, identity, left, top, w, h, score = rows.T
  if np.any((frame < 1) | (frame > clip.count) | (frame != np.floor(frame)) | (identity != -1)):
    raise ValueError("Invalid frame or detection ID")
  x, y = left - 1., top - 1.
  if np.any((score < 0.) | (score > 1.)) or np.any((x < 0.) | (y < 0.) | (w <= 0.) | (h <= 0.) | (x + w > width) | (y + h > height)):
    raise ValueError("Invalid FRCNN box or confidence")

  keep = score >= LOW
  boxes = np.column_stack((x, y, x + w, y + h, score))[keep]
  boxes[:, :4] *= [clip.width / width, clip.height / height] * 2
  # The source file interleaves frames. Stable grouping also preserves tied detections.
  order = np.lexsort((-score[keep], frame[keep]))
  boundaries = np.searchsorted(frame[keep][order], np.arange(2, clip.count + 1))
  return np.split(boxes[order], boundaries)
