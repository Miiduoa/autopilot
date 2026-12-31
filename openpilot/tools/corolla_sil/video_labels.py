"""Offline scoring only. Read the official MOT17 train labels in preview pixel coordinates."""
import configparser
import io
from pathlib import Path
import zipfile

import numpy as np

from openpilot.tools.corolla_sil.pedestrian_eval import verified
from openpilot.tools.corolla_sil.video_detect import CLIPS

# https://motchallenge.net/data/MOT17Labels.zip
LABELS_SHA = "0aa79322e91583369f42f17c4d79a0b145380d8732487bba59272048dc82b2b9"
# Unique IDs and marked pedestrian boxes, counting each physical sequence once.
_COUNTS = {
  "02": (62, 18581), "04": (83, 47557), "05": (133, 6917), "09": (26, 5325),
  "10": (57, 12839), "11": (75, 9436), "13": (110, 11642),
}


def load(path: Path, key: str) -> dict[int, np.ndarray]:
  """Map one-based frame numbers to float rows [id, x0, y0, x1, y1, visibility].

  Keep zero-visibility pedestrians and the full extent of each zero-based,
  half-open box, including portions outside the displayed image.
  """
  if key not in CLIPS:
    raise ValueError(f"Unknown MOT17 train sequence {key}")
  clip = CLIPS[key]
  # DPM, FRCNN and SDP have byte-identical GT. No detector results are loaded.
  name = f"MOT17-{key}-FRCNN"
  with zipfile.ZipFile(io.BytesIO(verified(path, LABELS_SHA))) as archive:
    config = configparser.ConfigParser()
    config.read_string(archive.read(f"train/{name}/seqinfo.ini").decode("ascii"))
    info = config["Sequence"]
    width, height = int(info["imWidth"]), int(info["imHeight"])
    expected_size = (640, 480) if key == "05" else (1920, 1080)
    if (info["name"] != name or int(info["frameRate"]) != clip.fps or int(info["seqLength"]) != clip.count or
        (width, height) != expected_size or width * clip.height != height * clip.width):
      raise ValueError(f"Unexpected sequence metadata for {name}")
    data = archive.read(f"train/{name}/gt/gt.txt")

  rows = np.loadtxt(io.BytesIO(data), delimiter=",", comments=None, ndmin=2)
  if rows.shape[1] != 9 or not np.isfinite(rows).all() or not np.array_equal(rows[:, :8], np.trunc(rows[:, :8])):
    raise ValueError("Malformed MOT17 annotations")
  frame, identity, _, _, w, h, mark, category, visibility = rows.T
  if (np.any((frame < 1) | (frame > clip.count) | (identity < 1) | (w <= 0) | (h <= 0)) or
      np.any((mark < 0) | (mark > 1) | (category < 1) | (category > 12) | (visibility < 0.) | (visibility > 1.))):
    raise ValueError("Out-of-range MOT17 annotations")

  people = rows[(mark == 1) & (category == 1)]
  tracks = people[np.lexsort((people[:, 0], people[:, 1]))]
  if np.any((np.diff(tracks[:, 1]) == 0) & (np.diff(tracks[:, 0]) != 1)):
    raise ValueError("Duplicate frame or gap in pedestrian track")
  if (np.unique(tracks[:, 1]).size, len(tracks)) != _COUNTS[key]:
    raise ValueError(f"Incomplete pedestrian tracks for {name}")

  # Convert one-based left/top before scaling. Width and height are lengths.
  ordered = tracks[np.argsort(tracks[:, 0], kind="stable")]
  frame, identity, left, top, w, h, _, _, visibility = ordered.T
  counts = np.bincount(frame.astype(int), minlength=clip.count + 1)[1:]
  if np.any(counts == 0):
    raise ValueError(f"Missing pedestrian annotations for a frame in {name}")
  x, y = left - 1., top - 1.
  boxes = np.column_stack((identity, x, y, x + w, y + h, visibility))
  boxes[:, 1:5] *= [clip.width / width, clip.height / height] * 2
  return dict(enumerate(np.split(boxes, counts.cumsum()[:-1]), start=1))
