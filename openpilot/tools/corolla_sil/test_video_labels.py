"""Synthetic in-memory labels. No MOT imagery, annotations or network required."""
from collections.abc import Mapping
from dataclasses import replace
import hashlib
import io
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np

from openpilot.tools.corolla_sil import video_labels

# Unsorted rows, one unmarked pedestrian, and a marked non-pedestrian.
ROWS = """3,7,1919,1079,5,3,1,1,0
2,7,-2,-1,7,5,1,1,0.25
1,7,1,1,1,1,1,1,1
2,4,3,9,10,10,1,1,0.5
1,5,1,1,10,10,0,1,1
2,6,1,1,10,10,1,2,1
"""


def synthetic(rows: str = ROWS, *, key: str = "13", counts: tuple[int, int] = (2, 4), change: Mapping[str, int | str] | None = None) -> dict[int, np.ndarray]:
  clip = replace(video_labels.CLIPS[key], count=3)
  name = f"MOT17-{key}-FRCNN"
  scale = 1 if key == "05" else 2
  info = {"name": name, "frameRate": clip.fps, "seqLength": clip.count, "imWidth": clip.width * scale, "imHeight": clip.height * scale}
  if change:
    info.update(change)
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, "w") as archive:
    archive.writestr(f"train/{name}/seqinfo.ini", "[Sequence]\n" + "".join(f"{k}={v}\n" for k, v in info.items()))
    archive.writestr(f"train/{name}/gt/gt.txt", rows)
  path = Mock(spec=Path)
  path.read_bytes.return_value = buf.getvalue()
  with (patch.object(video_labels, "LABELS_SHA", hashlib.sha256(buf.getvalue()).hexdigest()),
        patch.dict(video_labels.CLIPS, {key: clip}), patch.dict(video_labels._COUNTS, {key: counts})):
    return video_labels.load(path, key)


class TestVideoLabels(unittest.TestCase):
  def test_half_open_boxes_keep_offscreen_extent_and_zero_visibility(self):
    frames = synthetic()
    self.assertEqual(list(frames), [1, 2, 3])
    self.assertEqual(frames[1].dtype, np.dtype(float))
    np.testing.assert_array_equal(frames[1], [[7., 0., 0., .5, .5, 1.]])
    np.testing.assert_array_equal(frames[2], [[4., 1., 4., 6., 9., .5], [7., -1.5, -1., 2., 1.5, .25]])
    np.testing.assert_array_equal(frames[3], [[7., 959., 539., 961.5, 540.5, 0.]])

  def test_native_size(self):
    frames = synthetic(ROWS.replace("1919,1079", "639,479"), key="05")
    np.testing.assert_array_equal(frames[3], [[7., 638., 478., 643., 481., 0.]])

  def test_digest_and_unknown_clip(self):
    path = Mock(spec=Path)
    path.read_bytes.return_value = b"modified labels"
    with self.assertRaisesRegex(ValueError, "Unknown"):
      video_labels.load(path, "01")
    path.read_bytes.assert_not_called()
    with self.assertRaisesRegex(ValueError, "digest"):
      video_labels.load(path, "13")

  def test_inconsistent_sequence(self):
    for change in ({"name": "MOT17-02-FRCNN"}, {"frameRate": 30}, {"seqLength": 4}, {"imHeight": 540}, {"imWidth": 960}):
      with self.subTest(change=change), self.assertRaisesRegex(ValueError, "metadata"):
        synthetic(change=change)

  def test_duplicate_gap_and_missing_tracks(self):
    for rows in (ROWS.replace("3,7,", "2,7,"), ROWS.replace("2,7,", "2,9,")):
      with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "Duplicate frame or gap"):
        synthetic(rows)
    with self.assertRaisesRegex(ValueError, "Incomplete"):
      synthetic(ROWS.replace("10,10,1,1,0.5", "10,10,0,1,0.5"))
    with self.assertRaisesRegex(ValueError, "Missing"):
      synthetic(ROWS.replace("3,7,", "2,9,"), counts=(3, 4))

  def test_malformed_values(self):
    for row in ("0,9,1,1,1,1,1,1,1", "4,9,1,1,1,1,1,1,1", "1,9,1,1,0,1,1,1,1", "1,9,1,1,1,1,1,1,-0.5",
                "1,9,1,1,1,1,1,1,nan", "1.5,9,1,1,1,1,1,1,1", "1,9,1,1,1,1,1,1", "1,9,1,1,1,1,2,1,1"):
      with self.subTest(row=row), self.assertRaises(ValueError):
        synthetic(ROWS + row)
