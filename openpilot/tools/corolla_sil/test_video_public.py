"""Synthetic public detections only. The mock archive contains no ground truth."""
from dataclasses import replace
import hashlib
import io
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np

from openpilot.tools.corolla_sil import video_public


def synthetic(rows: str, *, key: str = "13", **changes) -> list[np.ndarray]:
  clip = replace(video_public.CLIPS[key], count=5)
  name = f"MOT17-{key}-FRCNN"
  scale = 1 if key == "05" else 2
  info = {"name": name, "frameRate": clip.fps, "seqLength": clip.count, "imWidth": clip.width * scale, "imHeight": clip.height * scale}
  info.update(changes)
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, "w") as archive:
    archive.writestr(f"train/{name}/seqinfo.ini", "[Sequence]\n" + "".join(f"{k}={v}\n" for k, v in info.items()))
    archive.writestr(f"train/{name}/det/det.txt", rows)
  path = Mock(spec=Path)
  path.read_bytes.return_value = buf.getvalue()
  with patch.object(video_public, "LABELS_SHA", hashlib.sha256(buf.getvalue()).hexdigest()), patch.dict(video_public.CLIPS, {key: clip}):
    return video_public.public_boxes(path, key)


class TestPublicBoxes(unittest.TestCase):
  def test_interleaved_frames_stable_ties_and_inclusive_score(self):
    frames = synthetic("""4,-1,1919,1079,2,2,0.25
2,-1,11.5,10.5,1,1,0.5
3,-1,1,1,5,3,0.24999
2,-1,1,1,1920,1080,1
2,-1,1,1,3,2,0.5
""")
    self.assertEqual(len(frames), 5)
    for i in (0, 2, 4):
      self.assertEqual(frames[i].shape, (0, 5))
    np.testing.assert_array_equal(frames[1], [[0., 0., 960., 540., 1.], [5.25, 4.75, 5.75, 5.25, .5], [0., 0., 1.5, 1., .5]])
    np.testing.assert_array_equal(frames[3], [[959., 539., 960., 540., .25]])

  def test_native_size_and_last_frame(self):
    frames = synthetic("5,-1,1.5,2.5,639.5,478.5,0.7", key="05")
    self.assertEqual(len(frames), 5)
    np.testing.assert_array_equal(frames[-1], [[.5, 1.5, 640., 480., .7]])

  def test_all_empty(self):
    for rows in ("", "2,-1,1,1,1,1,0"):
      frames = synthetic(rows)
      self.assertEqual([a.shape for a in frames], [(0, 5)] * 5)

  def test_verify_archive_and_sequence(self):
    path = Mock(spec=Path)
    path.read_bytes.return_value = b"incorrect archive"
    with self.assertRaisesRegex(ValueError, "Unknown"):
      video_public.public_boxes(path, "01")
    path.read_bytes.assert_not_called()
    with self.assertRaisesRegex(ValueError, "digest"):
      video_public.public_boxes(path, "13")
    for field, value in (("name", "MOT17-13-DPM"), ("seqLength", 4), ("frameRate", 30), ("imWidth", 960), ("imHeight", 540)):
      with self.subTest(field=field), self.assertRaisesRegex(ValueError, "metadata"):
        synthetic("", **{field: str(value)})

  def test_check_before_filtering(self):
    for row in ("0,-1,1,1,1,1,0.1", "6,-1,1,1,1,1,0.1", "1.5,-1,1,1,1,1,0.1", "1,7,1,1,1,1,0.1",
                "1,-1,1,1,0,1,0.1", "1,-1,0.5,1,1,1,0.1", "1,-1,1,1,1920.1,1,0.1", "1,-1,1,1080,1,2,0.1",
                "1,-1,1,1,1,1,nan", "1,-1,inf,1,1,1,1", "1,-1,1,1,1,1,-0.1", "1,-1,1,1,1,1,1.01",
                "1,-1,1,1,1,1", "1,-1,1,1,1,1,1,1"):
      with self.subTest(row=row), self.assertRaises(ValueError):
        synthetic(row)
