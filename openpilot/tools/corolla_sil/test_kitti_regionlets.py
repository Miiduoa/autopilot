"""Synthetic 2D detections only. No KITTI downloads needed."""
import hashlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from openpilot.tools.corolla_sil import kitti_regionlets as regionlets

PERSON = b"0 -1 Pedestrian -1 -1 -10 0.0 10.5 9.0 28.0 -1 -1 -1 -1000 -1000 -1000 -10 -2.75"


class TestKittiRegionlets(unittest.TestCase):
  def test_training_only_stable_order_and_unclipped_scores(self):
    buf = io.BytesIO()
    second = PERSON.replace(b"-2.75", b"12.345678")
    with zipfile.ZipFile(buf, "w") as archive:
      rows = [b"1" + PERSON[1:], PERSON.replace(b"Pedestrian", b"Cyclist"), PERSON, second]
      archive.writestr("training/det_02/0000.txt", b"\n".join(rows))
      archive.writestr("training/det_02/0001.txt", second)
      archive.writestr("testing/det_02/0001.txt", PERSON)
    data = buf.getvalue()
    with (patch.object(regionlets, "_EXPECTED", ((2, 3), (1, 1))),
          patch.object(regionlets, "REGIONLETS_SHA", hashlib.sha256(data).hexdigest()),
          patch.object(Path, "read_bytes", autospec=True, return_value=data) as read):
      result = regionlets.load(Path("offline"))
      read.assert_called_once_with(Path("offline/data_tracking_det_2_regionlets.zip"))
    self.assertEqual(list(result), [0, 1])
    self.assertEqual(result[0].dtype, np.dtype(float))
    np.testing.assert_array_equal(result[0], [[0, 0, 10.5, 9, 28, -2.75], [0, 0, 10.5, 9, 28, 12.345678], [1, 0, 10.5, 9, 28, -2.75]])
    np.testing.assert_array_equal(result[1], [[0, 0, 10.5, 9, 28, 12.345678]])

  def test_verify_before_parsing(self):
    with patch.object(Path, "read_bytes", return_value=b"changed"), self.assertRaisesRegex(ValueError, "digest"):
      regionlets.load(Path("offline"))

  def test_incomplete_archive_and_wrong_frame(self):
    with self.assertRaisesRegex(ValueError, "count"):
      regionlets._pedestrians(PERSON, 1, 2)
    for frame in (b"-1", b"0", b"2"):
      with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, "timeline"):
        regionlets._pedestrians(PERSON + b"\n" + frame + PERSON[1:], 2, 2)

  def test_reject_labels_and_invalid_detections(self):
    with self.assertRaisesRegex(ValueError, "18 KITTI"):
      regionlets._pedestrians(PERSON.rsplit(maxsplit=1)[0], 1, 1)
    for index, value in ((0, b"0.5"), (1, b"1"), (4, b"0"), (6, b"-1"), (7, b"nan"), (8, b"0"), (9, b"10.5"), (15, b"20"), (17, b"inf")):
      fields = PERSON.split()
      fields[index] = value
      with self.subTest(index=index), self.assertRaises(ValueError):
        regionlets._pedestrians(b" ".join(fields), 1, 1)
