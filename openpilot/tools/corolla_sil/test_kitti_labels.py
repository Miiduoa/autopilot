"""Synthetic KITTI tracking rows and calibrations. No dataset needed."""
import hashlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels as labels

P2 = "P2: 700 0 620 45 0 700 180 -0.3 0 0 1 0.005"
PERSON = "0 0 Pedestrian 1 3 -0.2 0 10.25 1242.5 280 1.8 0.7 0.8 -2.5 1.65 17.25 0.34"
IGNORE = "0 -1 DontCare -1 -1 -10 0 0 100 100 -1000 -1000 -1000 -10 -1 -1 -1"


def archive(member: str, text: str) -> bytes:
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, "w") as z:
    z.writestr(member, text)
  return buf.getvalue()


class TestKittiLabels(unittest.TestCase):
  def test_load_and_verify_both_archives(self):
    gt = archive("training/label_02/0000.txt", PERSON)
    camera = archive("training/calib/0000.txt", "P0: 1 2 3\n" + P2)
    with (patch.object(labels, "_EXPECTED", ((1, 1, 1),)),
          patch.object(labels, "LABELS_SHA", hashlib.sha256(gt).hexdigest()),
          patch.object(labels, "CALIB_SHA", hashlib.sha256(camera).hexdigest())):
      with patch.object(Path, "read_bytes", side_effect=[gt, camera]):
        result = labels.load(Path("test"))
      self.assertEqual(list(result), [0])
      self.assertEqual(result[0].frames, 1)
      np.testing.assert_array_equal(result[0].p2, [[700, 0, 620, 45], [0, 700, 180, -.3], [0, 0, 1, .005]])
      np.testing.assert_array_equal(result[0].people, [[0, 0, 0, 10.25, 1242.5, 280, -2.5, 1.65, 17.25, 1, 3]])
      for files in ([b"changed", camera], [gt, b"changed"]):
        with patch.object(Path, "read_bytes", side_effect=files), self.assertRaisesRegex(ValueError, "digest"):
          labels.load(Path("test"))

  def test_exact_category_order_and_empty_sequence(self):
    ignored = [IGNORE, IGNORE, PERSON.replace("0 0 Pedestrian", "2 4 Person"), PERSON.replace("0 0 Pedestrian", "2 7 Cyclist")]
    empty = labels._people("\n".join(ignored), 3, 0, 0)
    self.assertEqual(empty.shape, (0, 11))
    rows = [*ignored, PERSON.replace("0 0 Pedestrian", "1 0 Pedestrian"), PERSON.replace("0 0 Pedestrian", "0 2 Pedestrian"), PERSON]
    people = labels._people("\n".join(rows), 3, 2, 3)
    np.testing.assert_array_equal(people[:, :2], [[0, 0], [0, 2], [1, 0]])

  def test_reject_duplicate_class_reuse_and_gaps(self):
    for other, frames in (("0 0 Pedestrian", 1), ("1 0 Person", 2), ("2 0 Pedestrian", 3)):
      with self.subTest(other=other), self.assertRaisesRegex(ValueError, "identity|Discontinuous"):
        labels._people(PERSON + "\n" + PERSON.replace("0 0 Pedestrian", other), frames, 1, 2)
    for expected in ((2, 1, 1), (1, 2, 1), (1, 1, 2)):
      with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, "Incomplete|counts"):
        labels._people(PERSON, *expected)

  def test_invalid_annotation(self):
    invalid = [(0, "1"), (0, "-1"), (1, "-2"), (1, "0.5"), (3, "3"), (4, "4"), (5, "-10"), (6, "-1"), (8, "0"),
               (9, "10.25"), (10, "-1000"), (11, "0"), (12, "nan"), (13, "inf"), (15, "-1"), (15, "0"), (16, "4")]
    for index, value in invalid:
      fields = [value if j == index else field for j, field in enumerate(PERSON.split())]
      with self.subTest(index=index, value=value), self.assertRaises(ValueError):
        labels._people(" ".join(fields), 1, 1, 1)
    with self.assertRaisesRegex(ValueError, "17 KITTI"):
      labels._people(PERSON + " 0.9", 1, 1, 1)

  def test_invalid_camera(self):
    for text in ("P0: 1 2 3", "P2: 700", P2 + "\n" + P2, P2.replace("700", "-1"), P2.replace("620", "nan"), P2.replace("1 0.005", "0 0.005")):
      with self.subTest(text=text), self.assertRaises(ValueError):
        labels._projection(text)
