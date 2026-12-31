"""Synthetic KITTI labels for the fixed camera-relative band. No downloads needed."""
import hashlib
import io
import math
from pathlib import Path
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from openpilot.tools.corolla_sil import kitti_band as kb


def box(t, x=0., z=5., kind="Pedestrian", *, length=1., width=.5, yaw=0.):
  return f"{t} 1 {kind} 0 0 0 0 0 10 10 1.7 {width} {length} {x} 1.5 {z} {yaw}"


class TestKittiBand(unittest.TestCase):
  def test_union_of_expansions_keeps_center_depth(self):
    coords = [(-1.2, 20), (1.5, 20), (-1.2, 24), (1.3, 21), (0, 0), (0, -1), (0, 24.01), (-1.51, 10)]
    band = kb._band("\n".join(box(t, x, z) for t, (x, z) in enumerate(coords)), len(coords))
    for mask in (band.people, band.other, band.wider, band.near):
      self.assertEqual(mask.dtype, np.dtype(bool))
      self.assertEqual(mask.shape, (len(coords),))
    np.testing.assert_array_equal(np.flatnonzero(band.people), [0])
    np.testing.assert_array_equal(np.flatnonzero(band.near), [0, 1, 2])
    np.testing.assert_array_equal(np.flatnonzero(band.wider), [0])

  def test_control_context_is_separate_from_selection(self):
    rows = [box(0, 1.2, 35.), box(1, -1.2, 20.01, "Car"), box(2, 1.21, 27.), box(3, 0., 35.01), box(4, 0., 20.)]
    band = kb._band("\n".join(rows), len(rows))
    np.testing.assert_array_equal(np.argwhere(band.distant), [[0, 0], [1, 2]])
    np.testing.assert_array_equal(np.flatnonzero(band.wider | band.near), [4])

  def test_oriented_projection_and_center_fallback(self):
    rows = [box(0, -2.9, kind="Car", length=4.), box(1, 2.9, kind="Car", length=4., yaw=math.pi / 2),
            box(2, -1.15, yaw=-math.pi / 2), box(3, 1.2, length=.2), box(4, 1.35, 20.01, length=4.)]
    band = kb._band("\n".join(rows), len(rows))
    np.testing.assert_array_equal(np.flatnonzero(band.extent.any(axis=1)), [0, 2])
    np.testing.assert_array_equal(np.flatnonzero(band.wider), [0, 2, 3])
    self.assertFalse(band.other.any())

  def test_mixed_classes_and_censored_ends(self):
    rows = [box(0), box(1, kind="Cyclist"), box(1, kind="Person"), box(2, kind="DontCare"), box(3), box(3, kind="Cyclist")]
    band = kb._band("\n".join(rows), 4)
    np.testing.assert_array_equal(np.flatnonzero(band.other), [1, 3])
    np.testing.assert_array_equal(np.flatnonzero(band.wider), [0, 1, 3])
    np.testing.assert_array_equal(np.flatnonzero(band.near), [0, 3])
    report = kb.summary(15, band)
    self.assertEqual((report["cyclist_frames"], report["remaining_frames"], report["other_frames"]), (2, 1, 2))
    self.assertEqual((report["people_at_start"], report["people_at_end"], report["entries"], report["exits"]), (1, 1, 1, 1))

  def test_check_digest_and_preserve_unannotated_frames(self):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
      archive.writestr("training/label_02/0000.txt", box(0) + "\n" + box(2))
      archive.writestr("training/label_02/0001.txt", box(0, kind="Truck"))
    data = buf.getvalue()
    with patch.object(Path, "read_bytes", return_value=data):
      with self.assertRaisesRegex(ValueError, "digest"):
        kb.load(Path("offline"))
      with (patch.object(kb.kitti_labels, "LABELS_SHA", hashlib.sha256(data).hexdigest()),
            patch.object(kb.kitti_labels, "_EXPECTED", ((3, 1, 2), (1, 0, 0)))):
        result = kb.load(Path("offline"))
    self.assertEqual(set(result), {0, 1})
    metrics = kb.summary(0, result[0])
    self.assertEqual((metrics["frames"], metrics["unannotated_frames"], metrics["entries"], metrics["exits"]), (3, 1, 0, 0))
    self.assertIsNone(kb.summary(1, result[1])["first_people_frame"])

  def test_invalid_geometry_and_timeline(self):
    for row in (box(-1), box(1), box(0, math.nan), box(0, width=0.), box(0, yaw=3.2), box(0) + " 1"):
      with self.subTest(row=row), self.assertRaises(ValueError):
        kb._band(row, 1)
    with self.assertRaisesRegex(ValueError, "Incomplete"):
      kb._band(box(0), 2)
