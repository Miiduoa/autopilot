"""Synthetic OXTS checks. No KITTI files or network required."""
import hashlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from openpilot.tools.corolla_sil import kitti_stationary as stationary


def packets(count: int) -> np.ndarray:
  rows = np.zeros((count, 30))
  rows[:, :3] = [60., 8., 123.]
  rows[:, 23:] = [.02, .01, 4, 10, 6, 6, 6]
  return rows


class TestKittiStationary(unittest.TestCase):
  def test_verify_pinned_archive(self):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
      for key, count in ((16, 209), (17, 145)):
        with archive.open(f"training/oxts/{key:04d}.txt", "w") as stream:
          np.savetxt(stream, packets(count))
    data = buf.getvalue()
    with patch.object(Path, "read_bytes", return_value=data):
      with self.assertRaisesRegex(ValueError, "digest"):
        stationary.verify(Path("offline"))
      with patch.object(stationary, "OXTS_SHA", hashlib.sha256(data).hexdigest()):
        reports = stationary.verify(Path("offline"))
    self.assertEqual({k: r["frames"] for k, r in reports.items()}, {16: 209, 17: 145})
    self.assertEqual(reports[16]["max_displacement_m"], 0.)
    self.assertEqual(reports[17]["archive_sha256"], hashlib.sha256(data).hexdigest())

  def test_horizontal_motion_and_wrapped_yaw(self):
    rows = packets(209)
    rows[:, 5] = np.deg2rad(179.9)
    rows[1, 5] = np.deg2rad(-179.9)
    # At 60 degrees latitude this gives 4 cm north and 3 cm east.
    rows[1, :2] += np.rad2deg(np.array([.04, .06]) / 6378137.)
    rows[1, 6:8] = [.021, .028]
    rows[1, 26] = 8
    result = stationary._measure(16, rows)
    self.assertAlmostEqual(result["max_displacement_m"], .05, places=7)
    self.assertAlmostEqual(result["max_speed_mps"], .035)
    self.assertAlmostEqual(result["max_yaw_delta_deg"], .2)
    self.assertEqual(result["min_satellites"], 8)

  def test_reject_interior_motion_or_unreliable_fix(self):
    for column, value, reason in ((0, 60.000002, "displacement"), (5, .01, "yaw"), (7, .06, "speed"),
                                  (23, .06, "posacc"), (24, .05, "velacc"), (25, 0, "status"), (26, 2, "status")):
      rows = packets(145)
      rows[72, column] = value
      with self.subTest(column=column), self.assertRaisesRegex(ValueError, reason):
        stationary._measure(17, rows)

  def test_invalid_sequence(self):
    rows = packets(145)
    for invalid in (rows[:-1], rows[:, :-1], rows * np.nan):
      with self.assertRaisesRegex(ValueError, "Malformed"):
        stationary._measure(17, invalid)
