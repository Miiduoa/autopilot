"""Synthetic KITTI calibration and OXTS data, no external files."""
from dataclasses import replace
import hashlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels, kitti_motion as km


CALIB = """R_rect 0 -1 0 1 0 0 0 0 1
Tr_velo_cam 1 0 0 2 0 1 0 0 0 0 1 0
Tr_imu_velo 0 -1 0 0 1 0 0 3 0 0 1 0"""


def archive(field: str, contents: str) -> bytes:
  buf = io.BytesIO()
  with ZipFile(buf, "w") as z:
    for k in (0, 15, 19):
      z.writestr(f"training/{field}/{k:04d}.txt", contents)
  return buf.getvalue()


class TestKittiMotion(unittest.TestCase):
  def test_archives_selection_and_digest(self):
    row = " ".join(["0"] * 30) + "\n"
    pos, calib = archive("oxts", row * 3), archive("calib", CALIB)
    with (patch.object(kitti_labels, "_EXPECTED", ((3, 0, 0),) * 21),
          patch.object(km, "OXTS_SHA", hashlib.sha256(pos).hexdigest()),
          patch.object(kitti_labels, "CALIB_SHA", hashlib.sha256(calib).hexdigest())):
      with patch.object(Path, "read_bytes", side_effect=[pos, calib, pos, calib]):
        self.assertEqual(list(km.load(Path("."))), [15, 19])
        clips = km.load(Path("."), keys=[19, 0])
        self.assertEqual(list(clips), [19, 0])
        self.assertEqual(clips[0].gps.shape, (3, 4, 4))
      for files in ([pos, b"changed"], [b"changed", calib]):
        with patch.object(Path, "read_bytes", side_effect=files), self.assertRaisesRegex(ValueError, "digest"):
          km.load(Path("."))
      with (patch.object(Path, "read_bytes", side_effect=[pos, calib]), patch.object(kitti_labels, "_EXPECTED", ((4, 0, 0),) * 21),
            self.assertRaisesRegex(ValueError, "dimensions")):
        km.load(Path("."))
    for keys in ((), (0, 0), (True,), (-1,), (21,)):
      with self.assertRaises(ValueError):
        km.load(Path("."), keys)

  def test_calibration_order_and_camera_to_world_direction(self):
    c = km._calibration(CALIB)
    # IMU point (1,2,3) maps to (-2,4,3) then (0,4,3) then (-4,0,3).
    imu = np.array([1., 2., 3., 1.])
    rectified = np.array([-4., 0., 3., 1.])
    np.testing.assert_allclose(c @ imu, rectified)
    data = np.zeros((2, 30))
    data[1, 5] = np.pi / 2.
    motion = km._motion(data, c)
    np.testing.assert_allclose(motion.gps[0] @ rectified, imu)
    np.testing.assert_allclose(motion.gps[1] @ rectified, [-2., 1., 3., 1.])
    # A stationary point in camera 0 at frame 0 moves to camera 0 of frame 1.
    mapped = km.transforms(motion, "gps", 1)[1] @ rectified
    np.testing.assert_allclose(motion.gps[1] @ mapped, imu, atol=1e-12)

  def test_mercator_and_trapezoid_use_east_north_up(self):
    data = np.zeros((3, 30))
    data[:, 0] = 60.
    data[2, 0] += np.rad2deg(1. / 6378137.)
    data[:, 1] = 8. + np.rad2deg(np.arange(3) * 2. / 6378137.)
    data[:, 2] = [125., 126., 124.]
    data[:, 6:8] = [[4., 3.], [2., 1.], [0., -1.]]
    data[:, 23:25] = [[.1, .2], [.3, .4], [.2, .1]]
    motion = km._motion(data, np.eye(4))
    np.testing.assert_allclose(motion.gps[:, :3, 3], [[0., 0., 0.], [1., 0., 1.], [2., 1., -1.]], atol=1e-6)
    np.testing.assert_allclose(motion.integrated[:, :3, 3], [[0., 0., 0.], [.2, .3, 1.], [.2, .4, -1.]])
    np.testing.assert_allclose(motion.speed, [5., np.sqrt(5.), 1.])
    np.testing.assert_array_equal(motion.posacc, data[:, 23])
    np.testing.assert_array_equal(motion.velacc, data[:, 24])
    row = km.summary(15, motion)
    self.assertEqual(row["lag2_delta_max_frame"], 2)
    self.assertAlmostEqual(row["lag2_delta_max_m"], np.hypot(1.8, .6), places=6)
    self.assertAlmostEqual(row["lag2_delta_x_max_m"], 1.8)
    self.assertEqual(row["velacc_gt_0p1_frames"], 2)

  def test_lag_alignment_padding_and_prefix_causality(self):
    data = np.zeros((6, 30))
    data[:, 7] = 4.
    data[:, 3:6] = np.arange(6)[:, None] * [.01, .02, -.05]
    before = km._motion(data, km._calibration(CALIB))
    data[4:, :8] = 1.
    after = km._motion(data, km._calibration(CALIB))
    identities = np.tile(np.eye(4), (6, 1, 1))
    for method in ("gps", "integrated"):
      for lag in (0, 6, 8):
        np.testing.assert_array_equal(km.transforms(before, method, lag), identities)
      shifted = km.transforms(before, method, 2)
      np.testing.assert_allclose(shifted[:2], identities[:2])
      poses = getattr(before, method)
      np.testing.assert_allclose(poses[2:] @ shifted[2:], poses[:-2], atol=1e-12)
      np.testing.assert_array_equal(km.transforms(after, method, 2)[:4], shifted[:4])

  def test_malformed_calibration_and_measurements(self):
    for text in ("", CALIB + "\n" + CALIB, CALIB.replace("0 -1", "0"), CALIB.replace("0 -1", "0 nan"),
                 CALIB.replace("0 -1", "0 1"), CALIB.replace("0 -1", "0 2")):
      with self.subTest(text=text), self.assertRaises(ValueError):
        km._calibration(text)
    for column, value in ((0, 90.), (1, 181.), (4, -2.), (5, 4.), (7, np.nan), (23, -.01), (24, np.inf)):
      data = np.zeros((3, 30))
      data[1, column] = value
      with self.subTest(column=column), self.assertRaises(ValueError):
        km._motion(data, np.eye(4))
    for bad in (np.zeros((3, 29)), np.zeros((0, 30)), np.zeros(30)):
      with self.assertRaises(ValueError):
        km._motion(bad, np.eye(4))

  def test_invalid_motion_or_transform_request(self):
    motion = km._motion(np.zeros((3, 30)), np.eye(4))
    for method, lag in (("future", 1), ("integrated", -1), ("gps", True)):
      with self.assertRaises(ValueError):
        km.transforms(motion, method, lag)
    with self.assertRaises(ValueError):
      replace(motion, gps=np.eye(4))
    with self.assertRaises(ValueError):
      replace(motion, integrated=np.zeros((3, 4, 4)))
    with self.assertRaises(ValueError):
      replace(motion, speed=np.full(3, np.inf))
    with self.assertRaises(ValueError):
      replace(motion, velacc=np.zeros(2))
