"""Synthetic stereo PNGs and recurrence checks. No weights or raw KITTI data."""
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

from openpilot.tools.corolla_sil import camera_inference as ci, camera_stereo as stereo, kitti_detect as kd, kitti_labels as kl
from openpilot.tools.corolla_sil.test_kitti_labels import archive

P2 = "P2: 10 0 8 1 0 10 4 0 0 0 1 0"
P3 = "P3: 10 0 8 -4 0 10 4 0 0 0 1 0"


def png(marker: int) -> bytes:
  # The horizontal ramp identifies the virtual focal length even for tiny images.
  rgb = np.empty((8, 16, 3), dtype=np.uint8)
  rgb[:, :, 0] = marker + np.arange(16)
  rgb[:, :, 1:] = [marker + 40, marker + 50]
  buf = io.BytesIO()
  Image.fromarray(rgb).save(buf, format="PNG")
  return buf.getvalue()


def part(camera: int, frame: int, marker: int) -> bytes:
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
    z.writestr(f"training/image_{camera:02d}/0015/{frame:06d}.png", png(marker))
    end = buf.tell()
  return buf.getvalue()[:end]


def digest(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


class TestCameraStereo(unittest.TestCase):
  def test_camera_selection_cannot_mix_left_and_right_members(self):
    sample = kd.Sample(0, 0, "", 16, 8, (0, 1))
    left, right = (part(camera, 1, 10) + part(camera, 0, 20) for camera in (2, 3))
    self.assertEqual(bytes(kd.images(left, 15, sample=sample)[0]), png(20))
    self.assertEqual(bytes(kd.images(right, 15, sample=sample, camera=3)[1]), png(10))
    mixed = part(2, 0, 30) + part(3, 1, 20)
    for camera, data in ((2, right), (3, left), (2, mixed), (3, mixed), (0, left), (3, part(3, 1, 20))):
      with self.assertRaises(ValueError):
        kd.images(data, 15, sample=sample, camera=camera)
    with self.assertRaises(ValueError):
      kl._projection(P2, 1)

  def test_calibration_pair_and_archive_digest(self):
    for right in (P3, "", P3 + "\n" + P3, P3.replace("-4", "2"), P3.replace("10", "11"), P3.replace("-4", "nan")):
      data = archive("training/calib/0015.txt", right + "\n" + P2)
      with patch.object(kl, "CALIB_SHA", digest(data)), patch.object(Path, "read_bytes", return_value=data):
        if right == P3:
          a, b = stereo.projections(Path("calib.zip"), 15)
          self.assertEqual((a[0, 3], b[0, 3]), (1, -4))
        else:
          with self.assertRaises(ValueError):
            stereo.projections(Path("calib.zip"), 15)
    with patch.object(Path, "read_bytes", return_value=data + b"x"), self.assertRaisesRegex(ValueError, "digest"):
      stereo.projections(Path("calib.zip"), 15)

  def test_cache_round_trip_order_pixel_format_and_truncation(self):
    # Use real PNG decode, warp and packing with an identity color mapping.
    def planes(rgb):
      return rgb[:, :, 0], rgb[::2, ::2, 1], rgb[::2, ::2, 2]

    left = part(2, 1, 20) + part(2, 0, 10)
    right = part(3, 0, 100) + part(3, 1, 110)
    calib = archive("training/calib/0015.txt", P2 + "\n" + P3)
    sample = kd.Sample(0, len(left) - 1, digest(left), 16, 8, (0, 1))
    with (TemporaryDirectory() as tmp, patch.dict(stereo.LEFT, {15: sample}), patch.dict(stereo.RIGHT, {15: (0, len(right) - 1, digest(right))}),
          patch.object(kl, "CALIB_SHA", digest(calib)), patch.object(stereo.road_model, "planes", side_effect=planes)):
      root = Path(tmp)
      (root / "calib.zip").write_bytes(calib)
      (root / "0015.part").write_bytes(left)
      (root / "0015.right").write_bytes(right)
      stereo.prepare(root / "calib.zip", root, root, 15)
      path = root / "0015.yuv"
      actual = path.read_bytes()
      self.assertEqual(len(actual), 2 * 3 * 6 * 128 * 256)
      with patch.dict(stereo.PACKED, {15: digest(actual)}):
        data = stereo.load(root, 15)
        self.assertEqual((data.shape, data.dtype), ((2, 3, 6, 128, 256), np.uint8))
        self.assertFalse(data.flags.writeable)
        np.testing.assert_array_equal(data[:, :, 0, 0, 0], [[15, 12, 102], [25, 22, 112]])
        np.testing.assert_array_equal(data[:, :, 4, -1, -1], [[50, 50, 140], [60, 60, 150]])
        np.testing.assert_array_equal(data[:, :, 5, -1, -1], [[60, 60, 150], [70, 70, 160]])
        path.write_bytes(actual[::-1])
        with self.assertRaisesRegex(ValueError, "digest"):
          stereo.load(root, 15)
      path.write_bytes(actual[:-1])
      with patch.dict(stereo.PACKED, {15: digest(actual[:-1])}), self.assertRaises(ValueError):
        stereo.load(root, 15)
      (root / "0015.right").write_bytes(left)
      with self.assertRaisesRegex(ValueError, "digest"):
        stereo.prepare(root / "calib.zip", root, root, 15)
      bad = kd.Sample(0, 0, "", 18, 8, (0,))
      with self.assertRaises(ValueError):
        stereo.encode(memoryview(png(0)), bad, [])
      gray = io.BytesIO()
      Image.new("L", (16, 8)).save(gray, format="PNG")
      with self.assertRaises(ValueError):
        stereo.encode(gray.getbuffer(), sample, [])


def clip() -> np.ndarray:
  # Each view at each time has a unique byte. Read-only to detect in-place injection.
  markers = np.arange(90, dtype=np.uint8).reshape(30, 3, 1, 1, 1)
  return np.broadcast_to(markers, (30, 3, 6, 128, 256))


class TestCameraInference(unittest.TestCase):
  def test_exact_source_clock_and_half_frame_patch(self):
    images = clip()
    for j in range(30):
      for arm in ci.ARMS:
        pair = ci.source(images, j, arm)
        active = 20 <= j < 25
        narrow = j - 3 if active and arm in ("delay3", "both3") else j
        wide = j - 3 if active and arm in ("wide3", "both3") else j
        self.assertTrue(np.all(pair[1] == wide * 3 + 2))
        if active and arm == "patch":
          self.assertTrue(np.all(pair[0, :, :64] == j * 3))
          self.assertTrue(np.all(pair[0, :4, 64:] == 16) and np.all(pair[0, 4:, 64:] == 128))
        else:
          self.assertTrue(np.all(pair[0] == narrow * 3))
    for j, arm in ((-1, "clean"), (30, "clean"), (0, "bad")):
      with self.assertRaises(ValueError):
        ci.source(images, j, arm)

  def test_recurrent_prefix_and_reference_are_causal(self):
    def advance(session, pair, state):
      # Accumulate different left/right weights. A patch changes the lower luma sample.
      n, prev = state or (0, 0)
      center = prev + int(pair[0, 0, -1, 0]) + 2 * int(pair[1, 0, -1, 0])
      lines = np.repeat(np.array([[0, center - 2, center + 2, 0]]).T, 33, axis=1)
      confidence = .5 if n % 2 and pair[0, 0, -1, 0] == 3 * (n // 2) else .49
      return (lines, None, [0., confidence, 1., 0.]), (n + 1, center)

    with patch.object(ci.rd, "advance", side_effect=advance) as run:
      rows = ci.replay(None, clip(), 15, 30)
    self.assertEqual(run.call_count, 40 + 5 * 20)
    self.assertEqual(len(rows), 100)
    # A three-frame offset changes the per-tick contribution by 9, 18 or 27.
    for arm, loss in (("clean", 0), ("delay3", 9), ("wide3", 18), ("both3", 27), ("patch", None)):
      group = [r for r in rows if r["arm"] == arm]
      self.assertEqual([r["tick"] for r in group], list(range(20)))
      delta = 0
      for tick, row in enumerate(group):
        j = 20 + tick // 2
        if tick < 10:
          delta -= loss if loss is not None else 3 * j - 16
        clean = sum(9 * (k // 2) + 4 for k in range(41 + tick))
        self.assertEqual((row["seq"], row["onset"], row["frame"]), (15, 30, 30 + tick // 2))
        self.assertEqual((row["center_m"], row["width_m"], row["delta_m"]), (clean + delta, 4, delta))
        confident = bool(tick % 2) and (tick >= 10 or arm in ("clean", "wide3"))
        self.assertEqual((row["drift"], row["both"], row["ref_both"]), (delta != 0, confident, bool(tick % 2)))
    for bad in (clip()[:-1], clip()[:, :2], clip().view(np.int8)):
      with self.assertRaises(ValueError):
        ci.replay(None, bad, 15, 30)

  def test_tasks_use_complete_source_windows(self):
    def load(directory, key):
      return np.arange(len(stereo.LEFT[key].frames))

    with patch.object(stereo, "load", side_effect=load):
      tasks = list(ci.tasks(Path("unused")))
    self.assertEqual(len(tasks), 10)
    self.assertEqual({(key, onset) for _, key, onset in tasks}, {(key, onset) for key, times in ci.rd.ONSETS.items() for onset in times})
    for indices, _, onset in tasks:
      np.testing.assert_array_equal(indices, np.arange(onset - 20, onset + 10))
