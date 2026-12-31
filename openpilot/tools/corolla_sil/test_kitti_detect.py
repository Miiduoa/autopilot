"""Exercise KITTI sample parsing and window inference without images or torch."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np

from openpilot.tools.corolla_sil import kitti_detect as kd


def member(frame: int, *, key: int = 13, method: int = zipfile.ZIP_STORED) -> bytes:
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, "w", compression=method) as z:
    z.writestr(f"training/image_02/{key:04d}/{frame:06d}.png", bytes([frame]))
    end = buf.tell()  # Range ends before the central directory.
  return buf.getvalue()[:end]


class TestKittiDetect(unittest.TestCase):
  def test_zip_range_with_unordered_members(self):
    part = member(5) + member(1)
    sample = kd.Sample(20, 20 + len(part) - 1, "synthetic", 60, 20, (1, 5))
    with patch.dict(kd.SAMPLES, {13: sample}):
      frames = kd.images(part, 13)
      self.assertEqual({k: bytes(v) for k, v in frames.items()}, {1: b"\x01", 5: b"\x05"})
      for bad in (part[:10], part[:-1], part[:-1] + b"X", member(1), member(5) + member(5), member(1) + member(7),
                  member(5, key=19) + member(1), member(5, method=zipfile.ZIP_DEFLATED) + member(1)):
        with self.subTest(data=bad[:10]), self.assertRaises(ValueError):
          kd.images(bad, 13)

  def test_cache_provenance_and_geometry(self):
    sample = kd.SAMPLES[13]
    a, b = sample.frames[:2]
    data = np.array([[a, 0, 0, sample.width, sample.height, .25], [b, 1, 2, 3, 4, 1.]])
    digest, model, frames = sample.digest, kd.MODEL_SHA, sample.frames
    with TemporaryDirectory() as tmp:
      directory = Path(tmp)
      path = directory / "0013.npz"
      np.savez(path, source=digest, model=model, frames=frames, full=data, small=np.empty((0, 6)))
      np.savez(directory / "0013-square.npz", source=digest, model=model, frames=frames, square=data[1:])
      np.testing.assert_array_equal(kd.cached(directory, 13, "full"), data)
      np.testing.assert_array_equal(kd.cached(directory, 13, "square"), data[1:])
      self.assertEqual(kd.cached(directory, 13, "small").shape, (0, 6))
      with self.assertRaises(ValueError):
        kd.cached(directory, 13, "other")
      for d, m, f in (("other", model, frames), (digest, "other", frames), (digest, model, frames[::-1])):
        np.savez(path, source=d, model=m, frames=f, full=data)
        with self.assertRaises(ValueError):
          kd.cached(directory, 13, "full")
      invalid = [data[::-1], data[:, :5], np.array([[b, 1, 2, 3, 4, 1], [a, 1, 2, 3, 4, 1]], dtype=np.uint32)]
      for i, value in ((0, a + 1), (1, -1.), (2, np.nan), (3, sample.width + 1), (4, 0.), (5, .249), (5, 1.001)):
        bad = data.copy()
        bad[0, i] = value
        invalid.append(bad)
      for bad in invalid:
        np.savez(path, source=digest, model=model, frames=frames, full=bad)
        with self.subTest(bad=bad), self.assertRaises(ValueError):
          kd.cached(directory, 13, "full")

  def test_squares_cover_each_sample(self):
    for sample in kd.SAMPLES.values():
      w, h = sample.width, sample.height
      windows = kd.squares(w, h)
      self.assertEqual(len(windows), 5)
      self.assertEqual((windows[0][0], windows[-1][2]), (0, w))
      for i, (x, y, r, b) in enumerate(windows):
        self.assertEqual((y, r - x, b), (0, h, h))
        if i:
          self.assertTrue(windows[i - 1][0] < x < windows[i - 1][2])
    for w in (10, 50):
      with self.assertRaises(ValueError):
        kd.squares(w, 10)

  def test_global_coordinates_and_seams_before_nms(self):
    # The same person appears in both windows. Exactly two pixels from
    # an internal edge is rejected, while natural borders are retained.
    left = {"boxes": np.array([[0, 0, 5, 5], [13, 13, 17, 17], [6, 7, 18, 9], [7, 6, 9, 18], [4, 4, 8, 8]]),
            "labels": np.array([1, 1, 1, 1, 2]), "scores": np.array([.8, .7, .9, .9, .9])}
    right = {"boxes": np.array([[3, 3, 7, 7], [15, 15, 20, 20], [2, 4, 9, 6], [4, 2, 6, 9]]),
             "labels": np.ones(4), "scores": np.array([.95, .6, .9, .9])}
    model = Mock(side_effect=[[left], [right]])
    nms = Mock(return_value=np.array([2, 0, 3]))
    frame = np.arange(3 * 30 * 30).reshape(3, 30, 30)
    boxes, scores = kd.detect_windows(model, frame, [(0, 0, 20, 20), (10, 10, 30, 30)], SimpleNamespace(tensor=np.array, cat=np.concatenate),
                                      SimpleNamespace(ops=SimpleNamespace(nms=nms)))
    np.testing.assert_array_equal(model.call_args_list[1].args[0][0], frame[:, 10:, 10:])
    before, confidence, threshold = nms.call_args.args
    self.assertEqual(threshold, .5)
    np.testing.assert_array_equal(before, [[0, 0, 5, 5], [13, 13, 17, 17], [13, 13, 17, 17], [25, 25, 30, 30]])
    np.testing.assert_array_equal(confidence, [.8, .7, .95, .6])
    np.testing.assert_array_equal(boxes, before[[2, 0, 3]])
    np.testing.assert_array_equal(scores, [.95, .8, .6])
