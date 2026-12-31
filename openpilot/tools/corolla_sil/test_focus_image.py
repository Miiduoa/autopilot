"""Input dimensions, camera bounds and separation of sparse and consecutive archives."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from openpilot.tools.corolla_sil import focus_image as fi, focus_new


class TestFocusImage(unittest.TestCase):
  def test_windows_for_all_image_shapes(self):
    for sample in (*fi.SAMPLES.values(), *focus_new.SAMPLES.values()):
      windows = fi.crops(sample.width, sample.height)
      self.assertEqual(len(windows), 3)
      a, b, c = windows
      self.assertEqual(b[0]-a[0], c[0]-b[0])
      self.assertTrue(a[0] < b[0] < a[2] and b[0] < c[0] < b[2])
      self.assertAlmostEqual((b[0]+b[2])/2, sample.width/2, delta=.5)
      for x, y, w, h in windows:
        self.assertEqual(w-x, round(.6*sample.height))
        self.assertEqual(w-x, h-y)
        self.assertTrue(0 < x < w < sample.width and 0 < y < h < sample.height)
        self.assertAlmostEqual((y+h)/2, sample.height/2, delta=.5)
    for dims in ((0, 5), (20, 20), (12, 1)):
      with self.assertRaises(ValueError):
        fi.crops(*dims)

  def test_distinct_full_and_sparse_archives(self):
    small, full = fi.SAMPLES[13], focus_new.SAMPLES[13]
    self.assertEqual(small.start, full.start)
    self.assertGreater(full.end, small.end)
    self.assertEqual(len(small.frames), 32)
    self.assertTrue(set(small.frames) < set(full.frames))
    for key, expected in ((4, 314), (13, 340), (14, 106)):
      self.assertEqual(focus_new.SAMPLES[key].frames, tuple(range(expected)))
      self.assertEqual(len(focus_new.SAMPLES[key].digest), 64)

  def test_validate_full_metadata_and_score_and_crop(self):
    sample = fi.SAMPLES[13]
    windows = fi.crops(sample.width, sample.height)
    meta = {"frames": sample.frames, "source": sample.digest, "model": fi.MODEL_SHA, "windows": windows, "height": fi.SMALL_HEIGHT}
    data = np.array([[11., 620., 155., 650., 190., .25], [17., 604., 156., 642., 200., .6]])
    with TemporaryDirectory() as tmp:
      out = Path(tmp)
      dest = out / "0013-focus.npz"
      np.savez(dest, allow_pickle=False, **meta, focus=data)
      np.testing.assert_array_equal(fi.cached(out, 13), data)
      with self.assertRaises(ValueError):
        fi.cached(out, 13, sample=focus_new.SAMPLES[13])
      for k, value in (("frames", (11,)), ("source", "-"), ("model", "-"), ("windows", windows[::-1]), ("height", 120)):
        np.savez(dest, allow_pickle=False, **{**meta, k: value}, focus=data)
        with self.assertRaises(ValueError):
          fi.cached(out, 13)
      for index, value in ((0, 18.), (1, 10.), (4, 255.), (5, .2499), (2, np.nan), (0, 44.)):
        malformed = data.copy()
        malformed[0, index] = value
        np.savez(dest, allow_pickle=False, **meta, focus=malformed)
        with self.assertRaises(ValueError):
          fi.cached(out, 13)
