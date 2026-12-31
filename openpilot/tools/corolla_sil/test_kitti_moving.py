"""Synthetic cache and dispatch tests. No KITTI downloads or inference."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

import numpy as np

from openpilot.tools.corolla_sil import kitti_detect as kd
from openpilot.tools.corolla_sil import kitti_moving as km
from openpilot.tools.corolla_sil.test_kitti_detect import member


class TestMoving(unittest.TestCase):
  def test_full_shards_and_explicit_member_selection(self):
    self.assertEqual(set(km.SAMPLES), {15, 19})
    for key, count, length in ((15, 376, 288268862), (19, 1059, 864555797)):
      sample = km.SAMPLES[key]
      self.assertEqual(sample.frames, tuple(range(count)))
      self.assertEqual(sample.end - sample.start + 1, length)
    self.assertNotIn(15, kd.SAMPLES)
    self.assertEqual(len(kd.SAMPLES[19].frames), 32)
    self.assertNotEqual(kd.SAMPLES[19].digest, km.SAMPLES[19].digest)
    part = member(1, key=19) + member(0, key=19)
    sample = kd.Sample(0, len(part) - 1, "synthetic", 60, 20, (0, 1))
    self.assertEqual(sorted(kd.images(part, 19, sample=sample)), [0, 1])
    with self.assertRaises(ValueError):
      kd.images(part, 19)
    with self.assertRaises(ValueError):
      kd.images(member(1, key=19), 19, sample=sample)

  def test_first_last_empty_frames_and_guarded_bridge(self):
    with TemporaryDirectory() as tmp:
      cache = Path(tmp)
      for key, sample in km.SAMPLES.items():
        rows = np.array([[i, 1, 2, 10, 20, p] for i, p in ((0, .8), (1, .6), (2, .25), (sample.frames[-1], .5))])
        for mode, digest in (("square", kd.MODEL_SHA), ("faster", kd.FRCNN_SHA)):
          with self.subTest(key=key, mode=mode):
            np.savez(cache / f"{key:04d}-{mode}.npz", frames=sample.frames, source=sample.digest, model=digest, allow_pickle=False, **{mode: rows})
            seen = km.track(cache, key, mode)
            self.assertEqual(len(seen), len(sample.frames))
            self.assertTrue(all(a.dtype == float and a.shape == (0, 6) for a in seen[3:-1]))
            np.testing.assert_array_equal(seen[0], [[1., 1., 2., 10., 20., .8]])
            np.testing.assert_array_equal(seen[2], [[1., 1., 2., 10., 20., .25]])
            np.testing.assert_array_equal(seen[-1], [[2., 1., 2., 10., 20., .5]])
            self.assertEqual(km.track(cache, key, mode, "greedy")[2].shape, (0, 6))

  def test_sparse_0019_rejected_before_writing_either_cache(self):
    with TemporaryDirectory() as tmp:
      out = Path(tmp)
      sample = kd.SAMPLES[19]
      np.savez(out / "0019-square.npz", frames=sample.frames, source=sample.digest, model=kd.MODEL_SHA, square=np.empty((0, 6)))
      self.assertEqual(kd.cached(out, 19, "square").shape, (0, 6))
      for key, source, method in ((19, "square", "guarded"), (16, "square", "guarded"), (15, "full", "guarded"), (15, "faster", "other")):
        with self.assertRaises(ValueError):
          km.track(out, key, source, method)
      with patch("sys.argv", ["moving", tmp, "weights", "--square", "--out", tmp]), patch.object(km, "ProcessPoolExecutor") as pool:
        with self.assertRaises(ValueError):
          km.main()
        pool.assert_not_called()

  def test_cli_dispatches_explicit_full_samples(self):
    with TemporaryDirectory() as tmp:
      for mode in ("square", "faster"):
        argv = ["moving", "parts", "weights", "--" + mode, "--out", tmp, "--jobs", "2"]
        with patch("sys.argv", argv), patch.object(km, "ProcessPoolExecutor") as pool, patch("builtins.print"):
          km.main()
        pool.assert_called_once_with(2)
        self.assertEqual(pool.return_value.__enter__.return_value.submit.call_args_list,
                         [call(kd.extract, key, sample=sample, directory=Path("parts"), weights=Path("weights"),
                               out=Path(tmp), square=mode == "square", faster=mode == "faster") for key, sample in km.SAMPLES.items()])
