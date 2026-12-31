"""Camera signal screens. Preserve false negatives, dimensions and source-clock denominators."""
from collections import deque
import unittest

import numpy as np

from openpilot.tools.corolla_sil import road_health as rh
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def sample(offset=0):
  yuv = np.full((2, 6, 128, 256), 32 + offset, np.uint8)
  yuv[:, 0] += 100
  return yuv


class TestHealth(unittest.TestCase):
  def test_rank_and_first_frame(self):
    prior = sample()
    self.assertIsNone(rh.inspect(prior, None)["min_change"])
    self.assertFalse(rh.inspect(prior, None)["limit_4"])
    current = sample(10)
    current[0] = prior[0]
    # With 131072 luma values only 131 changed values may lie above the selected rank.
    current[0, 0, 0, :131] += 42
    self.assertEqual(rh.inspect(current, prior)["min_change"], 0)
    current[0, 0, 0, 131] += 42
    self.assertEqual(rh.inspect(current, prior)["min_change"], 10)
    current[0, :4] = 16
    current[0, 0, 0, 0] = 24
    self.assertTrue(rh.inspect(current, None)["limit_1"])
    current[0, 0, 0, 0] = 25
    self.assertFalse(rh.inspect(current, None)["limit_1"])

  def test_distorted_inputs_and_disjoint_views(self):
    images = deque(sample(i * 10) for i in range(4))
    before = np.stack(list(images))
    for name in rh.FAULTS:
      injected = rh.inject(images, images[-2], name, np.random.default_rng(4))
      if name == "delay3":
        np.testing.assert_array_equal(injected[0], images[0][0])
        np.testing.assert_array_equal(injected[1], images[-1][1])
      if name == "dither1":
        self.assertEqual(rh.inspect(injected, images[-2])["exact"], "ok")
        self.assertTrue(rh.inspect(injected, images[-2])["limit_1"])
      if name == "patch":
        np.testing.assert_array_equal(injected[1], images[-1][1])
        self.assertTrue(np.all(injected[0, :4, 64:] == 16))
        np.testing.assert_array_equal(injected[0, :, :64], images[-1][0, :, :64])
    np.testing.assert_array_equal(np.stack(list(images)), before)

  def test_causal_windows_and_recovery(self):
    images = [sample(i * 10) for i in range(10)]
    rows = rh.evaluate(1, images, np.zeros(10), (3,))
    self.assertEqual(len(rows), 10 + len(rh.FAULTS) * 6)
    self.assertEqual([r["exact"] for r in rows if r["arm"] == "freeze"], ["repeat"] * 5 + ["ok"])
    self.assertTrue(all(r["min_change"] == 10 for r in rows if r["arm"] == "clean" and r["frame"]))
    for starts in ((2,), (5,), (3, 4)):
      with self.assertRaises(ValueError):
        rh.evaluate(1, images, np.zeros(10), starts)
    with self.assertRaises(ValueError):
      rh.evaluate(1, images, np.zeros(9), (3,))

  def test_recorded_stream_and_all_injections(self):
    rows = read("road_health")
    clean = [r for r in rows if r["arm"] == "clean"]
    self.assertEqual([(int(r["seq"]), int(r["frame"])) for r in clean], [(s, i) for s, n in ((15, 376), (19, 1059)) for i in range(n)])
    self.assertEqual(sum(float(r["speed_mps"]) < .1 for r in clean), 405)
    self.assertTrue(all(r["exact"] == "ok" and r["limit_4"] == "False" for r in clean))
    self.assertEqual(sum(bool(r["min_change"]) for r in clean), 1433)
    expected = {(s, t, arm, j) for s, starts in rh.rd.ONSETS.items() for t in starts for arm in rh.FAULTS for j in range(6)}
    for r in rows:
      for k in rh.LIMITS:
        alert = r["exact"] != "ok" or int(r["min_span"]) <= 8 or (bool(r["min_change"]) and int(r["min_change"]) <= k)
        self.assertEqual(r[f"limit_{k}"], str(alert))
      if r["arm"] != "clean":
        key = int(r["seq"]), int(r["onset"]), r["arm"], int(r["step"])
        expected.remove(key)
        self.assertEqual(int(r["frame"]), key[1] + key[3])
        if key[3] == 5:
          self.assertEqual(r["limit_4"], "False")
    self.assertFalse(expected)
    for arm, counts in {"freeze": (50, 50, 50, 50), "black": (50, 50, 50, 50), "no_wide": (50, 50, 50, 50),
                        "dither1": (0, 10, 50, 50), "dither3": (0, 0, 0, 10), "dark_noise": (0, 50, 50, 50),
                        "delay3": (0, 0, 0, 0), "patch": (0, 0, 0, 0)}.items():
      sub = [r for r in rows if r["arm"] == arm and r["step"] != "5"]
      self.assertEqual(len(sub), 50)
      self.assertEqual((sum(r["exact"] != "ok" for r in sub), *(sum(r[f"limit_{k}"] == "True" for r in sub) for k in rh.LIMITS)), counts)
