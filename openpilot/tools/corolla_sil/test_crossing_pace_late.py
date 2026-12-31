"""Independent extensions and comparisons of identical closed-loop geometry before release."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_pace as study, crossing_pace_late as late, crossing_pace_window as window


class TestLongScene(unittest.TestCase):
  def test_chosen_cases(self):
    rows = list(late.designs())
    self.assertEqual(len(rows), len(set(rows)))
    self.assertEqual(len(rows), 45)
    self.assertEqual(sum(s == 0. for _, _, s in rows), 3)
    for offset in (240, 540, 900):
      begin = {240: 150, 540: 180, 900: 210}[offset]
      for speed in (1.5, 3.):
        self.assertEqual([n for z, n, s in rows if (z, s) == (offset, speed)], list(range(begin, begin+61, 10)))

  def test_invalid_track(self):
    for args in ((240, 0, 1.5), (900, 210, 0.), (240, 319, 3.), (800, 160, 1.5), (540, 170, -1.)):
      with self.assertRaises(ValueError):
        late.Extended(*args, {})

  def test_matches_short_observation(self):
    for cm in (240, 540, 900):
      for start in (0, 145, 165):
        original = study.sensor(f"z{cm}_{start}", {}, {})
        extended = late.Extended(cm, start, 1.5 if start else 0., {})
        for j, x in ((0, 0.), (53, 14.7), (117, 15.), (146, 17.5), (183, 18.67), (200, 22.), (240, 24.)):
          self.assertEqual(extended.capture(j, x), original.capture(j, x))
        for actor in (1, 2):
          short = original.scene.gt
          long = extended.scene.gt
          np.testing.assert_array_equal(short[short[:, 1] == actor], long[long[:, 1] == actor][:251])

  def test_extension_after_the_twentieth_second(self):
    for speed in (1.5, 3.):
      a = late.Extended(900, 270, speed, {})
      b = late.Extended(900, 0, 0., {})
      self.assertEqual(a.geometry[:271], b.geometry[:271])
      self.assertNotEqual(a.geometry[271], b.geometry[271])
      self.assertEqual(a.capture(270, 19.), b.capture(270, 19.))
      self.assertNotEqual(a.capture(271, 19.), b.capture(271, 19.))
      gt = a.scene.gt
      labels = gt[gt[:, 1] == 2]
      np.testing.assert_array_equal(labels[:, 0], np.arange(351))
      np.testing.assert_allclose(labels[:, 8]-1.8, 27.)
      first = np.flatnonzero(np.abs(labels[:, 6]) <= 1.2+1e-8)[0]
      self.assertEqual(first, 270+(24 if speed == 1.5 else 12))
      self.assertAlmostEqual(labels[-1, 6], 0.)
      self.assertEqual(a.scene.end, 350)
      self.assertEqual(len(a.scene.poses), 351)

  def test_timing_limits_for_original_control(self):
    t = np.arange(2501)/100.
    trial = type("Trial", (), {"t": t, "cols": {"x": t, "v_true": np.ones_like(t)}})()
    with self.assertRaises(ValueError):
      window.probe(trial, "nominal", 2, 900, 3., 270)


if __name__ == "__main__":
  unittest.main()
