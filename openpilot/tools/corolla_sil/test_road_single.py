"""Synthetic paired checks. No archive or model runtime required."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil import road_single as single
from openpilot.tools.corolla_sil.test_road_footprint import observation, scene


class TestRoadSingle(unittest.TestCase):
  def test_probability_boundary_and_unrelated_outer_lines(self):
    obs = observation(.25)
    obs.probs[:] = 1., .499999, .499999, 1.
    self.assertEqual(single.proposals(obs, np.zeros(2), 20.), ("neither", "abstain", "abstain"))
    obs.probs[:] = 0., .50, .50, 0.
    self.assertEqual(single.proposals(obs, np.zeros(2), 20.), ("both", (.25, 0.), (.25, 0.)))
    obs.lines[1] = obs.lines[2]
    self.assertEqual(single.proposals(obs, np.zeros(2), 20.), ("both", "crossed", "crossed"))

  def test_selected_side_sign_heading_and_camera_offset(self):
    for selected, side, slope in ((1, "left", -.1), (2, "right", .1)):
      with self.subTest(side=side):
        obs = observation(.25, slope)
        obs.probs[1:3] = .1
        obs.probs[selected] = .5
        camera = np.array([.5, 2.])
        # Corrupt only the rejected line. Even if it crosses, the one-line proposal is unchanged.
        for factor in (0., 2., -2.):
          obs.lines[3 - selected] = factor * np.arange(33)
          support, _, proposed = single.proposals(obs, camera, 12.)
          self.assertEqual(support, side)
          assert isinstance(proposed, tuple)
          np.testing.assert_allclose(proposed, [.75 + 10. * slope, np.arctan(slope)])

  def test_low_side_can_help_or_hurt(self):
    helpful, harmful = observation(0.), observation(0.)
    helpful.probs[2] = harmful.probs[2] = .25
    helpful.lines[2] += 6.
    harmful.lines[1] -= 3.
    harmful.lines[2] += 3.
    obs = {"aligned": helpful, "repeat6": harmful}
    rows = {(r["mode"], r["z_m"]): r for r in single.evaluate(scene(), obs)}
    self.assertEqual(len(rows), 6)
    self.assertTrue(all(r["strict_lane"] == r["strict_road"] == "abstain" for r in rows.values()))
    a, b = rows["aligned", 12], rows["repeat6", 12]
    self.assertEqual((a["mean_lane"], a["single_lane"]), ("outside", "inside"))
    self.assertEqual((b["mean_lane"], b["single_lane"]), ("inside", "outside"))
    self.assertEqual(b["single_road"], "inside")

  def test_unlabeled_estimate_is_not_abstention(self):
    s = scene()
    both, neither = observation(.1), observation(.1)
    neither.probs[:] = 0.
    obs = {"aligned": both, "repeat6": neither}
    before = list(single.evaluate(s, obs))
    assert s.lane is not None
    s.lane.fill(-1)
    after = list(single.evaluate(s, obs))
    for old, new in zip(before, after, strict=True):
      for field in ("support", "mean_x_m", "mean_yaw_deg", "single_x_m", "single_yaw_deg"):
        self.assertEqual(old[field], new[field])
      for policy in ("strict", "mean", "single"):
        if new["mode"] == "aligned":
          self.assertEqual(new[policy + "_lane"], "unknown")
          self.assertEqual(new[policy + "_road"], "inside")
        else:
          self.assertEqual(new[policy + "_lane"], "abstain")
          self.assertEqual(new["single_x_m"], "")
