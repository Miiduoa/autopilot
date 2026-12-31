import unittest
from dataclasses import replace

from openpilot.tools.corolla_sil.crossing import Crossing, Track
from openpilot.tools.corolla_sil.tracking_noise import NoisyTrack, study, trace


class TestTrackingNoise(unittest.TestCase):
  def test_causal_slope_long_gap_and_reacquisition(self):
    track = NoisyTrack(0, True)
    # Supply exact observations without the per-frame noise wrapper.
    for i in range(4):
      self.assertIsNone(Track.lead(track, i * .05, (20., -3.6 + i * .06), "retained"))
    self.assertIsNotNone(Track.lead(track, .2, (20., -3.36), "retained"))
    self.assertAlmostEqual(track.vy, 1.2)
    self.assertIsNone(Track.lead(track, 1., (20., -3.36), "retained"))
    self.assertEqual(track.vy, 0.)

  def test_in_path_does_not_require_velocity_history(self):
    track = NoisyTrack(0, True)
    self.assertEqual(Track.lead(track, 0., (15., 0.), "retained"), (15., 0.))

  def test_missing_data_cannot_generate_a_track(self):
    case = Crossing("hidden", 30, 25., missed=True)
    for fit in (False, True):
      self.assertFalse(any(trace(case, 0, fit)))

  def test_same_observations(self):
    case = Crossing("walk", 30, 25.)
    a, b = NoisyTrack(2, False), NoisyTrack(2, True)
    for i in range(50):
      for track in (a, b):
        track.lead(i * .05, (case.gap, case.y(i * .05)), "retained")
      self.assertEqual(a.last, b.last)
    self.assertEqual(trace(case, 2, True), trace(case, 2, True))

  def test_stationary_filter_tradeoff(self):
    case = Crossing("walk", 30, 25.)
    curb = replace(case, vy=0.)
    self.assertLess(study(curb, True)["ever_flagged"], study(curb, False)["ever_flagged"])
    self.assertGreater(study(case, True)["mean_first_s"], study(case, False)["mean_first_s"])
