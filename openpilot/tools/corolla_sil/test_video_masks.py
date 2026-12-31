import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil.video_cohort import split
from openpilot.tools.corolla_sil.video_eval import History
from openpilot.tools.corolla_sil.video_masks import FPS, SAMPLES, SECONDS, Masked, sample_mask, scenario, schedules
from openpilot.tools.corolla_sil.yielding import PERSON, Camera, Motion


class TestResampling(unittest.TestCase):
  def test_no_future_or_interpolated_matches(self):
    self.assertEqual(FPS, 25)
    self.assertEqual(SAMPLES, 160)
    ids = [-1] * (SECONDS * FPS)
    for i in (0, 3, 4, 6, 198, 199):
      ids[i] = 11
    sampled = sample_mask(History(30, ids))
    self.assertEqual([i for i, x in enumerate(sampled) if x], [0, 3, 5, 159])
    # t=150 ms uses the frame at 120 ms. The 160 ms and 7960 ms
    # detections are not the most recent at any model capture.
    self.assertEqual(sampled, sample_mask(History(300, [i if n > 0 else -1 for i, n in enumerate(ids, 1)])))
    with self.assertRaises(ValueError):
      sample_mask(History(30, ids[:-1]))

  def test_cohort_keeps_short_and_post_window_frames_separate(self):
    n = SECONDS * FPS
    rows = np.array([[1., 0., 0., 10., 40., .9], [2., 0., 0., 10., 60., .25]])
    labels = dict.fromkeys(range(1, n + 3), rows[:1])
    labels[10] = rows
    log = [-1] * (n + 2)
    log[4] = log[n] = 2
    results = split(labels, {1: History(1, log), 2: History(10, [1])})
    self.assertEqual([(r["slice"], r["labels"], r["matches"]) for r in results],
                     [("first_8s", 200, 1), ("later", 2, 1), ("short", 1, 1), ("sampled", 160, 0)])
    self.assertEqual(results[2]["low_visibility"], 1)
    self.assertEqual(results[0]["below_50px"], 200)
    self.assertEqual(results[3]["vis90"], SAMPLES)

  def test_no_measurement_outside_observed_window(self):
    samples = (True,) * SAMPLES
    for name, i, start in (("one", 0, 0), ("second_wave", 1, 6000)):
      trial = scenario(name, samples)
      obs = trial.cameras[i]
      self.assertEqual(obs.sample(start, 0.), Camera(trial.truth[i]).sample(start, 0.))
      self.assertIsNone(obs.sample(start - 50, 0.))
      self.assertIsNotNone(obs.sample(start + 7950, 0.))
      self.assertIsNone(obs.sample(start + 8000, 0.))
      self.assertIsNone(scenario(name, (False,) * SAMPLES).cameras[i].sample(start + 5500, 0.))
      with self.assertRaises(ValueError):
        scenario(name, samples[:-1])

  def test_mask_cannot_override_field_of_view(self):
    source = Motion(PERSON, 5.75)
    masked = Masked(source, mask=(True,) * SAMPLES)
    self.assertIsNone(masked.sample(0, 37.5))
    self.assertIsNone(masked.sample(5750, 39.1))
    self.assertIsNotNone(masked.sample(5750, 0.))

  def test_retains_never_matched_and_excludes_short_tracks(self):
    missing = History(1, [-1] * 200)
    seen = History(10, [1] * 200)
    short = History(1, [1] * 199)
    people = {**dict.fromkeys(range(1, 12), missing), 12: seen, 13: short}
    scores = [({"policy": m}, people) for m in ("greedy", "bridge_high", "bridge", "guarded", "loose")]
    with patch("openpilot.tools.corolla_sil.video_masks.evaluate", return_value=scores):
      result = schedules(Path(), Path(), "full")
    self.assertEqual(len(result), 2)
    self.assertEqual(len(result[(False,) * SAMPLES]), 44)
    self.assertEqual(len(result[(True,) * SAMPLES]), 4)
    self.assertIn(("guarded", 12), result[(True,) * SAMPLES])
