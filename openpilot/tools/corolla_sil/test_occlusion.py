"""Causal observation, delay and contact boundaries for the offline crossing experiment."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from openpilot.common.hardware import PC
from openpilot.tools.corolla_sil.crossing import START
from openpilot.tools.corolla_sil.occlusion import FRAME_MS, METHODS, Scene, Stream, Trial, approach_trials, run_trial, scenes, score, trials
from openpilot.tools.corolla_sil.occlusion_screen import SCREEN_SEEDS, screen


class TestVisibility(unittest.TestCase):
  def test_mirrored_opaque_van_and_range(self):
    world = scenes()
    for name in ("walk_stop", "left"):
      scene = world[name]
      self.assertFalse(scene.visible(0., 32.))
      self.assertFalse(scene.visible(1.60, 18.))
      self.assertTrue(scene.visible(1.65, 18.))
      self.assertTrue(scene.visible(3., 12.))
      self.assertFalse(scene.visible(3., 0.))
    open_view = world["open"]
    self.assertTrue(open_view.visible(0., 32.))
    self.assertFalse(open_view.visible(0., 62.))
    self.assertFalse(open_view.visible(-.05, 32.))

  def test_sight_does_not_imply_an_observation(self):
    scene = scenes()["miss"]
    self.assertTrue(scene.visible(3., 10.))
    self.assertFalse(scene.person.visible(3.))
    self.assertFalse(Scene(replace(scene.person, y0=-2., vy=0.)).visible(0., 20.))

  def test_delivery_uses_capture_time_and_position(self):
    stream = Stream(150, "raw", None)
    for t in range(0, 150, FRAME_MS):
      self.assertIsNone(stream.update(t, (20., -1. + t / 1000.)))
      self.assertIsNone(stream.first_delivery_ms)
    self.assertEqual(stream.update(150, None), (20., -1.))
    self.assertEqual((stream.first_capture_ms, stream.first_delivery_ms), (0, 150))
    self.assertEqual(stream.track.last, (0., 20., -1.))
    self.assertEqual(stream.update(200, None), (20., -.95))
    self.assertAlmostEqual(stream.track.vy, 1.)

  def test_temporal_order_and_missing_frames(self):
    for delay in (-50, 35):
      with self.assertRaises(ValueError):
        Stream(delay, "raw", None)
    stream = Stream(150, "raw", None)
    for t in range(0, 1000, FRAME_MS):
      self.assertIsNone(stream.update(t, None))
    self.assertIsNone(stream.first_delivery_ms)
    for invalid in (950, 900, 1050):
      with self.assertRaises(ValueError):
        stream.update(invalid, None)

  def test_all_methods_see_same_noisy_frames(self):
    streams = [Stream(150, method, 73) for method in METHODS]
    for ms in range(0, 3000, FRAME_MS):
      for stream in streams:
        stream.update(ms, None if ms < 250 else (18., -.002 * ms))
      self.assertEqual(len({s.track.last for s in streams}), 1)
    self.assertIsNotNone(streams[0].track.last)

  def test_early_fit_requires_consistent_inward_motion(self):
    for positions, expected in (((-2., -1.8, -1.6), 4.), ((-2., -1.95, -1.9), 0.), ((2., 2.1, 1.6), 0.)):
      tracker = Stream(0, "early_fit", 11).track
      for i, y in enumerate(positions):
        v = tracker.velocity(i * .05, y)
      self.assertAlmostEqual(v, expected)

  def test_slope_gate_uses_sample_spacing(self):
    for velocity, expected in ((1., 0.), (2., 2.)):
      tracker = Stream(0, "slope_gate", 11).track
      for i in range(5):
        v = tracker.velocity(i * .05, -2. + i * .05 * velocity)
      self.assertAlmostEqual(v, expected)
    self.assertEqual(tracker.velocity(2., -2.), 0.)

  def test_matrix_has_exact_pairing(self):
    for noise, size in ((False, 90), (True, 112)):
      runs = trials(noise)
      self.assertEqual(len(set(runs)), size)
      self.assertEqual(len(runs), size)

  def test_approach_changes_speed_only(self):
    world = scenes()
    runs = approach_trials()
    self.assertEqual(len(set(runs)), 20)
    reference = set(trials(False))
    for trial in runs:
      p = trial.scene.person
      self.assertEqual(replace(p, kph=p.kph + 10), world[p.name].person)
      self.assertIn(replace(trial, scene=world[p.name]), reference)

  def test_screen_never_uses_closed_loop_seeds(self):
    self.assertTrue(set(SCREEN_SEEDS).isdisjoint(t.seed for t in trials(True)))
    missed = screen(scenes()["miss"], 150, "slope_gate")
    self.assertEqual((missed["any_flag"], missed["by_ideal_stop_distance"]), (0, 0))
    self.assertIsNone(missed["mean_first_ms_if_flagged"])

  def test_last_flag_is_clipped_at_crossing(self):
    with patch.object(Stream, "update", return_value=(32., 0.)):
      self.assertEqual(screen(scenes()["walk_stop"], 0, "raw")["mean_active_ms"], 3804.)

  def test_shifting_delivery_shifts_earliest_flag(self):
    scene = scenes()["walk_stop"]
    with patch("openpilot.tools.corolla_sil.occlusion_screen.SCREEN_SEEDS", range(5)):
      for method in METHODS:
        direct = screen(scene, 0, method)
        delayed = screen(scene, 350, method)
        self.assertEqual(direct["any_flag"], 5)
        self.assertEqual(delayed["any_flag"], 5)
        self.assertAlmostEqual(direct["mean_first_ms_if_flagged"] + 350, delayed["mean_first_ms_if_flagged"])


@unittest.skipUnless(PC, "Desktop simulation only")
class TestOcclusionLoop(unittest.TestCase):
  def test_twins_do_not_diverge_until_different_data_reaches_planner(self):
    # The walker and curb-stop cases diverge at t > 1.75 but observations
    # from 1.80 through 2.75 are missing. No difference can arrive before 2.95.
    world = scenes()
    trial = Trial(world["loss"], "nominal", 150)
    _, walk = run_trial(trial)
    other = replace(trial, scene=world["curb_loss"])
    loop, curb = run_trial(other)
    self.assertEqual(walk.t.shape, curb.t.shape)
    prefix = walk.t < START + 2.95
    for field in ("lead_present", "a_target", "accel_cmd", "pcm_cmd", "x", "a_true"):
      np.testing.assert_array_equal(walk.cols[field][prefix], curb.cols[field][prefix])
    self.assertTrue(np.any(walk.cols["lead_present"][~prefix] != curb.cols["lead_present"][~prefix]))
    outcome = score(other, loop, curb)
    self.assertFalse(outcome["enters_path"])
    self.assertIsNone(outcome["contact_s"])

  def test_complete_miss_and_post_contact_metrics(self):
    trial = Trial(scenes()["miss"], "nominal", 350)
    loop, result = run_trial(trial)
    row = score(trial, loop, result)
    self.assertIsNotNone(row["visible_ms"])
    self.assertIsNotNone(row["contact_s"])
    for key in ("capture_ms", "delivered_ms", "lead_ms", "braking_ms", "end_kph", "stopped_gap_m"):
      self.assertIsNone(row[key])
    result.cols["a_true"][result.t > START + row["contact_s"]] = -8.
    self.assertEqual(score(trial, loop, result)["peak_decel"], row["peak_decel"])
