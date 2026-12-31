"""Check bias pairing, capture-time perturbations and independent scoring."""
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.common.hardware import PC
from openpilot.tools.corolla_sil.crossing import CONTACT_EPS_M, EDGE, PLANTS, RADIUS, START, contact_time
from openpilot.tools.corolla_sil.occlusion import FRAME_MS, Stream, Trial, evaluate as reference, score
from openpilot.tools.corolla_sil.occlusion_bias import DELAY_MS, PROFILES, Bias, BiasStream, evaluate, movement, study_scenes, trials


class TestBias(unittest.TestCase):
  def test_complete_pairs(self):
    jobs = trials()
    self.assertEqual(len(set(jobs)), 72)
    self.assertEqual(len(jobs), 72)
    self.assertEqual({(b.dx, b.dy, b.drift_sign) for b in PROFILES},
                     {(0., 0., 0)} | {(sign * x, sign * y, sign * drift) for sign in (-1, 1)
                                        for x, y, drift in [(2.5, 0., 0), (4., 0., 0), (0., .25, 0), (0., 0., 1)]})
    for scene in study_scenes():
      for plant in PLANTS:
        self.assertEqual([b for run, b in jobs if run == Trial(scene, plant, 150)], list(PROFILES))

  def test_edge_twins(self):
    _, far, inside, curb = study_scenes()
    self.assertAlmostEqual(inside.person.y(3.), -EDGE + .1)
    self.assertAlmostEqual(curb.person.y(3.), -EDGE - .1)
    for i in range(39):
      t = i * FRAME_MS / 1000.
      for twin in (inside, curb):
        self.assertEqual(twin.person.y(t), far.person.y(t))
        self.assertEqual(twin.visible(t, 42. - 8.33 * t), far.visible(t, 42. - 8.33 * t))

  def test_bias_changes_only_delivered_samples(self):
    stream = BiasStream(Bias("test", dx=2.5, dy=.25))
    for ms in range(0, DELAY_MS, FRAME_MS):
      self.assertIsNone(stream.update(ms, (24., -.5) if ms == 0 else None))
      self.assertIsNone(stream.track.last)
    self.assertEqual(stream.update(DELAY_MS, (40., 5.)), (26.5, -.25))
    self.assertEqual(stream.track.last, (0., 26.5, -.25))
    stream.update(DELAY_MS + FRAME_MS, None)
    self.assertEqual(stream.track.last, (0., 26.5, -.25))

  def test_mirrored_drift_uses_capture_clock_through_occlusion(self):
    plus = BiasStream(Bias("plus", drift_sign=1))
    minus = BiasStream(Bias("minus", drift_sign=-1))
    hidden = BiasStream(Bias("hidden", drift_sign=1))
    for ms in range(0, 2000, FRAME_MS):
      plus.update(ms, (32., 0.))
      minus.update(ms, (32., 0.))
      hidden.update(ms, None if ms < 1000 else (32., 0.))
      self.assertEqual((plus.dx, plus.dy), (-minus.dx, -minus.dy))
      self.assertEqual((plus.dx, plus.dy), (hidden.dx, hidden.dy))
      if ms < 1000 + DELAY_MS:
        self.assertIsNone(hidden.track.last)
      else:
        self.assertEqual(hidden.track.last, plus.track.last)
    self.assertNotEqual((plus.dx, plus.dy), (0., 0.))

  def test_drift_decays_in_hidden_frames_without_new_innovations(self):
    stream = BiasStream(Bias("drift", drift_sign=1))
    with patch.object(stream.random, "gauss", side_effect=[.5, -.08, 0., 0.]):
      stream.update(0, None)
      self.assertEqual((stream.dx, stream.dy), (.5, -.08))
      stream.update(FRAME_MS, None)
      self.assertAlmostEqual(stream.dx, .5 * .95)
      self.assertAlmostEqual(stream.dy, -.08 * .95)

  def test_unperturbed_stream_is_identical(self):
    original, exact = Stream(150, "raw", None), BiasStream(Bias("exact"))
    for ms in range(0, 5000, FRAME_MS):
      obs = (32., -3.6 + .0012 * ms) if ms < 1800 or ms >= 2800 else None
      self.assertEqual(original.update(ms, obs), exact.update(ms, obs))


class TestExtendedBias(unittest.TestCase):
  def test_subset_of_same_scenarios(self):
    jobs = trials(extended=True)
    self.assertEqual(len(jobs), 24)
    self.assertEqual(jobs, [(t, b) for t, b in trials() if b.name in {"drift", "mirror_drift", "far_2.5"}])
    self.assertTrue(all(t.scene.person.walk_for <= 3. for t, _ in jobs))

  def test_late_restart_and_interpolated_contact(self):
    t = np.array([-1., 0., 4., 8.99, 9., 10., 11., 12.])
    x = np.array([-1., 0., 5., 5., 5., 6., 8., 90.])
    v = np.array([0., 3., 0., 0., 0., 2., 2., 90.])
    crossing = 7. + RADIUS
    hit = contact_time(study_scenes()[1].person, t, x, crossing)
    self.assertEqual(hit, 10.5)
    row = movement(t, x, v, crossing, hit)
    self.assertEqual(row["first_stop_s"], 4.)
    self.assertEqual(row["first_stop_gap_m"], 2.)
    self.assertEqual(row["prior_end_kph"], 0.)
    self.assertEqual(row["prior_stopped_gap_m"], 2.)
    self.assertEqual(row["first_restart_s"], 10.)
    self.assertEqual(row["late_advance_m"], 2.)
    self.assertEqual(row["late_peak_kph"], 7.2)

  def test_no_post_contact_stop_or_endpoint(self):
    t = np.array([0., 5., 8.99, 9., 10.])
    row = movement(t, t, np.array([1., 1., 0., 0., 3.]), 5. + RADIUS, 5.)
    self.assertTrue(all(v is None for v in row.values()))

  def test_slow_creep_is_not_a_standstill(self):
    t = np.array([0., 8.99, 9., 10.])
    row = movement(t, t * .04, np.full(t.size, .04), 8., None)
    self.assertIsNone(row["first_stop_s"])
    self.assertIsNone(row["first_restart_s"])
    self.assertIsNotNone(row["prior_stopped_gap_m"])
    self.assertAlmostEqual(row["late_advance_m"], 1.01 * .04)


@unittest.skipUnless(PC, "Desktop simulation only")
class TestBiasLoop(unittest.TestCase):
  def test_exact_reference_and_clearance(self):
    trial = Trial(study_scenes()[1], "nominal", 150)
    row = evaluate(trial, Bias("exact"))
    expected = reference(trial)
    self.assertEqual(expected, {k: row[k] for k in expected})
    self.assertNotIn("late_advance_m", row)
    self.assertGreater(row["stopped_gap_m"], 0.)
    self.assertAlmostEqual(row["clearance_100hz_m"], row["stopped_gap_m"])

  def test_bias_cannot_move_true_curb_into_path(self):
    trial = Trial(study_scenes()[-1], "nominal", 150)
    row = evaluate(trial, Bias("inward", dy=.25))
    self.assertFalse(row["enters_path"])
    self.assertIsNone(row["contact_s"])
    self.assertGreaterEqual(row["clearance_100hz_m"], .1 - 1e-9)

  def test_outward_bias_cannot_hide_true_edge_overlap(self):
    trial = Trial(study_scenes()[2], "nominal", 150)
    bias = Bias("outward", dy=-.25)
    with patch("openpilot.tools.corolla_sil.occlusion_bias.score", wraps=score) as scorer:
      row = evaluate(trial, bias)
    _, loop, result = scorer.call_args.args
    self.assertEqual(loop.scene.person.name, "edge_inside")
    y = loop.scene.person.y(3.)
    self.assertAlmostEqual(y, -EDGE + .10)
    self.assertLess(y + bias.dy, -EDGE)
    self.assertTrue(row["enters_path"])
    self.assertIsNotNone(row["braking_ms"])
    # The pedestrian is stationary and already overlaps the car's width
    # before the bumper arrives. Check reach independently of speed or flags.
    front = result.cols["x"]
    threshold = loop.crossing_x - RADIUS
    self.assertLess(np.interp(START + 3., result.t, front), threshold)
    reached = front[-1] >= threshold - CONTACT_EPS_M
    self.assertEqual(row["contact_s"] is not None, reached)
    self.assertEqual(row["impact_kph"] is not None, reached)
    if reached:
      self.assertAlmostEqual(np.interp(START + row["contact_s"], result.t, front), threshold)
    else:
      self.assertGreater(row["clearance_100hz_m"], 0.)
