"""Synthetic target and trajectory checks for the desktop-only junction sensitivity study."""
from types import SimpleNamespace
from typing import cast
import unittest

import numpy as np

from openpilot.tools.corolla_sil import junction, junction_margin as margin
from openpilot.tools.corolla_sil.junction_conflicts import ACTORS, CENTERS
from openpilot.tools.corolla_sil.sim import Result
from openpilot.tools.corolla_sil.test_junction_evidence import BASE, PLANTS, load


class TestEarlierTarget(unittest.TestCase):
  def test_preserve_raw_observation_boundary(self):
    self.assertEqual(margin.target(0., 40.), 36.)
    self.assertEqual(margin.target(0., 32.), 28.)
    for x in (35.99, 36., 39., 39.99):
      line = margin.target(x, 40.)
      self.assertTrue(x < line <= 40.)
      self.assertEqual(junction.forecast(x, 6., 0., line, True, "right"), (-3., False))
      self.assertEqual(junction.forecast(x, 0., 0., line, True, "right"), (-.5, True))
    self.assertEqual(margin.target(40., 40.), 40.)

  def test_delayed_observations_and_half_second_release(self):
    for name, onset in (("late3", 3.), ("late4", 4.)):
      signal = junction.Inputs("right", "right", margin.LIGHTS[name], (0, 0), 40.)
      evidence = junction.Evidence("pace")
      evidence.update_nav("right")
      for instant, wait in ((0., True), (.5, False), (onset - .05, False), (onset, True), (9.95, True),
                            (10., True), (10.45, True), (10.5, False)):
        self.assertEqual(evidence.waiting(instant, signal.light(instant), signal.arrow), wait)

  def test_stationary_conflicts_count_centers_not_samples(self):
    t = np.arange(1001) / 100.
    v = np.zeros_like(t)
    for actor in ACTORS:
      low, _ = actor.bounds
      result, times = margin.hits(t, np.full_like(t, low), v, actor)
      self.assertEqual(times, set(range(len(CENTERS))))
      self.assertEqual(result["stationary_contacts"], len(CENTERS))
      self.assertFalse(margin.hits(t, np.full_like(t, low - .001), v, actor)[1])

  def test_arrival_exactly_on_green_and_no_arrival_by_horizon(self):
    t = np.arange(1801) / 100.
    loop = SimpleNamespace(CP=SimpleNamespace(steerActuatorDelay=.12))
    for speed, when in ((3.6, 10.), (1., None)):
      cols = {"x": t * speed, "v_true": np.full_like(t, speed), "a_true": np.zeros_like(t)}
      path = cast(Result, SimpleNamespace(t=t, cols=cols))
      row = margin.score(loop, path, path)
      self.assertEqual(row["crossing_s"], when)
      self.assertFalse(row["before_green"])


class TestMarginEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = load("junction_margin", ("observation", "bias_m", "plant", "margin_m"))

  def test_matrix_and_disjoint_changes(self):
    design = [(name, str(bias)) for name in ("red", "late3") for bias in (-4, 0, 4)] + [("green", "0"), ("late4", "4")]
    self.assertEqual(set(self.rows), {(*case, plant, policy) for case in design for plant in PLANTS for policy in ("0", "4.0")})
    for (name, bias, plant, policy), row in self.rows.items():
      previous = self.rows[name, bias, plant, "0"]
      self.assertEqual(bool(row["crossing_s"]), bool(row["crossing_kph"]))
      self.assertEqual(row["before_green"], str(bool(row["crossing_s"]) and float(row["crossing_s"]) < 10.))
      self.assertEqual(bool(row["stop_s"]), bool(row["stop_gap_m"]))
      if row["restart_s"]:
        self.assertGreater(float(row["restart_s"]), float(row["stop_s"]))
      if policy == "0":
        self.assertEqual(row["identical_motion"], "True")
        self.assertEqual((float(row["speed_loss_kph"]), float(row["speed_gain_kph"])), (0., 0.))
      for actor in ("person", "car"):
        count = int(row[f"{actor}_hits"])
        prior = int(previous[f"{actor}_hits"])
        removed, added = int(row[f"{actor}_removed"]), int(row[f"{actor}_added"])
        self.assertTrue(0 <= removed <= prior and 0 <= added <= 28 - prior)
        self.assertEqual(count, prior - removed + added)
        self.assertTrue(0 <= int(row[f"{actor}_stopped"]) <= count <= 28)
        self.assertEqual(bool(count), bool(row[f"{actor}_max_kph"]))
        if count:
          self.assertEqual(row["before_green"], "True")

  def test_previously_published_pace_approaches_and_conflicts(self):
    reference = load("junction", BASE + ("policy",))
    conflicts = load("junction_conflicts", BASE + ("policy", "actor"))
    for name, bias, case in (("red", "0", "red"), ("red", "4", "line_far"), ("green", "0", "wrong_green")):
      for plant in PLANTS:
        key = (case, "right", plant, "pace")
        row = self.rows[name, bias, plant, "0"]
        for field in ("crossing_s", "crossing_kph"):
          self.assertAlmostEqual(float(row[field]), float(reference[key][field]), delta=.000056)
        self.assertEqual(row["before_green"], reference[key]["red_entry"])
        for actor in ("person", "car"):
          check = conflicts[*key, actor]
          self.assertEqual(row[f"{actor}_hits"], check["contacts"])
          self.assertEqual(row[f"{actor}_stopped"], check["stationary_contacts"])
          if check["max_ego_kph"]:
            self.assertAlmostEqual(float(row[f"{actor}_max_kph"]), float(check["max_ego_kph"]), delta=.000056)

  def test_buffer_and_signed_stop_gap(self):
    for plant in PLANTS:
      original, earlier = (self.rows["red", "4", plant, m] for m in ("0", "4.0"))
      self.assertLess(float(original["stop_gap_m"]), 0.)
      self.assertGreater(float(earlier["stop_gap_m"]), 0.)
      self.assertEqual((original["before_green"], earlier["before_green"]), ("True", "False"))
      for field in ("stop_gap_m", "crossing_s", "crossing_kph"):
        self.assertEqual(self.rows["red", "0", plant, "0"][field], earlier[field])
      self.assertGreater(float(self.rows["red", "-4", plant, "4.0"]["stop_gap_m"]), 10.)
    # This is a retained historical failure. Both motions crossed the observed
    # boundary, stopped short of the true line, and then restarted on red.
    for margin_m in ("0", "4.0"):
      r = self.rows["late3", "-4", "nominal", margin_m]
      self.assertTrue(0. < float(r["stop_gap_m"]) < 4.)
      self.assertTrue(float(r["stop_s"]) < float(r["restart_s"]) < float(r["crossing_s"]) < 10.)
      self.assertEqual(r["identical_motion"], "True")

  def test_extend_only_the_censored_pairs(self):
    after = load("junction_margin_follow", ("observation", "bias_m", "plant", "margin_m"))
    missing = {key[:3] for key, row in self.rows.items() if not row["crossing_s"]}
    self.assertEqual(set(after), {(*key, method) for key in missing for method in ("0", "4.0")})
    for key, row in after.items():
      previous = self.rows[key]
      self.assertLessEqual(float(row["crossing_s"]), float(row["horizon_s"]))
      if previous["crossing_s"]:
        self.assertEqual((row["crossing_s"], row["crossing_kph"]), (previous["crossing_s"], previous["crossing_kph"]))
        self.assertLessEqual(float(row["gap_at_18_m"]), 0.)
      else:
        self.assertGreater(float(row["crossing_s"]), 18.)
        self.assertGreater(float(row["gap_at_18_m"]), 0.)
        self.assertGreater(float(row["kph_at_18"]), 0.)

  def test_reported_tradeoffs(self):
    for mode, entries, prestops, person, car in (("0", 10, 7, 84, 105), ("4.0", 6, 11, 66, 58)):
      rows = [row for key, row in self.rows.items() if key[-1] == mode]
      self.assertEqual(sum(r["before_green"] == "True" for r in rows), entries)
      self.assertEqual(sum(float(r["stop_gap_m"] or 0.) > 0. for r in rows), prestops)
      self.assertEqual(sum(bool(r["stop_s"]) for r in rows), 13)
      self.assertTrue(all(r["identical_motion"] == "True" for r in rows if r["observation"] in ("green", "late4")))
      for kind, expected in (("person", person), ("car", car)):
        self.assertEqual(sum(int(r[f"{kind}_hits"]) for r in rows), expected)
        self.assertEqual(sum(int(r[f"{kind}_added"]) for r in rows), 0)
