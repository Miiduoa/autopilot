"""Synthetic traces exercise the group oracle without calling a vehicle controller."""
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil.group_score import score
from openpilot.tools.corolla_sil.junction import LINE
from openpilot.tools.corolla_sil.sim import Result
from openpilot.tools.corolla_sil.yield_trials import score as single_score
from openpilot.tools.corolla_sil.yielding import CAR, PERSON, Camera, Motion, Scene


def trace() -> Result:
  # 5 m/s, parked at x=15 from 3 through 6 s, then 5 m/s again.
  t = np.arange(2000) * .01
  cols = {key: np.zeros_like(t) for key in ("a_true", "pcm_cmd", "acc_sent", "cancel_req")}
  cols["x"] = 5. * (np.minimum(t, 3.) + np.maximum(0., t - 6.))
  cols["v_true"] = np.where((t < 3.) | (t > 6.), 5., 0.)
  return Result(scenario="synthetic", t=t, cols=cols, sources=[], collided=False, collision_speed=0., min_gap=float("inf"), stop_gap=None,
                max_decel=0., max_jerk=0., blocked_tx=0, disengagements=[], fcw=False, can_invalid=0, safety_invalid=0)


EARLY = Motion(PERSON, 1.)


class TestGroupScore(unittest.TestCase):
  def test_single_and_empty_agree_with_existing_oracle(self):
    r = trace()
    for truth in ((), (EARLY,), (Motion(CAR, 10.3),)):
      with self.subTest(truth=truth):
        scene = Scene("single", "green", truth[0] if truth else None, Camera(None))
        old = single_score(scene, "nominal", r, r, None)
        row = score(truth, r)
        for name, value in row.items():
          if name in old:
            self.assertEqual(value, old[name], name)
        self.assertEqual(row["contact_actor"], "A" if old["contact_s"] is not None else None)
        self.assertIsNone(row["b_move_m"])
        self.assertEqual(row["first_stop_gap_m"], LINE - 15.)
        self.assertAlmostEqual(row["restart_s"], 6.01)
        self.assertAlmostEqual(row["crossing_s"], 10.2)

  def test_first_and_simultaneous_contacts(self):
    r = trace()
    person = Motion(PERSON, 10.5)
    car = Motion(CAR, 10.3)
    for pair, first in (((person, car), "B"), ((car, person), "A")):
      row = score(pair, r)
      self.assertEqual(row["contact_actor"], first)
      self.assertAlmostEqual(row["contact_s"], 10.3)
    same = score((person, replace(person, side=1)), r)
    self.assertEqual((same["contact_actor"], same["contact_type"]), ("A+B", "front"))
    lateral = Motion(CAR, 10.44 + CAR.half_time, 1)
    both = score((person, lateral), r)
    self.assertEqual((both["contact_actor"], both["contact_type"]), ("A+B", "front+side"))
    self.assertAlmostEqual(both["contact_s"], 10.44)
    self.assertEqual(score((person, replace(lateral, center=lateral.center + .00001)), r)["contact_actor"], "A")

  def test_no_post_contact_credit(self):
    r = trace()
    early_hit = Motion(replace(PERSON, station=10.315), 2.)
    r.cols["a_true"][100] = -2.
    r.cols["v_true"][201] = 4.
    truth = (early_hit, Motion(PERSON, 6.))
    row = score(truth, r)
    self.assertAlmostEqual(row["contact_s"], 2.003)
    self.assertAlmostEqual(row["impact_kph"], 4.7 * 3.6)
    self.assertEqual(row["peak_decel"], 2.)
    for k in ("stop_s", "restart_s", "first_stop_gap_m", "terminal_stop", "cleared_zone", "crossing_s", "crossing_kph", "b_move_m"):
      self.assertIsNone(row[k], k)
    r.cols["a_true"][201:] = -8.
    r.cols["v_true"][202:] = 0.
    r.cols["pcm_cmd"][201:] = r.cols["acc_sent"][201:] = 1.
    self.assertEqual(row, score(truth, r))

  def test_first_contact_caps_b_distance_between_ticks(self):
    r = trace()
    a = Motion(replace(PERSON, station=25.305), 8.)
    b = Motion(PERSON, 8., 1)
    r.cols["acc_sent"][801] = r.cols["pcm_cmd"][801] = 1.
    row = score((a, b), r)
    self.assertAlmostEqual(row["contact_s"], 8.001)
    self.assertAlmostEqual(row["b_move_s"], 7.)
    self.assertIsNone(row["b_command_s"])
    self.assertAlmostEqual(row["b_move_m"], 5.005)

  def test_overlap_between_ticks_and_fresh_command(self):
    r = trace()
    # B overlaps from 6.503 through 8.503. The car is already moving.
    r.cols["pcm_cmd"][650:655] = .1
    r.cols["acc_sent"][[650, 652, 653, 654]] = 1.
    r.cols["cancel_req"][652] = 1.
    r.cols["pcm_cmd"][653] = 0.
    row = score((EARLY, Motion(PERSON, 7.503)), r)
    self.assertAlmostEqual(row["b_move_s"], 6.51)
    self.assertAlmostEqual(row["b_command_s"], 6.54)
    self.assertAlmostEqual(row["b_move_m"], 10.)
    self.assertTrue(row["cleared_zone"])

  def test_overlap_edges_and_stopped_actor(self):
    r = trace()
    r.cols["acc_sent"][[300, 500]] = r.cols["pcm_cmd"][[300, 500]] = 1.
    # Stop itself is excluded, the last instant of overlap is included.
    row = score((EARLY, Motion(PERSON, 4.)), r)
    self.assertIsNone(row["b_move_s"])
    self.assertEqual(row["b_command_s"], 5.)
    self.assertEqual(row["b_move_m"], 0.)
    b = Motion(PERSON, 4., stop=1.2)
    row = score((EARLY, b), r)
    self.assertEqual(row["contact_actor"], "B")
    self.assertAlmostEqual(row["b_move_s"], 6.01)
    self.assertAlmostEqual(row["b_move_m"], PERSON.bounds[0] - 15.)
    # Outside the band, gone by first stop, first overlap after nose passes, or after tail clears.
    for absent in (replace(b, stop=1.200001), Motion(PERSON, 2.), Motion(PERSON, 11.6), Motion(PERSON, 15.)):
      row = score((EARLY, absent), r)
      for key in ("b_move_s", "b_command_s", "b_move_m"):
        self.assertIsNone(row[key], (absent, key))

  def test_command_at_contact_is_not_before_b(self):
    r = trace()
    r.cols["acc_sent"][1044] = r.cols["pcm_cmd"][1044] = 1.
    row = score((EARLY, Motion(PERSON, 10.)), r)
    self.assertAlmostEqual(row["contact_s"], 10.44)
    self.assertIsNone(row["b_command_s"])
    self.assertAlmostEqual(row["b_move_m"], PERSON.bounds[0] - 30.)

  def test_first_stays_second_leaves_and_order_is_symmetric(self):
    r = trace()
    a = Motion(PERSON, 4., stop=0.)
    b = Motion(replace(PERSON, station=36.5), 4.5, side=1)
    # B clears at 5.5 s, before the positive request and restart. A remains in the lane.
    r.cols["acc_sent"][575] = r.cols["pcm_cmd"][575] = 1.
    row = score((a, b), r)
    self.assertEqual(row["contact_actor"], "A")
    self.assertAlmostEqual(row["a_command_s"], 5.75)
    self.assertAlmostEqual(row["a_move_s"], 6.01)
    self.assertAlmostEqual(row["a_move_m"], PERSON.bounds[0] - 15.)
    self.assertIsNone(row["b_command_s"])
    self.assertIsNone(row["b_move_s"])
    self.assertEqual(row["b_move_m"], 0.)
    swapped, single, empty = score((b, a), r), score((a,), r), score((), r)
    self.assertEqual(swapped["contact_actor"], "B")
    for key in ("move_s", "command_s", "move_m"):
      self.assertEqual(row["a_" + key], swapped["b_" + key])
      self.assertEqual(row["b_" + key], swapped["a_" + key])
      self.assertEqual(row["a_" + key], single["a_" + key])
      self.assertIsNone(empty["a_" + key])

  def test_exact_clearance_and_terminal_window(self):
    r = trace()
    r.cols["x"] = np.minimum(r.cols["x"], CAR.bounds[1])
    r.cols["v_true"][r.cols["x"] == CAR.bounds[1]] = 0.
    row = score((), r)
    self.assertFalse(row["cleared_zone"])
    self.assertTrue(row["terminal_stop"])
    r.cols["v_true"][1950] = .01
    self.assertFalse(score((), r)["terminal_stop"])

  def test_reject_wrong_horizon_or_extra_actor(self):
    with self.assertRaises(ValueError):
      score((), trace(), duration=30.)
    with self.assertRaises(ValueError):
      score((EARLY,) * 3, trace())
