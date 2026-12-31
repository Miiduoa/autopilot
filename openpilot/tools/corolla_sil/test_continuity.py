"""Receiver clocks, common failures and negative controls. No data downloads."""
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import continuity as con, view_camera
from openpilot.tools.corolla_sil.test_view_camera import P2, PERSON
from openpilot.tools.corolla_sil.test_view_stream import world

BOXES = np.array([[56., 30., 64., 55.], [90., 30., 100., 55.]])
EMPTY = BOXES[:0]


def ready(policy):
  rule = con.Recovery(policy)
  rule.step(2., (1., 5.))
  answer, state = rule.step(2., (), 0, con.Receipt(0, False, 0, 0, True))
  if answer != (5.,) or not state.extra:
    raise AssertionError("Expected retained line at rest")
  return rule


def accept(rule, frame, nonempty=True, agrees=True, **overrides):
  receipt = replace(con.Receipt(frame, True, int(nonempty), int(nonempty), agrees), **overrides)
  return rule.step(2., (), frame, receipt)


class TestPackets(unittest.TestCase):
  def test_no_double_matches(self):
    self.assertTrue(con.match(EMPTY, EMPTY))
    self.assertFalse(con.match(BOXES, EMPTY))
    self.assertTrue(con.match(BOXES, BOXES[::-1]+1))
    self.assertFalse(con.match(BOXES[[0, 0]], BOXES))

  def test_outage_empty_and_status_distinct(self):
    for name in con.FAULTS:
      before, initial = con.perturb(name, 2, 3, P2, BOXES, BOXES)
      np.testing.assert_array_equal(before, BOXES)
      self.assertTrue(initial.valid)
      for frame in (3, 42):
        blank, invalid = con.perturb(name, frame, 3, P2, BOXES, BOXES)
        self.assertEqual(len(blank), 0)
        self.assertEqual(invalid.valid, name == "unmarked")
        self.assertTrue(invalid.agrees)
      self.assertTrue(con.perturb(name, 43, 3, P2, BOXES, BOXES)[1].valid)

  def test_mask_primary_or_both(self):
    for name in ("side", "both_side"):
      boxes, packet = con.perturb(name, 44, 3, P2, BOXES, BOXES)
      np.testing.assert_array_equal(boxes, BOXES[1:])
      self.assertEqual(packet.agrees, name == "both_side")
      self.assertEqual(packet.other, 1 if name == "both_side" else 2)
    self.assertEqual(len(BOXES), 2)

  def test_glimpse_stale_and_silent(self):
    for f in (43, 44, 45, 46):
      _, packet = con.perturb("glimpse", f, 3, P2, BOXES, BOXES)
      self.assertEqual(packet.boxes, 2 if f < 46 else 0)
      self.assertEqual(packet.other, 2)
      self.assertEqual(con.perturb("stale", f, 3, P2, BOXES, BOXES)[1].stamp, 42)
      self.assertEqual(con.perturb("silent", f, 3, P2, BOXES, BOXES)[1], con.Receipt(f, True, 0, 2, False))

  def test_shared_blank_indistinguishable_from_vacant(self):
    for f in range(43, 60):
      hidden, left = con.perturb("common", f, 3, P2, BOXES, BOXES[::-1])
      clear, right = con.perturb("clear", f, 3, P2, EMPTY, EMPTY)
      self.assertEqual(left, right)
      np.testing.assert_array_equal(hidden, clear)

  def test_clear_keeps_prior_people_and_other_objects(self):
    base = world()
    vehicle = (*PERSON[:-1], False)
    labels = np.zeros((9, 11))
    labels[:, 0] = np.arange(9)
    sample = replace(base, actors=[view_camera.actors([PERSON, vehicle])]*9,
                     scene=replace(base.scene, gt=labels.copy(), gps_gt=labels.copy()))
    clear = con.clear_world(sample, 5)
    self.assertEqual(len(clear.scene.gt), 5)
    self.assertEqual(len(clear.scene.gps_gt), 5)
    self.assertEqual(len(sample.scene.gt), 9)
    self.assertEqual(clear.actors[4].pedestrian.sum(), 1)
    np.testing.assert_array_equal(clear.actors[5].pedestrian, [False])
    self.assertEqual(sample.actors[5].pedestrian.sum(), 1)

  def test_common_blindness_ends_at_expected_capture(self):
    base = world(60)
    sensor = con.Pair(base, "common", 3, 2)
    for frame in range(46):
      image = sensor.observe(base.actors[frame], np.eye(4), 10, .5)
      self.assertEqual(len(image.boxes), int(frame < 3 or frame >= 45))
      self.assertEqual(sensor.receipts[-1].valid, not 3 <= frame < 43)
    for b in (-1, True, 17):
      with self.assertRaises(ValueError):
        con.Pair(base, "common", 3, b)
    with self.assertRaises(ValueError):
      con.Pair(base, "recover", 3, 1)


class TestRecovery(unittest.TestCase):
  def test_missing_flag_or_moving_at_failure(self):
    for policy in con.POLICIES:
      rule = con.Recovery(policy)
      rule.step(1., (4.,))
      self.assertFalse(rule.step(1., (), 0, con.Receipt(0, True, 0, 0, True))[1].blocked)
      rule.step(1., (4.,))
      self.assertEqual(rule.step(1.001, (), 1, con.Receipt(1, False, 0, 0, True))[0], ())
      self.assertEqual(rule.step(1.001, (), 2, con.Receipt(2, False, 0, 0, True))[0], ())

  def test_no_position_no_hold(self):
    rule = con.Recovery("monitor")
    rule.step(2., (1.,))
    self.assertEqual(rule.step(2., (), 0, con.Receipt(0, False, 0, 0, True))[0], ())

  def test_no_double_count_at_20_hz(self):
    for p in ("monitor", "agree", "any"):
      rule = ready(p)
      for i in (1, 2):
        self.assertTrue(accept(rule, i)[1].extra)
        result, state = rule.step(2., ())
        self.assertEqual(result, (5.,))
        self.assertEqual(state.streak, i)
      self.assertFalse(accept(rule, 3)[1].blocked)

  def test_empty_agreement_and_nonempty_disagreement(self):
    for present, agrees, permits in ((False, True, {"agree", "monitor", "flag"}), (True, False, {"any", "flag"})):
      for p in con.POLICIES:
        rule = ready(p)
        states = [accept(rule, i, present, agrees)[1] for i in (1, 2, 3)]
        self.assertEqual(not states[-1].blocked, p in permits)

  def test_old_stamp_cannot_complete_a_streak(self):
    for p in ("monitor", "agree", "any"):
      rule = ready(p)
      accept(rule, 1)
      accept(rule, 2)
      self.assertEqual(accept(rule, 3, stamp=2)[1].streak, 0)
      self.assertTrue(accept(rule, 4)[1].blocked)

  def test_recheck_until_departure_only(self):
    for p in con.POLICIES:
      rule = ready(p)
      for i in (1, 2, 3):
        accept(rule, i)
      self.assertEqual(accept(rule, 4, False, False)[1].extra, p == "monitor")
      self.assertFalse(rule.step(2.00001, ())[1].extra)
      self.assertFalse(rule.step(2.00001, (), 5, con.Receipt(5, True, 0, 1, False))[1].blocked)

  def test_existing_candidate_has_priority(self):
    for p in con.POLICIES:
      rule = ready(p)
      result, state = rule.step(2., (1., 6.), 1, con.Receipt(1, False, 0, 0, True))
      self.assertEqual(result, (1., 6.))
      self.assertFalse(state.extra)
      self.assertTrue(state.blocked)

  def test_unknown_policy_and_invalid_clock(self):
    with self.assertRaises(ValueError):
      con.Recovery("unknown")
    with self.assertRaises(ValueError):
      ready("any").step(2., (), 2)
    with self.assertRaises(ValueError):
      con.perturb("unknown", 0, 1, P2, EMPTY, EMPTY)
