import unittest
from dataclasses import replace

import numpy as np

from openpilot.common.hardware import PC
from openpilot.tools.corolla_sil.group_trials import summarize
from openpilot.tools.corolla_sil.group_yield import APPROACH, METHODS, GroupGate, RangeCamera, replay, trials
from openpilot.tools.corolla_sil.yielding import FRAME, PERSON, Camera, Motion, Reading
from openpilot.tools.corolla_sil.yielding import replay as single_replay

TRIALS = {s.name: s for s in trials()}


def holds(name: str, method: str, reverse: bool = False) -> list[list[float]]:
  # Fixed observation point isolates association and release from plant response.
  gate = GroupGate(method)
  cameras = TRIALS[name].cameras
  result = []
  for ms in range(0, 12000, FRAME):
    samples = tuple(r for camera in cameras if (r := camera.sample(ms, 33.)) is not None)
    result.append(gate.update(ms, samples[::-1] if reverse else samples, 33., 0.))
  return result


class TestGroupGate(unittest.TestCase):
  def test_input_contract(self):
    with self.assertRaises(ValueError):
      GroupGate("truth")
    gate = GroupGate("tracks")
    with self.assertRaises(ValueError):
      gate.update(0, (Reading(50, 37., 2., 1.),), 10., 1.)
    gate.update(0, (), 10., 1.)
    with self.assertRaises(ValueError):
      gate.update(100, (), 10., 1.)

  def test_order_invariance(self):
    for method in METHODS:
      for scene in ("opposite", "following", "standing", "lost_standing", "brief_gap", "parallel_swap"):
        self.assertEqual(holds(scene, method), holds(scene, method, True))
      left, right = Reading(0, 37., 1., 1.2), Reading(0, 36., -1., 1.2)
      self.assertEqual(GroupGate(method).update(0, (left, right), 0., 5.), GroupGate(method).update(0, (right, left), 0., 5.))

  def test_bias_does_not_extend_visibility(self):
    source = Motion(PERSON, 5.75)
    unbiased = Camera(source)
    biased = RangeCamera(source, bias_x=1.)
    for x in (0., 36., 38., 39.):
      for ms in range(0, 10000, FRAME):
        a, b = unbiased.sample(ms, x), biased.sample(ms, x)
        self.assertEqual(b, None if a is None else replace(a, near=a.near + 1.))

  def test_indistinguishable_streams(self):
    for group in (("one", "miss", "empty_phantom"), ("lost_standing", "lost_moving", "lost_phantom"),
                  ("second_wave", "phantom"), ("first_lost_standing", "first_lost_moving")):
      self.assertEqual(len({TRIALS[k].cameras for k in group}), 1)
      self.assertEqual(len({TRIALS[k].truth for k in group}), len(group))

  def test_disappearance_and_recovery(self):
    self.assertFalse(holds("lost_standing", "nearest")[-1])
    for method in ("tracks", "projected"):
      self.assertEqual(len(holds("lost_standing", method)[-1]), 1)
      self.assertFalse(holds("brief_gap", method)[-1])
    self.assertEqual(max(map(len, holds("long_gap", "tracks"))), 3)
    self.assertTrue(holds("long_gap", "tracks")[-1])
    self.assertFalse(holds("long_gap", "projected")[-1])

  def test_ambiguous_associations(self):
    self.assertTrue(holds("swap_32", "tracks")[-1])
    self.assertFalse(holds("swap_33", "tracks")[-1])
    self.assertTrue(holds("swap_33", "projected")[-1])
    self.assertFalse(holds("swap_33_early", "projected")[-1])
    self.assertTrue(holds("swap_33_late", "tracks")[-1])
    for method in METHODS:
      self.assertFalse(holds("parallel_swap", method)[-1])
      self.assertTrue(holds("edge", method)[-1])
      self.assertFalse(holds("edge_bias", method)[-1])

  def test_two_detections_cannot_update_the_same_track(self):
    gate = GroupGate("tracks")
    point = Reading(0, 37., .2, 1.2)
    gate.update(0, (point,), 0., 3.)
    x = replace(point, ms=FRAME)
    self.assertEqual(gate.update(FRAME, (x, x), 0., 3.), [37., 37.])
    self.assertEqual(len(gate.tracks), 2)


@unittest.skipUnless(PC, "Desktop SIL only")
class TestGroupReplay(unittest.TestCase):
  def test_single_trace_and_missed_second_person(self):
    trial = TRIALS["one"]
    loop, result = replay("nominal", trial.cameras, "projected")
    previous, reference = single_replay(APPROACH, "nominal", trial.cameras[0], "predict")
    for key in ("x", "v_true", "a_true", "pcm_cmd", "acc_sent", "should_stop"):
      np.testing.assert_array_equal(result.cols[key], reference.cols[key])
    self.assertEqual([e.ms for e in loop.events if e.visible_a], previous.delivered)
    self.assertEqual([e.ms for e in loop.events if e.changed], previous.changed)
    observed = summarize(trial, "nominal", "projected", loop.events, result)
    missed = summarize(TRIALS["miss"], "nominal", "projected", loop.events, result)
    self.assertTrue(observed["cleared_zone"])
    self.assertEqual(observed["restart_s"], missed["restart_s"])
    self.assertEqual(missed["contact_actor"], "B")
    self.assertLess(missed["restart_s"], missed["contact_s"])
    self.assertIsNone(missed["terminal_stop"])
    self.assertTrue(all(t <= missed["contact_s"] for k, t in missed.items() if k.endswith("_s") and t is not None))
