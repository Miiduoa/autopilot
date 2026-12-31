import os
import unittest
from tempfile import TemporaryDirectory
from typing import cast
from unittest.mock import patch

from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import STEER_THRESHOLD
from openpilot.cereal import log
from openpilot.common.hardware import PC
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeMode
from openpilot.tools.corolla_sil import lane_intent
from openpilot.tools.corolla_sil.lane_intent import Intent, replay

CLEAR = (False,) * 41


@unittest.skipUnless(PC, "Desktop only")
class TestLaneIntent(unittest.TestCase):
  def test_timing_both_directions_and_late_bsm(self):
    # Measure persistence from the actual helper so a future late-BSM cancellation
    # can change the outcome without the harness requiring a continued request.
    update = DesireHelper.update
    observations = []

    def observe(helper, cs, **kwargs):
      update(helper, cs, **kwargs)
      observations.append((cs.steeringTorque, cs.leftBlindspot, cs.rightBlindspot, helper.desire))

    bsm = tuple(i in (9, 11, 12, 40) for i in range(41))
    for direction, desired, sign in (("left", log.Desire.laneChangeLeft, 1), ("right", log.Desire.laneChangeRight, -1)):
      observations.clear()
      with patch.object(DesireHelper, "update", observe), patch.object(CarInterface, "apply", side_effect=AssertionError):
        outcome = replay(125. / 3.6, direction, bsm)
      self.assertEqual(len(observations), 42)
      self.assertEqual(observations[0], (0, False, False, log.Desire.none))
      observed = observations[1:]
      self.assertEqual([(i, t) for i, (t, *_) in enumerate(observed) if t], [(10, sign * (STEER_THRESHOLD + 1))])
      self.assertEqual(tuple(pair[1 if sign > 0 else 2] for pair in observed), bsm)
      self.assertEqual(outcome.request_s, .5)
      self.assertEqual(outcome.late_bsm_s, .55)
      self.assertEqual(outcome.persisted, observed[11][3] == desired)
      self.assertEqual(outcome.overlap_frames, sum(observed[i][3] == desired for i in (11, 12, 40)))

  def test_bsm_at_nudge_blocks_no_retry(self):
    for direction in ("left", "right"):
      self.assertEqual(replay(20., direction, tuple(i == 10 for i in range(41))), Intent(None, None, None, 0))
      self.assertEqual(replay(20., direction, CLEAR[:11]), Intent(.5, None, None, 0))

  def test_absent_bsm_hardware_never_reports_occupancy(self):
    self.assertEqual(replay(20., "right", (True,) * 41, has_bsm=False), replay(20., "right", CLEAR))
    self.assertIsNone(replay(20., "right", (True,) * 41, has_bsm=True).request_s)

  def test_speed_threshold_after_can_quantization(self):
    for kph, request in ((20., None), (32.18, None), (32.19, .5), (125., .5)):
      self.assertEqual(replay(kph / 3.6, "left", CLEAR[:11]).request_s, request)

  def test_caller_params_are_ignored_and_preserved(self):
    with TemporaryDirectory() as root, patch.dict(os.environ, PARAMS_ROOT=root, OPENPILOT_PREFIX="caller"):
      Params().put("AutoLaneChangeTimer", AutoLaneChangeMode.OFF, block=True)
      self.assertEqual(replay(20., "left", CLEAR).request_s, .5)
      self.assertEqual(Params().get("AutoLaneChangeTimer"), AutoLaneChangeMode.OFF)

  def test_invalid_inputs_and_device_refused(self):
    with patch.object(lane_intent, "PC", False), self.assertRaises(RuntimeError):
      replay(20., "left", CLEAR)
    for speed, direction, samples in ((-1., "left", CLEAR), (float("nan"), "right", CLEAR), (20., "other", CLEAR),
                                      (20., "left", CLEAR[:10]), (20., "left", cast(tuple[bool, ...], (*CLEAR, 1)))):
      with self.assertRaises(ValueError):
        replay(speed, direction, samples)
