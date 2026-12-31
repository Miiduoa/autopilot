"""Virtual Corolla CAN through the Toyota parser and modeld's lane-change decision helper.
Only the requested maneuver is tested. No vision, lateral trajectory or steering actuation.
"""
import os
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from opendbc.car import DT_CTRL, gen_empty_fingerprint
from opendbc.car.can_definitions import CanData
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR, STEER_THRESHOLD, ToyotaFlags
from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper, LaneChangeState
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeMode
from openpilot.sunnypilot.selfdrive.controls.lib.relc import RoadEdgeLaneChangeController
from openpilot.tools.corolla_sil.simulated_car import SimulatedCorolla

NUDGE = STEER_THRESHOLD + 1


class TestCorollaLaneChange(unittest.TestCase):
  def setUp(self):
    root = self.enterContext(TemporaryDirectory())
    self.enterContext(patch.dict(os.environ, PARAMS_ROOT=root, OPENPILOT_PREFIX="lane"))

  def start(self, *, kph=60., has_bsm=True, automatic=False):
    self.car = SimulatedCorolla(v0=kph / 3.6, has_bsm=has_bsm)
    fp = gen_empty_fingerprint()
    for f in self.car.can_frames():
      fp[f.src][f.address] = len(f.dat)
    model = CAR.TOYOTA_COROLLA_TSS2
    cp = CarInterface.get_params(model, fp, [], False, False, docs=False)
    cp_sp = CarInterface.get_params_sp(cp, model, fp, [], False, False, docs=False)
    self.assertEqual(bool(cp.flags & ToyotaFlags.HAS_BSM), has_bsm)
    self.assertFalse(cp.flags & ToyotaFlags.HYBRID)
    self.ci = CarInterface(cp, cp_sp)
    self.nanos = 1_000_000_000
    if automatic:
      Params().put("AutoLaneChangeTimer", AutoLaneChangeMode.HALF_SECOND, block=True)
    self.dh = DesireHelper()
    self.edge = RoadEdgeLaneChangeController()
    self.tick(blinker=0)

  def tick(self, *, blinker=1, torque=0, bsm="", active=True, brake=False, prob=1., missing_lane=False, close_edge=False):
    self.car.driver.blinker = blinker
    self.car.brake_pressed = brake
    pack = self.car.packer.make_can_msg
    overrides = [pack("STEER_TORQUE_SENSOR", 0, {"STEER_TORQUE_DRIVER": torque})]
    if bsm:
      overrides.append(pack("BSM", 0, {bsm: 1}))
    updates = {addr: CanData(addr, data, bus) for addr, data, bus in overrides}
    for _ in range(round(DT_MDL / DT_CTRL)):
      self.nanos += round(DT_CTRL * 1e9)
      frames = [updates.get(f.address, f) if f.src == 0 else f for f in self.car.can_frames()]
      cs, _ = self.ci.update([(self.nanos, frames)])
    self.assertTrue(cs.canValid)
    self.assertEqual(cs.leftBlinker, blinker == 1)
    self.assertEqual(cs.rightBlinker, blinker == 2)
    self.assertEqual(cs.steeringTorque, torque)
    self.assertEqual(cs.brakePressed, brake)
    self.assertEqual(cs.leftBlindspot, bsm.startswith("L_"))
    self.assertEqual(cs.rightBlindspot, bsm.startswith("R_"))
    edges = [SimpleNamespace(y=[-2.]), SimpleNamespace(y=[8.])] if close_edge else None
    self.edge.update([.01 if close_edge else 1., 1.], [0. if missing_lane else 1., 1., 1., 1.], cs.vEgo, edges)
    self.dh.update(cs, active, prob, self.edge.left_edge_detected, self.edge.right_edge_detected)
    return self.dh.desire

  def test_default_requires_directional_nudge_and_clear_blindspot(self):
    self.start()
    self.assertEqual(self.dh.alc.lane_change_set_timer, AutoLaneChangeMode.NUDGE)
    for _ in range(25):
      self.assertEqual(self.tick(), log.Desire.none)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.preLaneChange)
    for torque in (-NUDGE, STEER_THRESHOLD):
      self.assertEqual(self.tick(torque=torque), log.Desire.none)
    for bsm in ("L_ADJACENT", "L_APPROACHING"):
      self.assertEqual(self.tick(torque=NUDGE, bsm=bsm), log.Desire.none)
    self.assertEqual(self.tick(torque=NUDGE), log.Desire.laneChangeLeft)
    self.assertEqual(self.tick(active=False), log.Desire.none)
    self.assertEqual(self.dh.lane_change_state, LaneChangeState.off)

  def test_torque_held_across_engagement_does_not_acknowledge(self):
    self.start()
    self.tick(blinker=2, torque=-NUDGE, active=False)
    for _ in range(3):
      self.assertEqual(self.tick(blinker=2, torque=-NUDGE), log.Desire.none)
    self.tick(blinker=2)
    self.assertEqual(self.tick(blinker=2, torque=-NUDGE, bsm="R_APPROACHING"), log.Desire.none)
    self.assertEqual(self.tick(blinker=2, torque=-NUDGE), log.Desire.laneChangeRight)

  def test_below_minimum_speed(self):
    self.start(kph=30., automatic=True)
    for _ in range(25):
      self.assertEqual(self.tick(torque=NUDGE), log.Desire.none)
      self.assertEqual(self.dh.lane_change_state, LaneChangeState.off)

  def test_automatic_once_per_signal_and_brake_inhibits(self):
    self.start(automatic=True)
    self.tick()
    self.tick(brake=True)
    for _ in range(25):
      self.assertEqual(self.tick(), log.Desire.none)
    self.tick(blinker=0)
    for _ in range(25):
      self.assertEqual(self.tick(bsm="L_APPROACHING"), log.Desire.none)
    self.assertEqual(self.tick(), log.Desire.laneChangeLeft)
    for _ in range(15):
      self.tick(prob=0.)
    for _ in range(25):
      self.assertEqual(self.tick(), log.Desire.none)

  def probe_coverage_gaps(self):
    """Print current limitations without making their persistence a test requirement."""
    Params().put_bool("RoadEdgeLaneChangeEnabled", True, block=True)
    self.start(automatic=True, has_bsm=False)
    for i in range(1, 31):
      if self.tick(missing_lane=True) == log.Desire.laneChangeLeft:
        print(f"No BSM, uncertain road edge, missing outer lane marker: left request at {(i - 1) * DT_MDL:.2f} s")
        break
    else:
      print("No request in 30 samples")
    self.start(automatic=True)
    for _ in range(15):
      self.tick()
    self.assertEqual(self.dh.desire, log.Desire.laneChangeLeft)
    print("Left request persists when BSM first appears after start:", self.tick(bsm="L_ADJACENT") == log.Desire.laneChangeLeft)
    # Compare an edge first seen at the signal with one already established.
    for warmup in (0, 25):
      self.start(automatic=True)
      for _ in range(warmup):
        self.tick(blinker=0, missing_lane=True, close_edge=True)
      requested = blocked = None
      for i in range(31):
        desire = self.tick(missing_lane=True, close_edge=True)
        if requested is None and desire == log.Desire.laneChangeLeft:
          requested = round(i * DT_MDL, 2)
        if blocked is None and self.edge.left_edge_detected:
          blocked = round(i * DT_MDL, 2)
      print(f"Times (s): prior edge exposure {warmup * DT_MDL:.2f}, first request {requested}, first block {blocked},",
            "still requesting at 1.5 s:", self.dh.desire == log.Desire.laneChangeLeft)
