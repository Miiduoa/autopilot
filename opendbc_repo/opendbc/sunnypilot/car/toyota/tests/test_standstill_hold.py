"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math
import unittest
from types import SimpleNamespace

from opendbc.car import structs
from opendbc.car.toyota.carcontroller import CarController
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR, DBC, ToyotaFlags
from opendbc.sunnypilot.car.interfaces import setup_interfaces
from opendbc.sunnypilot.car.toyota.standstill_hold import ACC_DT, HOLD_ACCEL, MAX_GRADE_ACCEL, SETTLE_TIME, StandstillHold
from opendbc.sunnypilot.car.toyota.values import ToyotaFlagsSP

LongCtrlState = structs.CarControl.Actuators.LongControlState
SETTLE_FRAMES = int(SETTLE_TIME / ACC_DT) + 2
GRADE_5_PCT = math.asin(MAX_GRADE_ACCEL / 9.81)


def settle(hold, pitch=0.0, frames=SETTLE_FRAMES):
  for _ in range(frames):
    hold.update(stopping=True, standstill=True, long_active=True, pitch=pitch)
  return hold


class TestStandstillHold(unittest.TestCase):
  def test_full_request_until_settled(self):
    hold = StandstillHold()
    for _ in range(int(SETTLE_TIME / ACC_DT)):
      assert not hold.update(True, True, True, 0.0)
      assert hold.apply(-2.0) == -2.0
    settle(hold, frames=2)
    assert hold.relaxed
    assert hold.apply(-2.0) == HOLD_ACCEL

  def test_apply_only_relaxes_and_limit_only_tightens(self):
    hold = settle(StandstillHold())
    assert hold.apply(-0.2) == -0.2
    assert hold.limit(-0.2) == HOLD_ACCEL
    assert hold.limit(-1.0) == -1.0
    fresh = StandstillHold()
    assert fresh.apply(-2.0) == -2.0
    assert fresh.limit(0.5) == 0.5

  def test_not_while_moving(self):
    hold = StandstillHold()
    for _ in range(SETTLE_FRAMES * 3):
      assert not hold.update(stopping=True, standstill=False, long_active=True, pitch=0.0)
    assert hold.apply(-2.0) == -2.0

  def test_not_on_a_grade(self):
    for pitch in (GRADE_5_PCT * 1.2, -GRADE_5_PCT * 1.2):
      hold = settle(StandstillHold(), pitch=pitch, frames=SETTLE_FRAMES * 3)
      assert hold.apply(-2.0) == -2.0
    assert settle(StandstillHold(), pitch=GRADE_5_PCT * 0.8).apply(-2.0) == HOLD_ACCEL

  def test_grade_appearing_brings_back_full_request(self):
    hold = settle(StandstillHold())
    hold.update(True, True, True, GRADE_5_PCT * 1.5)
    assert hold.apply(-2.0) == -2.0

  def test_slip_keeps_full_request_until_next_launch(self):
    hold = settle(StandstillHold())
    assert hold.relaxed
    # the wheels turn while lightly held
    assert not hold.update(stopping=True, standstill=False, long_active=True, pitch=0.0)
    assert hold.apply(-2.0) == -2.0
    # standing again, but this stop stays on the full request
    settle(hold, frames=SETTLE_FRAMES * 3)
    assert hold.apply(-2.0) == -2.0
    # after a launch the next stop may relax again
    hold.update(stopping=False, standstill=False, long_active=True, pitch=0.0)
    assert settle(hold).apply(-2.0) == HOLD_ACCEL

  def test_reset_when_not_stopping_or_inactive(self):
    for kwargs in (dict(stopping=False, standstill=True, long_active=True), dict(stopping=True, standstill=True, long_active=False)):
      hold = settle(StandstillHold())
      assert not hold.update(pitch=0.0, **kwargs)
      assert hold.apply(-2.0) == -2.0


def get_params(platform, light_hold_param=True):
  CP = CarInterface.get_non_essential_params(platform)
  CP_SP = CarInterface.get_non_essential_params_sp(CP, platform)
  setup_interfaces(CarInterface, CP, CP_SP, [{"ToyotaLightStandstillHold": light_hold_param}])
  return CP, CP_SP


class TestLightStandstillHoldFlag(unittest.TestCase):
  def test_gas_corolla_tss2(self):
    CP, CP_SP = get_params(CAR.TOYOTA_COROLLA_TSS2)
    assert not CP.flags & ToyotaFlags.HYBRID
    assert CP_SP.flags & ToyotaFlagsSP.LIGHT_STANDSTILL_HOLD

  def test_param_off(self):
    _, CP_SP = get_params(CAR.TOYOTA_COROLLA_TSS2, False)
    assert not CP_SP.flags & ToyotaFlagsSP.LIGHT_STANDSTILL_HOLD

  def test_other_platforms_untouched(self):
    for platform in (CAR.TOYOTA_RAV4_TSS2, CAR.TOYOTA_CAMRY_TSS2, CAR.TOYOTA_PRIUS, CAR.LEXUS_ES_TSS2):
      _, CP_SP = get_params(platform)
      assert not CP_SP.flags & ToyotaFlagsSP.LIGHT_STANDSTILL_HOLD


class TestCarControllerStandstill(unittest.TestCase):
  """the ACC_CONTROL request the car actually gets while it is held at a stop"""

  def run_stop(self, flags_sp, pitch=0.0, seconds=4.0, pid_i=0.0):
    platform = CAR.TOYOTA_COROLLA_TSS2
    CP = CarInterface.get_non_essential_params(platform)
    CP_SP = CarInterface.get_non_essential_params_sp(CP, platform)
    CP_SP.flags |= flags_sp
    cc = CarController(DBC[platform], CP, CP_SP)
    cc.long_pid.i = pid_i  # what the PCM compensation had wound up to when the car stopped

    CS = SimpleNamespace(out=structs.CarState(vEgo=0.0, aEgo=0.0, standstill=True), gvc=0.0, pcm_acc_status=8, acc_type=1, pcm_follow_distance=2,
                         lkas_hud={}, secoc_synchronization=None)
    CS.out.cruiseState.enabled = True
    CC = structs.CarControl(enabled=True, longActive=True)
    CC.actuators.accel = CP.stopAccel
    CC.actuators.longControlState = LongCtrlState.stopping
    CC.orientationNED = [0.0, pitch, 0.0]

    accels = []
    for i in range(int(seconds * 100)):
      cc.update(CC.as_reader(), structs.CarControlSP(), CS, i * 10_000_000)
      accels.append(cc.accel)

    # traffic moves: longcontrol leaves the stopping state with a small positive request
    CC.actuators.accel = 0.3
    CC.actuators.longControlState = LongCtrlState.pid
    for i in range(100):
      cc.update(CC.as_reader(), structs.CarControlSP(), CS, (i + 1000) * 10_000_000)
      if cc.accel > 0.0:
        return accels, i / 100
    return accels, None

  def test_stock_holds_with_stop_accel(self):
    accels, t_positive = self.run_stop(0)
    assert min(accels[-50:]) == max(accels[-50:]) == -2.0
    assert 0.45 < t_positive < 0.65  # the request needs half a second to unwind

  def test_light_hold(self):
    accels, t_positive = self.run_stop(ToyotaFlagsSP.LIGHT_STANDSTILL_HOLD.value)
    assert all(abs(a + 2.0) < 1e-6 for a in accels[60:int(SETTLE_TIME * 100) - 5])  # the full request first, until the car has settled
    assert abs(accels[-1] - HOLD_ACCEL) < 1e-6
    assert t_positive < 0.2

  def test_light_hold_is_never_lighter_than_the_hold_request(self):
    accels, _ = self.run_stop(ToyotaFlagsSP.LIGHT_STANDSTILL_HOLD.value, pid_i=0.8)
    assert max(accels[int(SETTLE_TIME * 100) + 60:]) <= HOLD_ACCEL + 1e-6
    # compensation that asks for more brake is kept
    accels, _ = self.run_stop(ToyotaFlagsSP.LIGHT_STANDSTILL_HOLD.value, pid_i=-0.4)
    assert accels[int(SETTLE_TIME * 100) + 60] < HOLD_ACCEL - 0.2

  def test_light_hold_keeps_stop_accel_on_a_hill(self):
    accels, t_positive = self.run_stop(ToyotaFlagsSP.LIGHT_STANDSTILL_HOLD.value, pitch=math.radians(5.0))
    assert accels[-1] == -2.0
    assert t_positive > 0.45


if __name__ == "__main__":
  unittest.main()
