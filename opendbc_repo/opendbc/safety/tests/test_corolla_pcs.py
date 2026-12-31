"""Off-car Corolla TSS2 PCS tests. Synthetic CAN cannot validate detection or physical brake priority."""
import unittest

from opendbc.can import CANParser
from opendbc.car import Bus, CanData, structs
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR, DBC as TOYOTA_DBC, ToyotaFlags
from opendbc.safety.tests import common
from opendbc.safety.tests.libsafety import libsafety_py

PLATFORM = CAR.TOYOTA_COROLLA_TSS2
PRE_COLLISION = 0x283
PRE_COLLISION_2 = 0x344
PCS_HUD = 0x411
ACC_CONTROL = 0x343


class TestCorollaPCS(common.SafetyTestBase):
  DBC = TOYOTA_DBC[PLATFORM][Bus.pt]

  def setUp(self):
    cp = CarInterface.get_non_essential_params(PLATFORM)
    cp_sp = CarInterface.get_non_essential_params_sp(cp, PLATFORM)
    self.assertTrue(cp.openpilotLongitudinalControl)
    self.assertFalse(cp.flags & (ToyotaFlags.HYBRID | ToyotaFlags.DISABLE_RADAR | ToyotaFlags.RADAR_ACC))
    cfg = cp.safetyConfigs[-1]
    self.SAFETY_MODEL = cfg.safetyModel.raw
    self.SAFETY_PARAM = cfg.safetyParam
    self._safety_param_sp = cp_sp.safetyParam
    super().setUp()
    self.assertEqual(self.safety.get_current_safety_mode(), cfg.safetyModel.raw)
    self.ci = CarInterface(cp, cp_sp)
    # CarState subscribes to most messages on first access.
    self.ci.CS.update(self.ci.can_parsers)
    self.now = 0

  def sample(self, active, force, fcw, *, bad_checksum=False, wrong_bus=False, missing=False, cruising=False):
    self.now += 10_000_000
    signals = {
      "WHEEL_SPEEDS": {f"WHEEL_SPEED_{wheel}": 36 for wheel in ("FL", "FR", "RL", "RR")},
      "PCM_CRUISE": {"CRUISE_ACTIVE": cruising, "GAS_RELEASED": 1, "CRUISE_STATE": 8 if cruising else 0},
      "PCM_CRUISE_2": {"MAIN_ON": 1, "SET_SPEED": 50},
      "ACC_CONTROL": {"ACC_TYPE": 1},
      "EPS_STATUS": {"LKA_STATE": 5},
    }
    frames = []
    for parser in self.ci.can_parsers.values():
      for addr, msg in parser.message_states.items():
        if addr not in (PRE_COLLISION, PCS_HUD):
          frames.append(CanData(*self.packer.make_can_msg(addr, parser.bus, signals.get(msg.name, {}))))

    bus = 0 if wrong_bus else 2
    addr, data, _ = self.packer.make_can_msg("PRE_COLLISION", bus, {"PRECOLLISION_ACTIVE": active, "FORCE": force})
    if bad_checksum:
      data = data[:-1] + bytes([data[-1] ^ 1])
    if not missing:
      frames.append(CanData(addr, data, bus))
    frames.append(CanData(*self.packer.make_can_msg("PCS_HUD", bus, {"FCW": fcw})))
    self.safety.set_timer(self.now // 1000)
    for frame in frames:
      self.assertTrue(self._rx(libsafety_py.make_CANPacket(frame.address, frame.src, frame.dat)))
    state, _ = self.ci.update([(self.now, frames)])
    if not missing:
      self.assertTrue(state.canValid)
    return state

  def test_warning_precharge_braking_and_release(self):
    # The active bit can precede negative force. FCW is an independent warning.
    for active, force, fcw, aeb in (
      (False, 0, True, False), (True, 0, True, False), (True, -2, False, True),
      (True, -2000, True, True), (False, -2, False, False), (True, 2, False, False),
    ):
      with self.subTest(active=active, force=force, fcw=fcw):
        state = self.sample(active, force, fcw)
        self.assertEqual(state.stockAeb, aeb)
        self.assertEqual(state.stockFcw, fcw)

  def test_bad_checksum_or_wrong_bus_cannot_set_or_clear_braking(self):
    for braking in (False, True):
      force = -2000 if braking else 0
      self.assertEqual(self.sample(braking, force, braking).stockAeb, braking)
      opposite_force = 0 if braking else -2000
      state = self.sample(not braking, opposite_force, not braking, wrong_bus=True)
      self.assertEqual(state.stockAeb, braking)
      self.assertEqual(state.stockFcw, braking)
      state = self.sample(not braking, opposite_force, not braking, bad_checksum=True)
      self.assertEqual(state.stockAeb, braking)
      self.assertEqual(state.stockFcw, not braking)  # valid camera HUD, corrupt PRE_COLLISION

  def test_dropped_pcs_invalidates_can_after_rate_learning(self):
    for _ in range(110):  # learn synthetic 100 Hz traffic for >1 s
      self.sample(True, -2000, True)
    for _ in range(19):
      self.sample(False, 0, False, missing=True)
    self.assertFalse(self.sample(False, 0, False, missing=True).canValid)
    self.assertFalse(self.sample(False, 0, False).stockAeb)

  def test_camera_pcs_forwarded_but_host_braking_on_pcs_blocked(self):
    for enabled in (False, True):
      self.safety.set_controls_allowed(enabled)
      for addr in (PRE_COLLISION, PRE_COLLISION_2, PCS_HUD):
        self.assertEqual(self.safety.safety_fwd_hook(2, addr), 0)
      self.assertEqual(self.safety.safety_fwd_hook(2, ACC_CONTROL), -1)
      self.assertTrue(self._tx(self.packer.make_can_msg_safety("PRE_COLLISION", 0, {})))
      for values in ({"PRECOLLISION_ACTIVE": 1}, {"FORCE": -2}, {"PRECOLLISION_ACTIVE": 1, "FORCE": -2000}):
        self.assertFalse(self._tx(self.packer.make_can_msg_safety("PRE_COLLISION", 0, values)))

  def _check_relay(self, fault):
    self.assertEqual(self.safety.get_relay_malfunction(), fault)
    for addr in (PRE_COLLISION, PRE_COLLISION_2, PCS_HUD):
      self.assertEqual(self.safety.safety_fwd_hook(2, addr), -1 if fault else 0, hex(addr))
    self.assertEqual(self.safety.safety_fwd_hook(0, 0xAA), -1 if fault else 2)  # wheel speeds to camera
    self.assertEqual(self.safety.safety_fwd_hook(2, ACC_CONTROL), -1)  # always replaced in this configuration
    cancel = self.packer.make_can_msg_safety("ACC_CONTROL", 0, {"CANCEL_REQ": 1})
    self.assertEqual(bool(self._tx(cancel)), not fault)

  def _tick_with_camera_pcs(self, cruising=False):
    for _ in range(100):  # sample() advances the simulated clock by 10 ms
      self.assertTrue(self.sample(True, -2000, True, cruising=cruising).stockAeb)
    self.safety.safety_tick()
    self.assertTrue(self.safety.safety_config_valid())

  def test_car_side_acc_relay_transition(self):
    for acc_type in (1, 2):
      with self.subTest(acc_type=acc_type):
        # init_tests() normally skips the relay transition. Start at the actual mode boundary.
        self._reset_safety_hooks()
        for ticks in range(3):
          if ticks:
            self._tick_with_camera_pcs()
          self._check_relay(False)  # previous frames do not trigger a fault retroactively
          self.assertTrue(self._rx(self.packer.make_can_msg_safety("ACC_CONTROL", 0, {"ACC_TYPE": acc_type})))
          self._check_relay(ticks == 2)

  def test_relay_fault_survives_clean_traffic_and_cruise_cycle(self):
    self._check_relay(False)
    self.assertTrue(self._rx(self.packer.make_can_msg_safety("ACC_CONTROL", 0, {"ACC_TYPE": 1})))
    self._check_relay(True)
    for cruising in (False, True, False):
      self._tick_with_camera_pcs(cruising)
      self._check_relay(True)  # valid stockAeb reception does not imply forwarding

    # Only the software model is reinitialized here. No assertion about physical relay recovery.
    self._reset_safety_hooks()
    self._check_relay(False)
    for _ in range(2):
      self._tick_with_camera_pcs()
      self._check_relay(False)
    self.assertFalse(self.safety.get_controls_allowed())
    self.assertTrue(self._rx(self.packer.make_can_msg_safety("ACC_CONTROL", 0, {"ACC_TYPE": 1})))
    self._check_relay(True)

  def test_car_side_pcs_does_not_trigger_acc_relay_check(self):
    for addr in (PRE_COLLISION, PRE_COLLISION_2, PCS_HUD):
      with self.subTest(addr=hex(addr)):
        self.assertTrue(self._rx(self.packer.make_can_msg_safety(addr, 0, {})))
        self._check_relay(False)

  def test_controller_leaves_pcs_frames_to_camera(self):
    for enabled in (False, True):
      control = structs.CarControl(enabled=enabled, longActive=enabled)
      control.hudControl.visualAlert = structs.CarControl.HUDControl.VisualAlert.fcw
      seen = set()
      for _ in range(101):  # cover the 1 Hz HUD interval
        self.assertTrue(self.sample(True, -2000, True, cruising=enabled).stockAeb)
        _, sends = self.ci.apply(control.as_reader(), structs.CarControlSP(), self.now)
        seen.update(addr for addr, _, _ in sends)
      self.assertIn(ACC_CONTROL, seen)
      self.assertTrue(seen.isdisjoint({PRE_COLLISION, PRE_COLLISION_2, PCS_HUD}))

  def probe_acc_during_stock_aeb(self):
    """Opt-in diagnostic via python -m unittest <module>.TestCorollaPCS.probe_acc_during_stock_aeb.

    Feed a conflicting request directly to the controller. Report the observations without
    assuming the planner would ask for this or the PCM would honor the ACC command.
    """
    assert self.DBC is not None
    rx = CANParser(self.DBC, [("ACC_CONTROL", 33)], 0)
    control = structs.CarControl(enabled=True, longActive=True)
    control.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
    control.actuators.accel = 1.0
    self.sample(False, 0, False)
    self.sample(False, 0, False, cruising=True)
    self.assertTrue(self.safety.get_controls_allowed())
    observations = 0
    for _ in range(7):
      state = self.sample(True, -2000, True, cruising=True)
      self.assertTrue(state.stockAeb)
      _, sends = self.ci.apply(control.as_reader(), structs.CarControlSP(), self.now)
      updated = rx.update([(self.now, sends)])
      for addr, data, bus in sends:
        if addr == ACC_CONTROL:
          self.assertIn(addr, updated)
          allowed = self._tx(libsafety_py.make_CANPacket(addr, bus, data))
          observations += 1
          print(f"t={self.now / 1e9:.2f}s stockAeb={state.stockAeb} ACCEL_CMD={rx.vl['ACC_CONTROL']['ACCEL_CMD']:.3f} m/s² safety_tx={allowed}")
    self.assertGreater(observations, 0)


if __name__ == "__main__":
  unittest.main()
