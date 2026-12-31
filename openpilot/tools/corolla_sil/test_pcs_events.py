"""PC-only Toyota CAN -> selfdrived.step -> published alerts and engagement.

The PCM cruise bit is held high during PCS and pedal tests to isolate the
supervisor's response. No physical deceleration or ECU arbitration is modeled.
"""
import unittest

from opendbc.car import DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR, ToyotaFlags
from openpilot.cereal import log, messaging
from openpilot.common.hardware import PC
from openpilot.tools.corolla_sil.pcs_supervisor import SimSupervisor
from openpilot.tools.corolla_sil.sim import isolated_params
from openpilot.tools.corolla_sil.simulated_car import SimulatedCorolla

Event = log.OnroadEvent.EventName


@unittest.skipUnless(PC, "Desktop simulation only")
class TestPCSEvents(unittest.TestCase):
  def setUp(self):
    self.enterContext(isolated_params())
    self.car = SimulatedCorolla(v0=15., acc_type=2)
    fp = gen_empty_fingerprint()
    for f in self.car.can_frames():
      fp[f.src][f.address] = len(f.dat)
    model = CAR.TOYOTA_COROLLA_TSS2
    cp = CarInterface.get_params(model, fp, [], False, False, docs=False)
    cp_sp = CarInterface.get_params_sp(cp, model, fp, [], False, False, docs=False)
    self.assertFalse(cp.flags & ToyotaFlags.HYBRID)
    self.assertTrue(cp.openpilotLongitudinalControl and cp.pcmCruise)
    self.ci = CarInterface(cp, cp_sp)
    self.nanos = 1_000_000_000
    # The parser learns message frequencies after a second of CAN traffic.
    for _ in range(110):
      self.parse()

    self.supervisor = self.enterContext(SimSupervisor(cp, cp_sp))
    self.sd = self.supervisor.sd
    self.assertTrue(self.tick().engageable)

  def parse(self, pcs=False, drop_wheels=False):
    self.nanos += round(DT_CTRL * 1e9)
    frames = self.car.can_frames(stock_aeb=pcs)
    if drop_wheels:
      frames = [f for f in frames if f.address != 0xAA]  # WHEEL_SPEEDS
    cs, _ = self.ci.update([(self.nanos, frames)])
    return cs

  def tick(self, **kwargs):
    return self.supervisor.tick(self.parse(**kwargs))

  def event(self, name):
    events = {e.name.raw: e for e in self.supervisor.sent["onroadEvents"].onroadEvents}
    self.assertIn(name, events)
    return events[name]

  def engage(self):
    self.car.cruise_active = True
    state = self.tick()
    self.assertTrue(self.event(Event.pcmEnable).enable)
    self.assertTrue(state.enabled and state.active)

  def test_stock_aeb_prevents_entry(self):
    self.car.cruise_active = True
    state = self.tick(pcs=True)
    self.assertTrue(self.event(Event.pcmEnable).enable)
    self.assertTrue(self.event(Event.stockAeb).noEntry)
    self.assertFalse(state.engageable or state.enabled or state.active)

  def test_stock_aeb_alert_while_engaged(self):
    self.engage()
    first = self.tick(pcs=True)
    self.assertTrue(self.event(Event.stockAeb).noEntry)
    self.assertEqual(first.alertStatus, log.SelfdriveState.AlertStatus.critical)
    self.assertTrue(first.alertType.startswith("stockAeb/"))
    states = [first] + [self.tick(pcs=True) for _ in range(99)]
    self.assertFalse(any(s.engageable for s in states))
    # Report the behavior without requiring future versions to stay active.
    print(f"PCS with PCM cruise held high: {first.alertType}, enabled={sum(s.enabled for s in states)}/{len(states)},",
          f"active={sum(s.active for s in states)}/{len(states)}")

  def test_brake_pedal_disengages(self):
    self.engage()
    self.car.brake_pressed = True
    state = self.tick()
    self.assertTrue(self.sd.CS_prev.cruiseState.enabled and self.sd.CS_prev.brakePressed)
    self.assertTrue(self.event(Event.pedalPressed).userDisable)
    self.assertFalse(state.enabled or state.active)

  def test_invalid_can_disengages(self):
    self.engage()
    for _ in range(100):
      state = self.tick(drop_wheels=True)
      if not self.sd.CS_prev.canValid:
        break
    self.assertFalse(self.sd.CS_prev.canValid or self.sd.CS_prev.canTimeout)
    self.assertTrue(self.event(Event.canError).immediateDisable)
    self.assertFalse(state.enabled or state.active)

  def test_panda_rx_failure_disengages_with_valid_car_can(self):
    self.engage()
    self.sd.sm.data["pandaStates"][0].safetyRxChecksInvalid = True
    state = self.tick()
    self.assertTrue(self.sd.CS_prev.canValid)
    self.assertTrue(self.event(Event.controlsMismatch).immediateDisable)
    self.assertFalse(state.enabled or state.active)

  def test_replay_isolation_on_error(self):
    original_io = messaging.sub_sock, messaging.PubMaster, messaging.recv_one
    cs = self.parse()
    cc = structs.CarControl.new_message(enabled=True)
    with self.assertRaisesRegex(ValueError, "replay interrupted"):
      with SimSupervisor(self.sd.CP, self.sd.CP_SP) as other:
        other.tick(cs, cc)
        self.assertTrue(other.sd.sm["carControl"].enabled)
        self.assertFalse(self.sd.sm["carControl"].enabled)
        other.tick(cs, None)
        self.assertFalse(other.sd.sm["carControl"].enabled)
        raise ValueError("replay interrupted")
    self.assertEqual(original_io, (messaging.sub_sock, messaging.PubMaster, messaging.recv_one))
    with self.assertRaises(RuntimeError):
      other.tick(cs, cc)
    self.engage()
