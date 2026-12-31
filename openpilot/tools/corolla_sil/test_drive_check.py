"""
The drive checker must find each kind of interference in a log and stay quiet about a car that has none.

The logs come from the simulator: what the device would have recorded had it been in the simulated car, then tampered with the
way a module in the wiring could.
"""
import unittest
from collections import Counter

import numpy as np

from opendbc.can import CANPacker
from opendbc.car.can_definitions import CanData
from opendbc.safety.tests.libsafety import libsafety_py
from openpilot.cereal import messaging
from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase
from openpilot.tools.corolla_sil import drive_check as dc
from openpilot.tools.corolla_sil.scenarios import all_cases
from openpilot.tools.corolla_sil.sim import ClosedLoop

PACKER = CANPacker(dc.DBC)
START = int(1e9)
RED_LIGHT = "held at a red light for 40 s behind a car"
PCM_GIVES_UP = "lead brakes to a stop from 60 at 2.5 m/s^2, PCM locks out below 45"
PULL_AWAY = "pull away and cruise at 50"
ECUS = ("fwdCamera", "fwdRadar", "engine", "abs", "eps")


def frame(name: str, bus: int, values: dict | None = None) -> CanData:
  addr, dat, _ = PACKER.make_can_msg(name, bus, values or {})
  return CanData(addr, dat, bus)


def drive_log(name: str, tamper=None, gps=lambda v: v, **sim_kwargs) -> list:
  loop = ClosedLoop(next(c.scenario for c in all_cases() if c.scenario.name == name), **sim_kwargs)
  loop.can_log = []
  v_true = loop.run().cols["v_true"]

  cp = messaging.new_message("carParams")
  cp.logMonoTime = START
  cp.carParams = loop.CP
  cp.carParams.fingerprintSource = "fw"
  for fw, ecu in zip(cp.carParams.init("carFw", len(ECUS)), ECUS, strict=True):
    fw.ecu = ecu
  events = [cp.as_reader()]

  for i, (nanos, frames) in enumerate(loop.can_log):
    frames = tamper(i, frames) if tamper else frames
    can = messaging.new_message("can", len(frames), valid=True)
    can.logMonoTime = START + nanos
    for c, f in zip(can.can, frames, strict=True):
      c.address, c.dat, c.src = f.address, f.dat, f.src
    events.append(can.as_reader())
    if i % 50 == 0:
      ps = messaging.new_message("pandaStates", 1)
      ps.logMonoTime = START + nanos
      ps.pandaStates[0].safetyModel, ps.pandaStates[0].harnessStatus = "toyota", "normal"
      events.append(ps.as_reader())
    if i % 100 == 0:
      fix = messaging.new_message("gpsLocation")
      fix.logMonoTime = START + nanos
      fix.gpsLocation.speed, fix.gpsLocation.hasFix, fix.gpsLocation.speedAccuracy = float(gps(v_true[i])), True, 1.0
      events.append(fix.as_reader())
  return events


def check(name: str, **kwargs) -> dict[str, dc.Finding]:
  drive = dc.read_drive(drive_log(name, **kwargs))
  findings = dc.analyze(drive)
  assert "結論" in dc.report(drive, findings)
  return {f.title: f for f in findings}


def synthetic(seconds: float) -> dc.Drive:
  n = int(seconds * 100)
  return dc.Drive(duration=seconds, t=np.arange(n) / 100, v=np.zeros(n), cmd=np.zeros(n), enabled=np.ones(n, dtype=bool), available=np.ones(n, dtype=bool),
                  standstill=np.zeros(n, dtype=bool), brake=np.zeros(n, dtype=bool), gas=np.zeros(n, dtype=bool), acc_faulted=np.zeros(n, dtype=bool),
                  can_valid=np.ones(n, dtype=bool), cancel_req=np.zeros(n, dtype=bool))


class TestDriveCheck(OpenpilotTestCase):
  def test_car_without_interference(self):
    f = check(RED_LIGHT)
    for title in ("車型辨識", "線組與 panda", "車身側有沒有別的裝置在送指令", "ACC 類型與低速鎖定", "同型車沒有的訊息", "車速訊號與 GPS 是否一致",
                  "定速故障與 CAN 訊號", "ACC 有沒有自己解除", "跟到停與停住保持"):
      assert f[title].level == dc.OK, f"{title}: {f[title].detail}"
    assert "自動起步" in f["跟到停與停住保持"].detail
    assert dc.verdict(list(f.values())) in (dc.OK, dc.NOTE, dc.NODATA)

  # the camera reports a car without full speed range ACC, so a module is not rewriting that between the camera and the harness
  def test_camera_reports_no_full_speed_range(self):
    f = check(RED_LIGHT, acc_type=2)
    assert f["ACC 類型與低速鎖定"].level == dc.NOTE and "非全速域" in f["ACC 類型與低速鎖定"].detail
    assert dc.verdict(list(f.values())) in (dc.NOTE, dc.NODATA)

  # panda treats these four as a relay that failed to switch: it blocks openpilot and stops forwarding
  @parameterized.expand(["ACC_CONTROL", "STEERING_LKA", "STEERING_LTA", "LKAS_HUD"])
  def test_someone_else_sends_openpilots_messages(self, name: str):
    f = check(RED_LIGHT, tamper=lambda i, frames: frames + [frame(name, 0)] if i % 3 == 0 else frames)
    assert f["車身側有沒有別的裝置在送指令"].level == dc.FAIL and "繼電器故障" in f["車身側有沒有別的裝置在送指令"].detail

  # panda does not notice these, the car would get the camera's collision messages from two places
  @parameterized.expand(["PRE_COLLISION", "PCS_HUD"])
  def test_someone_else_sends_the_cameras_messages(self, name: str):
    f = check(RED_LIGHT, tamper=lambda i, frames: frames + [frame(name, 0)] if i % 3 == 0 else frames)
    assert f["車身側有沒有別的裝置在送指令"].level == dc.FAIL and "重複發送" in f["車身側有沒有別的裝置在送指令"].detail

  def test_message_no_other_corolla_has(self):
    def module_chatter(i, frames):
      return frames + [CanData(0x5A5, bytes(8), 2), CanData(0x5A6, bytes(8), 0)] if i % 10 == 0 else frames
    f = check(RED_LIGHT, tamper=module_chatter)
    assert f["同型車沒有的訊息"].level == dc.NOTE
    assert "鏡頭側：0x5A5" in f["同型車沒有的訊息"].detail and "車身側：0x5A6" in f["同型車沒有的訊息"].detail

  def test_camera_message_rewritten_without_fixing_the_checksum(self):
    def rewrite(i, frames):
      return [CanData(f.address, bytes([f.dat[0] ^ 0x10]) + f.dat[1:], f.src) if (f.address, f.src) == (dc.ACC_CONTROL, 2) else f for f in frames]
    f = check(RED_LIGHT, tamper=rewrite)
    assert f["ACC 類型與低速鎖定"].level == dc.FAIL and "檢查碼" in f["ACC 類型與低速鎖定"].detail

  def test_camera_messages_swallowed(self):
    f = check(RED_LIGHT, tamper=lambda i, frames: [f for f in frames if (f.address, f.src) != (dc.ACC_CONTROL, 2)])
    assert f["ACC 類型與低速鎖定"].level == dc.FAIL and "沒有送出" in f["ACC 類型與低速鎖定"].detail

  # the wheel speed on the bus reads higher than the car is going below 36 km/h, to keep an ACC that gives up at low speed alive
  def test_speed_on_the_bus_is_not_the_speed_of_the_car(self):
    f = check(RED_LIGHT, gps=lambda v: 0.6 * v if v < 10 else v)
    assert f["車速訊號與 GPS 是否一致"].level == dc.FAIL and "不一致" in f["車速訊號與 GPS 是否一致"].detail

  # the camera says full speed range, the PCM locks out anyway: openpilot calls that a cruise fault
  def test_pcm_locks_out_although_camera_says_full_speed_range(self):
    f = check(PULL_AWAY, low_speed_lockout=True)
    assert f["ACC 類型與低速鎖定"].level == dc.FAIL and "Cruise Fault" in f["ACC 類型與低速鎖定"].detail
    assert f["定速故障與 CAN 訊號"].level == dc.FAIL
    assert f["ACC 有沒有自己解除"].level == dc.NODATA      # it never engaged

  # the camera says no full speed range, so openpilot ignores the lockout flag and the PCM just lets go while braking for a car
  def test_pcm_gives_up_at_low_speed(self):
    f = check(PCM_GIVES_UP, low_speed_lockout=True, acc_type=2)
    assert f["ACC 有沒有自己解除"].level == dc.FAIL and "解除了 1 次" in f["ACC 有沒有自己解除"].detail

  def test_relay_fault_reported_by_panda(self):
    d = dc.Drive(panda_seen=True, faults=Counter({"relayMalfunction": 3}), harness=Counter({"normal": 3}))
    assert dc.check_panda(d).level == dc.FAIL
    assert dc.check_panda(dc.Drive(panda_seen=True, harness=Counter({"notConnected": 3}))).level == dc.FAIL
    assert dc.check_panda(dc.Drive(panda_seen=True, harness=Counter({"normal": 3}), rx_checks_invalid=4)).level == dc.WARN
    assert dc.check_panda(dc.Drive()).level == dc.NODATA

  def test_car_not_recognised(self):
    ok = dc.Drive(platform=dc.PLATFORM, op_long=True, fingerprint_source="fw", ecus=set(ECUS))
    assert dc.check_identity(ok).level == dc.OK
    assert dc.check_identity(dc.Drive(platform="MOCK")).level == dc.FAIL
    ok.ecus.remove("fwdCamera")
    assert dc.check_identity(ok).level == dc.WARN and "前鏡頭" in dc.check_identity(ok).detail
    ok.ecus.add("fwdCamera")
    ok.fingerprint_source = "fixed"
    assert dc.check_identity(ok).level == dc.NOTE
    ok.op_long = False
    assert dc.check_identity(ok).level == dc.WARN

  def test_stops(self):
    d = synthetic(60)
    d.v[:] = 10
    assert dc.check_stops(d).level == dc.NODATA           # never stopped

    d.v[1000:5000], d.standstill[1000:5000], d.cmd[1000:4950], d.cmd[4950:] = 0, True, -0.5, 0.8
    assert dc.check_stops(d).level == dc.OK and "保持 40 秒" in dc.check_stops(d).detail and "自動起步 1 次" in dc.check_stops(d).detail

    short = synthetic(60)
    short.standstill[1000:2000], short.cmd[:1950], short.cmd[1950:] = True, -0.5, 0.8
    assert dc.check_stops(short).level == dc.NOTE         # fine, but says nothing about a long wait

    d.cmd[:] = -0.5
    assert dc.check_stops(d).level == dc.FAIL and "卻動了" in dc.check_stops(d).detail

    d.enabled[3000:] = False
    assert dc.check_stops(d).level == dc.FAIL and "自己解除" in dc.check_stops(d).detail

    d.brake[2990:3010] = True
    assert dc.check_stops(d).level == dc.NOTE and "踩煞車 1 次" in dc.check_stops(d).detail

  def test_dropouts(self):
    d = synthetic(60)
    d.v[:] = 30
    assert dc.check_dropouts(d).level == dc.NOTE          # nothing wrong, but nothing below 50 km/h either
    d.v[3000:] = 8
    assert dc.check_dropouts(d).level == dc.OK

    d.enabled[4000:] = False
    assert dc.check_dropouts(d).level == dc.WARN and "29 km/h" in dc.check_dropouts(d).detail   # may have been the stalk
    d.cmd[3900:4000] = -2.0
    assert dc.check_dropouts(d).level == dc.FAIL and "煞車中" in dc.check_dropouts(d).detail      # nobody cancels while braking hard
    d.gas[3950:3960] = True
    assert dc.check_dropouts(d).level == dc.WARN          # unless they are overriding it
    d.gas[:], d.v[:] = False, 30
    assert dc.check_dropouts(d).level == dc.WARN          # at speed

    for asked in ("brake", "cancel_req"):
      e = synthetic(60)
      e.v[:], e.enabled[4000:] = 8, False
      getattr(e, asked)[3990:4000] = True
      assert dc.check_dropouts(e).level == dc.OK
    e = synthetic(60)
    e.v[:], e.enabled[4000:], e.available[4000:] = 8, False, False   # main switch off
    assert dc.check_dropouts(e).level == dc.OK

  # a car that brakes half or twice as hard as openpilot asks is not doing what openpilot asked
  @parameterized.expand([(1.0, dc.OK), (1.1, dc.OK), (0.4, dc.WARN), (2.0, dc.WARN)])
  def test_car_does_what_was_asked(self, gain: float, level: str):
    d = synthetic(120)
    braking = (np.arange(len(d.t)) // 500) % 2 == 0      # brake for 5 s at 0.5 m/s^2, then gain the speed back
    d.cmd[:] = np.where(braking, -0.5, 0.5)
    d.v = 8.0 + np.cumsum(d.cmd * gain) * 0.01
    f = dc.check_tracking(d)
    assert f.level == level, f.detail
    assert f"{gain:.2f} 倍" in f.detail


class TestPandaWithASecondSender(OpenpilotTestCase):
  """What panda itself does when something on the car side of the harness sends what openpilot sends."""

  def state(self, name: str | None, bus: int = 0) -> dict:
    safety = ClosedLoop(all_cases()[0].scenario).safety    # configured as on the device
    if name is not None:
      f = frame(name, bus)
      safety.safety_rx_hook(libsafety_py.make_CANPacket(f.address, f.src, f.dat))
    sent = [bool(safety.safety_tx_hook(libsafety_py.make_CANPacket(f.address, 0, f.dat))) for f in (frame("ACC_CONTROL", 0), frame("STEERING_LKA", 0))]
    return {"fault": bool(safety.get_relay_malfunction()), "openpilot_sends": all(sent),
            "aeb_to_car": safety.safety_fwd_hook(2, 0x283) == 0, "wheel_speeds_to_camera": safety.safety_fwd_hook(0, 0xAA) == 2,
            "camera_acc_to_car": safety.safety_fwd_hook(2, dc.ACC_CONTROL) == 0}

  def test_normal(self):
    # openpilot's ACC replaces the camera's, the factory collision messages still reach the car
    assert self.state(None) == {"fault": False, "openpilot_sends": True, "aeb_to_car": True, "wheel_speeds_to_camera": True, "camera_acc_to_car": False}
    assert self.state("ACC_CONTROL", bus=2) == self.state(None)    # the camera sending its own ACC is expected

  # panda concludes the harness relay did not switch: nothing from openpilot goes out and the camera is cut off from the car
  @parameterized.expand(["ACC_CONTROL", "STEERING_LKA", "STEERING_LTA", "LKAS_HUD"])
  def test_openpilots_messages_from_the_car_side(self, name: str):
    assert {frame(name, 0).address} <= set(dc.OPENPILOT_ONLY)
    assert self.state(name) == {"fault": True, "openpilot_sends": False, "aeb_to_car": False, "wheel_speeds_to_camera": False, "camera_acc_to_car": False}

  # panda does not notice a second source of the factory collision messages. The drive checker has to
  @parameterized.expand(["PRE_COLLISION", "PCS_HUD"])
  def test_cameras_messages_from_the_car_side(self, name: str):
    assert self.state(name) == self.state(None)


class TestStopEvidence(unittest.TestCase):
  def test_unknown_and_zero_are_not_braking_or_launch(self):
    d = synthetic(60)
    d.standstill[1000:5000] = True
    for cmd in (np.nan, 0.):
      d.cmd[5000] = cmd
      assert dc.check_stops(d).level == dc.WARN
    d.cmd[4980:5000] = 1.
    d.cmd[5000] = -1.
    assert dc.check_stops(d).level == dc.FAIL

  def test_cancel_event_is_not_brake_pedal(self):
    d = synthetic(60)
    d.standstill[1000:5000] = True
    d.enabled[5000:] = False
    d.cancel_req[4990] = True
    assert "取消請求" in dc.check_stops(d).detail
    assert "踩煞車" not in dc.check_stops(d).detail

  def test_tracking_skips_invalid_time_and_commands(self):
    d = synthetic(2)
    d.v = 10. - d.t
    d.cmd[:] = -1.
    assert len(dc.tracking_windows(d)) == 1
    for field, value in (("t", .1), ("cmd", np.nan), ("can_valid", False), ("cancel_req", True)):
      signal = getattr(d, field)
      original = signal[70]
      signal[70] = value
      assert not dc.tracking_windows(d)
      signal[70] = original
