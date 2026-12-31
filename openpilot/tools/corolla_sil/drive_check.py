#!/usr/bin/env python3
"""
Does anything between the forward camera, the comma harness and the car get in openpilot's way on this Corolla?

Reads the rlogs of one drive and answers from what the car itself put on the CAN bus. It was written for a car with an added
full speed range ACC module of unknown design, but nothing in it is specific to one module.

  python -m openpilot.tools.corolla_sil.drive_check rlog.zst [more segments of the same drive ...]

What it can see depends on where such a module sits:
- between the camera and the harness: everything the module tells the car in the camera's name arrives on bus 2
- between the harness and the car: only its effects. Frames openpilot did not send, a car that does not do what it was asked,
  a wheel speed that disagrees with GPS.
It cannot see what happens to a frame after it left the harness towards the car.

The log is replayed through the real Toyota CarState, so "enabled", "standstill" and "cruise fault" mean what they mean on the
device. The report is in Traditional Chinese because that is what the owner of the car reads.
"""
import copy
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from opendbc.can import CANParser
from opendbc.car import Bus, gen_empty_fingerprint
from opendbc.car.can_definitions import CanData
from opendbc.car.car_helpers import FRAME_FINGERPRINT, interfaces
from opendbc.car.fingerprints import MIGRATION
from opendbc.car.toyota.toyotacan import toyota_checksum
from opendbc.car.toyota.values import CAR

DBC = "toyota_nodsu_pt_generated"
PLATFORM = str(CAR.TOYOTA_COROLLA_TSS2)
REFERENCE = Path(__file__).parent / "corolla_tss2_can_ids.json"

ACC_CONTROL = 0x343
PRE_COLLISION = 0x283
# Pair a new TX echo only with a recent camera sample. This log filter is not a vehicle timing specification.
AEB_MAX_AGE_NS = 50_000_000
CMD_MAX_AGE_NS = 100_000_000  # diagnostic limit for interpolating the ~33 Hz TX signal across CAN packets
# openpilot's own messages on this car. panda treats anyone else sending them on the car side as a harness relay that failed
# to switch (opendbc/safety/modes/toyota.h, check_relay)
OPENPILOT_ONLY = {0x191: "車道維持轉向 LTA", 0x2E4: "車道維持轉向 LKA", ACC_CONTROL: "ACC 加減速指令", 0x412: "車道維持儀表顯示"}
SETTLE = 2.0          # Log heuristic only. Actual relay checks depend on safety ticks and configuration.
CAMERA_BOOT = 20.0    # s. One real car's camera sent ACC_TYPE 1 for its first 8 s and 2 from then on
MIN_FRAMES = 5        # threshold for persistent IDs; rare relay/PCS addresses are still reported
LOW_SPEED = 50 / 3.6  # the factory non full speed range ACC of this car gave up below 25 km/h; this leaves a wide margin

OK, NOTE, WARN, FAIL, NODATA = "通過", "留意", "警告", "有問題", "沒有資料"
SEVERITY = {OK: 0, NODATA: 1, NOTE: 1, WARN: 2, FAIL: 3}


def worst(*levels: str) -> str:
  return max(levels, key=lambda level: SEVERITY[level])

# alerts that mean the car, the harness or the CAN bus did not behave
BAD_EVENTS = {
  "relayMalfunction": "線組繼電器故障", "accFaulted": "定速故障 (Cruise Fault)", "canError": "CAN 錯誤", "canBusMissing": "CAN 匯流排斷線",
  "controlsMismatch": "panda 與 openpilot 狀態不一致", "cruiseMismatch": "定速狀態不一致", "carUnrecognized": "車型無法辨識",
  "dashcamMode": "行車記錄器模式", "radarFault": "雷達故障", "vehicleSensorsInvalid": "車輛感測器無效", "resumeBlocked": "無法再起步",
  "steerUnavailable": "轉向無法使用", "startupNoCar": "車型不支援", "startupNoControl": "僅行車記錄", "speedTooLow": "車速過低",
  "belowEngageSpeed": "低於可接合車速", "resumeRequired": "需要手動再起步", "manualRestart": "需要手動再起步",
}


@dataclass
class Finding:
  level: str
  title: str
  detail: str = ""


@dataclass
class AebOverlap:
  """Only newly observed messages count. A held ACC command is not another transmission."""
  active: int = 0
  matched: int = 0
  positive: int = 0
  cancelled: int = 0
  invalid: int = 0
  stale: int = 0
  first: tuple[float, float] | None = None  # seconds from start, camera sample age in ms
  peak: float = 0.

  def observe(self, t: float, age_ns: int, accel: float, cancelled: bool):
    if not 0 <= age_ns <= AEB_MAX_AGE_NS:
      self.stale += 1
    elif cancelled:
      self.cancelled += 1
    else:
      self.matched += 1
      if accel > 0:
        self.positive += 1
        self.first = self.first or (t, age_ns / 1e6)
        self.peak = max(self.peak, accel)


@dataclass
class PcsCoverage:
  """Classify positive TX echoes by available camera evidence. No command generation.

  One inactive sample after an active one is recorded separately, never assumed to be
  a conflict. A missing/ambiguous packet cannot be used as evidence of deactivation.
  """
  last_ns: int | None = None
  last_active: bool = False
  awaiting_clear: bool = False
  positives: int = 0
  fresh_active: int = 0
  fresh_inactive: int = 0
  first_clear: int = 0
  uncertain_after_active: int = 0
  uncertain_other: int = 0
  ambiguous_batches: int = 0
  invalid_tx: int = 0

  def invalidate(self) -> None:
    self.last_ns = None

  def sample(self, nanos: int, active: bool) -> None:
    if active:
      self.awaiting_clear = True
    elif self.last_ns is not None and not self.last_active and 0 < nanos - self.last_ns <= AEB_MAX_AGE_NS:
      self.awaiting_clear = False
    self.last_ns = nanos
    self.last_active = active

  def observe_positive(self, nanos: int) -> None:
    self.positives += 1
    if self.last_ns is None or not 0 <= nanos - self.last_ns <= AEB_MAX_AGE_NS:
      if self.awaiting_clear:
        self.uncertain_after_active += 1
      else:
        self.uncertain_other += 1
    elif self.last_active:
      self.fresh_active += 1
    elif self.awaiting_clear:
      self.first_clear += 1
    else:
      self.fresh_inactive += 1


@dataclass
class Drive:
  """Everything the checks need from one drive."""
  duration: float = 0.0
  platform: str | None = None
  op_long: bool = False
  fingerprint_source: str = ""
  fuzzy: bool = False
  ecus: set[str] = field(default_factory=set)

  panda_seen: bool = False
  judged: float = 0.0                                             # s during which the relay was switched and settled
  harness: Counter = field(default_factory=Counter)
  faults: Counter = field(default_factory=Counter)
  rx_checks_invalid: int = 0
  tx_blocked: int = 0
  events: Counter = field(default_factory=Counter)

  ids: dict[int, Counter] = field(default_factory=lambda: {0: Counter(), 1: Counter(), 2: Counter()})  # frames received, by bus
  camera_acc_type: Counter = field(default_factory=Counter)       # what the camera side says about the car's ACC, once it has booted
  camera_acc_bad_checksum: int = 0
  openpilot_acc_type: Counter = field(default_factory=Counter)    # what openpilot then tells the car
  lockout: Counter = field(default_factory=Counter)               # PCM_CRUISE_2.LOW_SPEED_LOCKOUT
  aeb: AebOverlap = field(default_factory=AebOverlap)
  pcs_coverage: PcsCoverage = field(default_factory=PcsCoverage)

  # one row per CAN packet from the device, about 100 Hz
  t: np.ndarray = field(default_factory=lambda: np.zeros(0))
  v: np.ndarray = field(default_factory=lambda: np.zeros(0))
  enabled: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
  available: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
  standstill: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
  brake: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
  gas: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
  acc_faulted: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
  can_valid: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
  cmd: np.ndarray = field(default_factory=lambda: np.zeros(0))    # openpilot's ACCEL_CMD
  cancel_req: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
  gps: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # t, speed


class _Tap:
  """Decodes one message from one source and says when a new frame of it arrived."""
  def __init__(self, name: str, src: int):
    self.name, self.parser, self.seen = name, CANParser(DBC, [(name, 0)], src), 0
    self.signal = next(iter(self.parser.vl[name]))

  def update(self, can) -> dict | None:
    self.parser.update(can)
    seen = self.parser.ts_nanos[self.name][self.signal]
    fresh, self.seen = seen != self.seen and seen != 0, seen
    return self.parser.vl[self.name] if fresh else None


def _build_interface(fingerprint, car_fw):
  CarInterface = interfaces[PLATFORM]
  CP = CarInterface.get_params(PLATFORM, fingerprint, car_fw, False, False, docs=False)
  CP_SP = CarInterface.get_params_sp(CP, PLATFORM, fingerprint, car_fw, False, False, docs=False)
  return CarInterface(CP.copy(), copy.deepcopy(CP_SP))


def read_drive(msgs: Iterable) -> Drive:
  d = Drive()
  rows: list[tuple] = []
  gps: list[tuple] = []
  fingerprint = gen_empty_fingerprint()
  car_fw: list = []
  pending: list = []       # CAN packets held back until the log says which firmware the car has
  CI = None
  camera_acc = _Tap("ACC_CONTROL", 2)
  openpilot_acc = CANParser(DBC, [("ACC_CONTROL", 0)], 128)
  aeb_nanos = previous_nanos = None
  cmd, cmd_nanos = np.nan, None
  t0 = last_judged = None
  toyota_since = openpilot_since = last_openpilot_tx = None
  blocked_first = blocked_last = None
  active_events: set[str] = set()
  n_can = 0

  def replay(packet):
    nonlocal cmd, cmd_nanos, aeb_nanos, previous_nanos
    assert CI is not None and t0 is not None
    nanos, frames, valid = packet
    t = (nanos - t0) * 1e-9
    received = [f for f in frames if f.src < 128]
    CS, _ = CI.update([(nanos, received)])
    # Require a fresh, unambiguous PCS observation after a gap in CAN validity or a timestamp reversal.
    pcs = [f for f in received if f.src == 2 and f.address == PRE_COLLISION]
    cam_parser = CI.can_parsers[Bus.cam]
    ordered = previous_nanos is None or nanos > previous_nanos
    previous_nanos = nanos
    usable = ordered and valid and CS.canValid
    cancel_req = False  # record cancellation as an event, never a latched state
    if not usable or cmd_nanos is None or nanos - cmd_nanos > CMD_MAX_AGE_NS:
      cmd, cmd_nanos = np.nan, None
    bad_pcs = pcs and (len(pcs) != 1 or len(pcs[0].dat) != 7 or cam_parser.ts_nanos["PRE_COLLISION"]["FORCE"] != nanos)
    if len(pcs) > 1:
      d.pcs_coverage.ambiguous_batches += 1
    if not usable or bad_pcs:
      d.pcs_coverage.invalidate()
      if pcs or aeb_nanos is not None:
        d.aeb.invalid += 1
      aeb_nanos = None
    elif pcs:
      d.pcs_coverage.sample(nanos, bool(CS.stockAeb))
      aeb_nanos = nanos if CS.stockAeb else None
      d.aeb.active += int(CS.stockAeb)

    # A single log packet can contain more than one TX echo. Decode each one independently.
    for f in frames:
      if (f.src, f.address) != (128, ACC_CONTROL):
        continue
      if not usable or len(f.dat) != 8 or ACC_CONTROL not in openpilot_acc.update([(nanos, [f])]):
        d.pcs_coverage.invalid_tx += 1
        cmd, cmd_nanos = np.nan, None
        if aeb_nanos is not None:
          d.aeb.invalid += 1
        continue
      sent = openpilot_acc.vl["ACC_CONTROL"]
      accel, cancel = float(sent["ACCEL_CMD"]), bool(sent["CANCEL_REQ"])
      cancel_req |= cancel
      cmd, cmd_nanos = (np.nan, None) if cancel else (accel, nanos)
      if not cancel and accel > 0.:
        d.pcs_coverage.observe_positive(nanos)
      if aeb_nanos is not None:
        d.aeb.observe(t, nanos - aeb_nanos, accel, cancel)
      if t > CAMERA_BOOT:
        d.openpilot_acc_type[int(sent["ACC_TYPE"])] += 1
    cam = camera_acc.update([(nanos, frames)])
    if cam is not None and t > CAMERA_BOOT:
      d.camera_acc_type[int(cam["ACC_TYPE"])] += 1
    pt = CI.can_parsers[Bus.pt]
    if pt.ts_nanos["PCM_CRUISE_2"]["LOW_SPEED_LOCKOUT"]:
      d.lockout[int(pt.vl["PCM_CRUISE_2"]["LOW_SPEED_LOCKOUT"])] += 1
    rows.append((t, CS.vEgo, CS.cruiseState.enabled, CS.cruiseState.available, CS.standstill, CS.brakePressed, CS.gasPressed,
                 CS.accFaulted, usable, cmd, cancel_req))

  for msg in msgs:
    which = msg.which()
    if t0 is None and which == "can":
      t0 = msg.logMonoTime     # a segment can open with messages stamped long before its first CAN packet
    t = (msg.logMonoTime - t0) * 1e-9 if t0 is not None else 0.0

    if which == "can":
      n_can += 1
      frames = [CanData(c.address, c.dat, c.src) for c in msg.can]
      # the relay has switched once panda runs the Toyota safety model; without panda states, once openpilot is sending
      for f in frames:
        if f.src == 128 and f.address == ACC_CONTROL:
          openpilot_since = t if last_openpilot_tx is None or t - last_openpilot_tx > 0.5 else openpilot_since
          last_openpilot_tx = t
      since = toyota_since if d.panda_seen else (openpilot_since if last_openpilot_tx is not None and t - last_openpilot_tx < 0.5 else None)
      if since is not None and t - since > SETTLE:
        # Do not turn missing segments or timestamp reversals into time observed.
        if last_judged is not None and 0.0 < t - last_judged <= 0.5:
          d.judged += t - last_judged
        last_judged = t
        for f in frames:
          if f.src in d.ids:
            d.ids[f.src][f.address] += 1
            if f.src == 2 and f.address == ACC_CONTROL and (len(f.dat) != 8 or toyota_checksum(f.address, None, bytearray(f.dat)) != f.dat[-1]):
              d.camera_acc_bad_checksum += 1
      else:
        last_judged = None
      if n_can <= FRAME_FINGERPRINT:
        for f in frames:
          if f.src < 64:
            fingerprint[f.src][f.address] = len(f.dat)
      packet = (msg.logMonoTime, frames, msg.valid)
      if CI is None:
        pending.append(packet)
        if d.platform is None and len(pending) < 3000:
          continue
        CI = _build_interface(fingerprint, car_fw)
        for p in pending:
          replay(p)
        pending = []
      else:
        replay(packet)

    elif which == "carParams" and d.platform is None:
      cp = msg.carParams
      d.platform = MIGRATION.get(cp.carFingerprint, cp.carFingerprint)
      d.op_long = bool(cp.openpilotLongitudinalControl)
      d.fingerprint_source, d.fuzzy = str(cp.fingerprintSource), bool(cp.fuzzyFingerprint)
      car_fw = list(cp.carFw)
      d.ecus = {str(fw.ecu) for fw in car_fw}

    elif which == "pandaStates" and len(msg.pandaStates):
      ps = msg.pandaStates[0]
      d.panda_seen = True
      if str(ps.safetyModel) == "toyota":
        toyota_since = t if toyota_since is None else toyota_since
        d.rx_checks_invalid += bool(ps.safetyRxChecksInvalid)
      else:
        toyota_since = None
      d.harness[str(ps.harnessStatus)] += 1
      for fault in ps.faults:
        d.faults[str(fault)] += 1
      blocked_first = ps.safetyTxBlocked if blocked_first is None else blocked_first
      blocked_last = ps.safetyTxBlocked

    elif which == "onroadEvents":
      names = {str(e.name) for e in msg.onroadEvents}
      for name in names - active_events:
        d.events[name] += 1
      active_events = names

    elif which in ("gpsLocation", "gpsLocationExternal"):
      g = getattr(msg, which)
      if (g.hasFix or g.flags % 2 == 1) and g.speedAccuracy < 5.0 and t0 is not None:
        gps.append((t, g.speed))

  if CI is None and pending:
    CI = _build_interface(fingerprint, car_fw)
    for p in pending:
      replay(p)

  d.duration = rows[-1][0] if rows else 0.0
  d.tx_blocked = (blocked_last - blocked_first) if blocked_first is not None else 0
  if rows:
    a = np.array(rows, dtype=float)
    d.t, d.v, d.cmd = a[:, 0], a[:, 1], a[:, 9]
    d.enabled, d.available, d.standstill, d.brake, d.gas, d.acc_faulted, d.can_valid, d.cancel_req = (a[:, i] > 0.5 for i in (2, 3, 4, 5, 6, 7, 8, 10))
  d.gps = np.array(gps, dtype=float).reshape(-1, 2)
  return d


# ---------------------------------------------------------------------------------------------------------------------------

def _kph(v: float) -> str:
  return f"{max(v, 0.0) * 3.6:.0f} km/h"


def _ids(counter: Counter, addrs: Iterable[int], duration: float) -> str:
  return "、".join(f"0x{a:X}（每秒 {counter[a] / max(duration, 1.0):.1f} 個）" for a in sorted(addrs))


def check_identity(d: Drive) -> Finding:
  title = "車型辨識"
  if d.platform is None:
    return Finding(NODATA, title, "紀錄裡沒有車型資訊。")
  if d.platform != PLATFORM:
    return Finding(FAIL, title, f"openpilot 把這台車認成 {d.platform}，不是 Corolla TSS2。後面的檢查仍以 Corolla 的訊號解讀，僅供參考。")
  problems = []
  if not d.op_long:
    problems.append("縱向不是由 openpilot 控制，而是原廠 ACC（連同模組）。低速行為完全取決於模組")
  for ecu, name in (("fwdCamera", "前鏡頭"), ("fwdRadar", "前雷達"), ("engine", "引擎電腦"), ("abs", "煞車電腦"), ("eps", "轉向電腦")):
    if ecu not in d.ecus:
      problems.append(f"{name}沒有回應版本查詢")
  if problems:
    return Finding(WARN, title, "；".join(problems) + "。")
  if d.fingerprint_source != "fw" or d.fuzzy:
    how = "手動指定" if d.fingerprint_source == "fixed" else "模糊比對"
    return Finding(NOTE, title, f"辨識為 Corolla TSS2，但車型是靠{how}認出來的，代表這台車的電腦版本不在資料庫裡。" +
                                "真實紀錄的 166 台車裡有 16 台這樣，本身不是故障。")
  return Finding(OK, title, "辨識為 Corolla TSS2，縱向由 openpilot 控制，前鏡頭、前雷達、引擎、煞車、轉向電腦都有回應。")


def check_panda(d: Drive) -> Finding:
  title = "線組與 panda"
  if d.faults["relayMalfunction"] or d.events["relayMalfunction"]:
    return Finding(FAIL, title, "紀錄含線組繼電器故障。此設定下 panda 會阻擋主機指令與鏡頭、車身間的轉送。無法由此確認 PCS 到達車身或故障復原。")
  if not d.panda_seen:
    return Finding(NODATA, title, "紀錄裡沒有 panda 狀態。")
  if d.harness["notConnected"]:
    return Finding(FAIL, title, "panda 偵測不到線組。")
  problems = []
  if d.faults:
    problems.append("panda 回報故障：" + "、".join(sorted(d.faults)))
  if d.rx_checks_invalid:
    problems.append(f"panda 有 {d.rx_checks_invalid} 次收不到它必須持續收到的車輛訊息（或訊息無效），這段時間它不允許 openpilot 控制")
  if d.tx_blocked > 50:
    problems.append(f"openpilot 有 {d.tx_blocked} 個指令被 panda 擋下，正常的行程只會在解除的瞬間出現幾個")
  if problems:
    return Finding(WARN, title, "；".join(problems) + "。")
  return Finding(OK, title, f"panda 沒有回報故障，被擋下的指令 {d.tx_blocked} 個。")


def check_second_sender(d: Drive, ref: dict) -> Finding:
  title = "車身側有沒有別的裝置在送指令"
  car = d.ids[0]
  camera_only = set(map(int, ref["ids"]["2"])) - set(map(int, ref["ids"]["0"])) - set(OPENPILOT_ONLY)
  own = {a for a in OPENPILOT_ONLY if car[a]}
  camera = {a for a in camera_only if car[a]}
  if own or camera:
    # A single car-side frame may trigger a relay fault. Its address alone cannot
    # identify the sender or prove that the relay physically failed.
    persistent = any(car[a] >= MIN_FRAMES for a in own | camera)
    what = "、".join(f"0x{a:X}（{car[a]} 筆）" for a in sorted(own | camera))
    detail = f"車身側收到 {what}。"
    if own:
      detail += "在本模擬的 Toyota 縱向控制設定下，切換期後單筆特定位址就可能觸發繼電器故障，阻斷 PCS 轉送。"
    if camera:
      detail += "其中有參考車只在鏡頭側出現的位址，須排查重複發送。"
    return Finding(FAIL if persistent else WARN, title, detail + "無法單靠位址確認來源、實際轉送狀態或故障原因。")
  if d.judged < 5.0:
    return Finding(NODATA, title, "可檢查的連續 CAN 資料累計不到 5 秒。")
  return Finding(OK, title, f"篩選後的 {d.judged:.0f} 秒內，車身側未見參考設定中 openpilot 或前鏡頭專屬的位址。")


def check_acc_type(d: Drive) -> Finding:
  title = "ACC 類型與低速鎖定"
  cam = {k for k, n in d.camera_acc_type.items() if n >= MIN_FRAMES}
  lock = {k for k, n in d.lockout.items() if n >= MIN_FRAMES}
  if d.camera_acc_bad_checksum:
    return Finding(FAIL, title, f"鏡頭側的 ACC 訊息 (0x343) 有 {d.camera_acc_bad_checksum} 個檢查碼錯誤，無法確認原因或內容。")
  if not cam:
    if d.duration <= CAMERA_BOOT + 5.0:
      return Finding(NODATA, title, f"紀錄不到 {CAMERA_BOOT + 5:.0f} 秒，鏡頭開機的頭 {CAMERA_BOOT:.0f} 秒不列入判斷。")
    return Finding(FAIL, title, "鏡頭側沒有送出足夠可解碼的 ACC 訊息 (0x343)。無法區分接線、訊框遺失或其他原因。")
  if not lock:
    return Finding(NODATA, title, "紀錄裡沒有 PCM 的定速狀態訊息。")
  names = {1: "全速域", 2: "非全速域"}
  said = "、".join(f"{names.get(k, '未知')}（ACC_TYPE={k}）" for k in sorted(cam))
  sent = {k for k, n in d.openpilot_acc_type.items() if n >= MIN_FRAMES}
  detail = f"鏡頭側回報{said}，PCM 的低速鎖定旗標為 {sorted(lock)}。"
  if len(cam) > 1:
    return Finding(WARN, title, detail + "同一趟行程裡 ACC 類型變了，正常的車不會這樣。")
  if sent and sent != cam:
    return Finding(WARN, title, detail + f"openpilot 送給車子的卻是 {sorted(sent)}，兩者應該相同。")
  if cam == {1} and 2 in lock:
    return Finding(FAIL, title, detail + "鏡頭說是全速域，PCM 卻處於低速鎖定。openpilot 會把這當成定速故障 (Cruise Fault)，無法接合或立刻解除。")
  if cam == {1}:
    return Finding(OK, title, detail + "與全速域設定一致。無法判斷模組位置、是否改寫訊息或實際低速能力。")
  if cam == {2}:
    extra = "PCM 回報低速鎖定，openpilot 對這類車會忽略這個旗標；" if 2 in lock else ""
    return Finding(NOTE, title, detail + extra + "openpilot 看到的是非全速域車，它會把這個類型原樣送給車子。" +
                                 "無法判斷模組位置。低速行為還需另查既有的停車紀錄。")
  return Finding(NOTE, title, detail + "這個 ACC 類型在樣本中很少見，低速與停車的行為只能靠下面的實際行車結果判斷。")


def check_unknown_ids(d: Drive, ref: dict) -> Finding:
  title = "同型車沒有的訊息"
  if d.judged < 5.0:
    return Finding(NODATA, title, "紀錄裡 openpilot 接管線組的時間不到 5 秒。")
  where = {0: "車身側", 1: "第二組 CAN", 2: "鏡頭側"}
  parts = []
  for bus, name in where.items():
    known = set(map(int, ref["ids"][str(bus)]))
    extra = {a for a, n in d.ids[bus].items() if n >= MIN_FRAMES and a not in known}
    if bus == 0:
      extra -= set(OPENPILOT_ONLY) | set(map(int, ref["ids"]["2"]))   # reported by the check above
    diag = {a for a in extra if a >= 0x700}
    if extra - diag:
      parts.append(f"{name}：{_ids(d.ids[bus], extra - diag, d.judged)}")
    if diag:
      parts.append(f"{name}的診斷訊息（有裝置在查詢車上的電腦，例如插在 OBD 上的東西）：{_ids(d.ids[bus], diag, d.judged)}")
  if parts:
    return Finding(NOTE, title, f"以下訊息在 {ref['cars']} 台同型車的紀錄裡沒有出現過。可能來自加裝的模組，也可能只是台灣規格才有的配備："
                                + "；".join(parts) + "。")
  return Finding(OK, title, f"所有訊息都在 {ref['cars']} 台同型車的紀錄裡出現過，沒有看到模組自己發出的訊息。")


def check_speed(d: Drive) -> Finding:
  title = "車速訊號與 GPS 是否一致"
  if len(d.gps) < 10 or len(d.t) == 0:
    return Finding(NODATA, title, "紀錄裡的 GPS 定位不足 10 筆。")
  idx = np.clip(np.searchsorted(d.t, d.gps[:, 0]), 1, len(d.t) - 1)
  can, gps = d.v[idx], d.gps[:, 1]
  # a fix is a few tenths of a second old, so leave out hard braking and acceleration: at 2 m/s^2 the lag alone is 0.5 m/s
  steady = np.abs(d.v[idx] - d.v[np.clip(idx - 100, 0, None)]) < 2.0
  lines, worst = [], OK
  for lo, hi in ((0.0, 1.5), (1.5, 30 / 3.6), (30 / 3.6, LOW_SPEED), (LOW_SPEED, 100.0)):
    sel = steady & (gps >= lo) & (gps < hi)
    if sel.sum() < 5:
      continue
    diff = float(np.median(can[sel] - gps[sel]))
    limit = max(1.0, 0.06 * float(np.median(gps[sel])))
    bad = abs(diff) > limit
    worst = FAIL if bad else worst
    band = f"{lo * 3.6:.0f}–{hi * 3.6:.0f} km/h" if hi < 100 else f"{lo * 3.6:.0f} km/h 以上"
    lines.append(f"GPS {band}：車速訊號{'高' if diff >= 0 else '低'} {abs(diff) * 3.6:.1f} km/h（{int(sel.sum())} 筆）{' ← 不一致' if bad else ''}")
  if not lines:
    return Finding(NODATA, title, "沒有足夠的片段可以比較。")
  covered_low = bool((steady & (gps < 30 / 3.6)).sum() >= 5)
  detail = "；".join(lines) + "。"
  if worst == FAIL:
    return Finding(FAIL, title, detail + "車子回報的車速和實際不符。有些模組靠竄改車速讓 ACC 在低速不解除，openpilot 會拿這個錯的車速去算煞車距離。")
  if not covered_low:
    return Finding(NOTE, title, detail + "一致，但這份紀錄在 30 km/h 以下的定位不到 5 筆，而模組最可能動手腳的正是低速。")
  return Finding(OK, title, detail)


def check_faults(d: Drive) -> Finding:
  title = "定速故障與 CAN 訊號"
  if len(d.t) == 0:
    return Finding(NODATA, title, "紀錄裡沒有 CAN 資料。")
  problems, level = [], OK
  if d.acc_faulted.any():
    i = int(np.argmax(d.acc_faulted))
    problems.append(f"第 {d.t[i]:.0f} 秒起車子回報定速故障（當時 {_kph(d.v[i])}），共 {d.acc_faulted.mean() * d.duration:.0f} 秒")
    level = FAIL
  settled = d.t > d.t[0] + 3.0
  invalid = float((~d.can_valid[settled]).mean()) if settled.any() else 0.0
  if invalid > 0.01:
    problems.append(f"{invalid * 100:.1f}% 的時間有必要的車輛訊息沒收到")
    level = worst(level, WARN)
  bad = {k: n for k, n in d.events.items() if k in BAD_EVENTS}
  if bad:
    problems.append("出現過的警示：" + "、".join(f"{BAD_EVENTS[k]}（{n} 次）" for k, n in sorted(bad.items())))
    level = worst(level, WARN)
  if problems:
    return Finding(level, title, "；".join(problems) + "。")
  return Finding(OK, title, "沒有定速故障，必要的車輛訊息都持續收到，沒有相關警示。")


def _dropouts(d: Drive) -> list[tuple[float, float, bool, bool]]:
  """Times cruise went from on to off: (time, speed, somebody asked for it, openpilot was braking hard for something)."""
  out = []
  for i in np.where(d.enabled[:-1] & ~d.enabled[1:])[0]:
    asked = bool(d.brake[max(0, i - 50):i + 20].any() or d.cancel_req[max(0, i - 50):i + 2].any() or not d.available[min(i + 20, len(d.t) - 1)])
    braking = bool((d.cmd[max(0, i - 100):i + 1] < -1.0).any() and not d.gas[max(0, i - 300):i + 1].any())
    out.append((float(d.t[i]), float(d.v[i]), asked, braking))
  return out


def check_dropouts(d: Drive) -> Finding:
  title = "ACC 有沒有自己解除"
  if not d.enabled.any():
    return Finding(NODATA, title, "這份紀錄裡沒有接合過。")
  engaged = float(d.enabled.mean() * d.duration)
  lowest = float(d.v[d.enabled].min())
  own = [(t, v, braking) for t, v, asked, braking in _dropouts(d) if not asked]
  coverage = f"接合 {engaged:.0f} 秒，接合期間最低車速 {_kph(lowest)}。"
  if own:
    listing = "、".join(f"第 {t:.0f} 秒（{_kph(v)}{'，煞車中' if braking else ''}）" for t, v, braking in own[:8])
    detail = coverage + f"沒踩煞車、openpilot 也沒要求取消，定速卻解除了 {len(own)} 次：{listing}。"
    if any(braking and v < LOW_SPEED for _, v, braking in own):
      return Finding(FAIL, title, detail + "其中有在低速、openpilot 正在用力煞車時退出的。駕駛很少在這種時候自己取消，這是 PCM 在煞車途中放手的樣子。")
    # 24 of the 302 real segments with cruise on have such a drop-out, none while braking hard: drivers cancel with the stalk,
    # and the stalk is not on the bus
    return Finding(WARN, title, detail + "如果那幾次是你自己撥定速撥桿取消的就不算（真實紀錄裡接合過的 116 台車有 18 台出現過）；不是的話，就是 PCM 自己退出。")
  if lowest > LOW_SPEED:
    return Finding(NOTE, title, coverage + "沒有自己解除，但這份紀錄沒有涵蓋 50 km/h 以下，還不能說明低速的情況。")
  return Finding(OK, title, coverage + "每一次解除都是踩煞車或系統要求的。")


def _stops(d: Drive) -> list[tuple[float, float, str]]:
  """Stops that began with cruise on: (time, seconds held, how it ended)."""
  out, n = [], len(d.t)
  for i in np.where(~d.standstill[:-1] & d.standstill[1:] & d.enabled[1:])[0] + 1:
    j = i
    while j < n and d.standstill[j] and d.enabled[j]:
      j += 1
    if j >= n:
      end = "紀錄結束"
    elif not d.enabled[j]:
      end = "自己解除"
      if d.brake[max(i, j - 50):j + 20].any():
        end = "踩煞車"
      elif d.cancel_req[max(i, j - 50):j + 2].any():
        end = "取消請求"
    elif d.gas[max(i, j - 100):j + 1].any():
      end = "踩油門起步"
    elif not np.isfinite(d.cmd[j]):
      end = "起步指令資料不足"
    elif d.cmd[j] < 0.:
      end = "煞車指令還在卻動了"
    elif (d.cmd[max(i, j - 100):j + 1] > 0.05).any():
      end = "自動起步"
    else:
      end = "未見明確起步請求"
    out.append((float(d.t[i]), float(d.t[min(j, n - 1)] - d.t[i]), end))
  return out


def check_stops(d: Drive) -> Finding:
  title = "跟到停與停住保持"
  if not d.enabled.any():
    return Finding(NODATA, title, "這份紀錄裡沒有接合過。")
  stops = _stops(d)
  if not stops:
    return Finding(NODATA, title, "這份紀錄裡沒有在接合狀態下停到完全靜止。這是加裝模組的車最需要確認的一項。")
  longest = max(s[1] for s in stops)
  ends = Counter(s[2] for s in stops)
  summary = f"接合狀態下停住 {len(stops)} 次，最長保持 {longest:.0f} 秒；結束方式：" + "、".join(f"{k} {n} 次" for k, n in ends.most_common()) + "。"
  if ends["自己解除"]:
    t = next(s[0] for s in stops if s[2] == "自己解除")
    return Finding(FAIL, title, summary + f"第 {t:.0f} 秒起的那次，停住期間定速解除。無法由此判定煞車是否保持。")
  if ends["煞車指令還在卻動了"]:
    t = next(s[0] for s in stops if s[2] == "煞車指令還在卻動了")
    return Finding(FAIL, title, summary + f"第 {t:.0f} 秒起的那次，openpilot 還在要求煞住，車子卻動了。")
  if ends["起步指令資料不足"] or ends["未見明確起步請求"]:
    return Finding(WARN, title, summary + "有車速恢復但沒有足夠的加速請求紀錄，需核對模組與車端反應。")
  if longest < 30.0:
    return Finding(NOTE, title, summary + "都正常，但最長只停了不到 30 秒，還沒驗證長時間停等。")
  return Finding(OK, title, summary)


# How closely real cars follow a steady braking request, measured / requested, as the median over one car's windows:
#   all speeds     533 windows of 39 Corolla TSS2, 0.79 - 1.21
#   below 50 km/h  191 windows of 17 Corolla TSS2, 0.67 - 1.16
TRACKING_RANGE = (0.55, 1.45)


def tracking_windows(d: Drive, v_max: float = 100.0) -> list[float]:
  """Measured / requested deceleration over 1.5 s windows of steady braking with no pedal pressed."""
  ratios = []
  ok = d.enabled & d.can_valid & np.isfinite(d.cmd) & ~d.cancel_req & ~d.gas & ~d.brake & (d.v > 1.0) & (d.v < v_max)
  for i in range(0, len(d.t) - 150, 100):
    w = slice(i, i + 150)
    if not ok[w].all() or not 1.3 < d.t[i + 149] - d.t[i] < 1.7:
      continue
    dt = np.diff(d.t[w])
    if (dt > 0.).all() and dt.max() <= .1 and d.cmd[w].std() < 0.08 and d.cmd[w].mean() < -0.3:
      measured = (d.v[i + 149] - d.v[i + 50]) / (d.t[i + 149] - d.t[i + 50])
      ratios.append(float(measured / d.cmd[w].mean()))
  return ratios


def tracking_ratio(d: Drive, v_max: float = 100.0) -> tuple[float, int]:
  ratios = tracking_windows(d, v_max)
  return (float(np.median(ratios)), len(ratios)) if ratios else (float("nan"), 0)


def check_tracking(d: Drive) -> Finding:
  title = "車子有沒有照 openpilot 的煞車指令做"
  if not d.enabled.any():
    return Finding(NODATA, title, "這份紀錄裡沒有接合過。")
  ratio, n = tracking_ratio(d)
  low_ratio, low_n = tracking_ratio(d, LOW_SPEED)
  if n < 5:
    return Finding(NODATA, title, f"穩定煞車的片段只有 {n} 個，不足以判斷（至少要 5 個）。")
  lo, hi = TRACKING_RANGE
  detail = f"穩定煞車時，實際減速度是指令的 {ratio:.2f} 倍（{n} 個片段）"
  detail += f"，其中 50 km/h 以下 {low_ratio:.2f} 倍（{low_n} 個片段）。" if low_n >= 5 else "；50 km/h 以下的片段不足 5 個。"
  bad = not lo <= ratio <= hi or (low_n >= 5 and not lo <= low_ratio <= hi)
  if bad:
    return Finding(WARN, title, detail + f"同型車落在 {lo}–{hi} 倍之間。差這麼多，代表 openpilot 的指令在到達 PCM 之前可能被改過，或不是 PCM 在執行。")
  if low_n < 5:
    return Finding(NOTE, title, detail + f"在同型車的 {lo}–{hi} 倍範圍內，但低速的部分還沒有資料。")
  return Finding(OK, title, detail + f"在同型車的 {lo}–{hi} 倍範圍內。")


def check_aeb_overlap(d: Drive) -> Finding:
  title = "原廠 AEB 訊號與 ACC 加速請求"
  a = d.aeb
  detail = (f"鏡頭側 stockAeb 有效且為真 {a.active} 筆。只比對同一批或之後 {AEB_MAX_AGE_NS // 1_000_000} ms 內新送出的 ACC 訊框。" +
            f"排除取消 {a.cancelled} 筆、逾時 {a.stale} 筆、無效或時間異常 {a.invalid} 筆。")
  caution = "線組紀錄無法判斷加裝模組如何處理訊框、車輛採用哪個請求或實際煞車效果。請勿刻意觸發 AEB。"
  if a.first is not None:
    t, age_ms = a.first
    return Finding(FAIL, title, detail + f"有 {a.positive}/{a.matched} 筆正加速請求，最高 +{a.peak:.3f} m/s²。" +
                                f"首次在第 {t:.3f} 秒，距鏡頭訊號 {age_ms:.1f} ms。需查明請求重疊的原因。" + caution)
  if not a.matched:
    return Finding(NODATA, title, detail + "沒有可比對的重疊樣本。" + caution)
  return Finding(NOTE, title, detail + f"可比對的 {a.matched} 筆中未見正加速請求。" + caution)


def check_pcs_coverage(d: Drive) -> Finding:
  title = "正加速請求的 PCS 資料完整性"
  p = d.pcs_coverage
  detail = (f"有效且非取消的正加速請求 {p.positives} 筆。近 {AEB_MAX_AGE_NS // 1_000_000} ms 內可見 AEB 作用 {p.fresh_active} 筆、" +
            f"未作用 {p.fresh_inactive} 筆、解除待確認 {p.first_clear} 筆。缺少新鮮資料時，先前曾作用且尚未確認解除 " +
            f"{p.uncertain_after_active} 筆、其他 {p.uncertain_other} 筆。另有多筆 PCS 同批抵達 {p.ambiguous_batches} 批，" +
            f"排除無效 ACC 回送 {p.invalid_tx} 筆。")
  if p.uncertain_after_active or p.uncertain_other or p.ambiguous_batches:
    return Finding(WARN, title, detail + "有取樣空窗或時序不明，不能判定這些請求是否與 PCS 衝突。")
  if not p.positives:
    return Finding(NODATA, title, detail + "沒有正加速樣本可供評分。")
  level = NOTE if p.first_clear or p.invalid_tx or p.fresh_active else OK
  return Finding(level, title, detail + "此項只評估接收資料涵蓋，無法排除延遲或短暫漏訊。請另看 AEB 重疊結果。")


def analyze(d: Drive, ref: dict | None = None) -> list[Finding]:
  ref = ref or json.loads(REFERENCE.read_text())
  return [check_identity(d), check_panda(d), check_second_sender(d, ref), check_acc_type(d), check_unknown_ids(d, ref), check_speed(d),
          check_faults(d), check_dropouts(d), check_stops(d), check_tracking(d), check_aeb_overlap(d), check_pcs_coverage(d)]


def verdict(findings: list[Finding]) -> str:
  return worst(*(f.level for f in findings))


def report(d: Drive, findings: list[Finding]) -> str:
  worst = verdict(findings)
  missing = [f.title for f in findings if f.level == NODATA]
  lines = [f"行程長度 {d.duration / 60:.1f} 分鐘", ""]
  lines += [f"[{f.level}] {f.title}\n    {f.detail}" for f in findings]
  lines.append("")
  if worst == FAIL:
    lines.append("結論：有問題。在弄清楚之前不要接合 openpilot。")
  elif worst == WARN:
    lines.append("結論：有需要先弄清楚的警告。")
  elif missing:
    lines.append("結論：看得到的部分沒有發現干擾，但這份紀錄還不足以判斷：" + "、".join(missing) + "。")
  else:
    lines.append("結論：這份紀錄裡沒有發現干擾。" + ("標示「留意」的項目請看說明。" if worst == NOTE else ""))
  lines.append("這個工具只能看到線組上的訊息。訊息離開線組之後被改成什麼，它看不到；通過不代表模組沒有影響。")
  return "\n".join(lines)


def _segment_number(path: str) -> tuple:
  return tuple(int(x) if x.isdigit() else x for x in re.split(r"(\d+)", path))


def read_logs(paths: list[str]) -> Iterable:
  from openpilot.tools.lib.logreader import LogReader
  for path in sorted(paths, key=_segment_number):
    yield from LogReader(path, only_union_types=True, sort_by_time=True)


def main(argv: list[str]) -> int:
  if not argv:
    print(__doc__)
    return 2
  drive = read_drive(read_logs(argv))
  if len(drive.t) == 0:
    print("這些檔案裡沒有 CAN 資料。請用 rlog，不是 qlog。")
    return 2
  findings = analyze(drive)
  print(report(drive, findings))
  return 1 if verdict(findings) == FAIL else 0


if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
