"""PC-only sensitivity test of Toyota PCS timing, alerts and fresh ACC requests.

Run SelfdriveD.step on virtual inputs, then replay the CAN trace through the
offline log checker. No camera model, driver monitoring, IPC scheduling, PCM
arbitration, PCS braking or module firmware.
A positive request does not imply that a real car would accelerate.
"""
import csv
import sys
from dataclasses import asdict, dataclass

import numpy as np

from opendbc.car import DT_CTRL
from opendbc.car.can_definitions import CanData
from openpilot.cereal import messaging
from openpilot.selfdrive.selfdrived.events import ET
from openpilot.tools.corolla_sil.drive_check import PRE_COLLISION, PcsCoverage, read_drive
from openpilot.tools.corolla_sil.pcs_supervisor import SimSupervisor
from openpilot.tools.corolla_sil.sim import ClosedLoop, Result, Scenario, isolated_params

START, END = 300, 400  # 100 Hz desktop ticks. These are stimulus times, not inferred from CarState.


@dataclass(frozen=True)
class Case:
  name: str
  active: bool = True
  period: int = 1
  delay: int = 0
  loss: tuple[int, int] | None = None
  corrupt: tuple[int, int] | None = None
  false_clear: int | None = None
  hud: bool = True
  prealert: bool = False
  pulse: bool = False
  clear_in_batch: bool = False

  def source(self, tick: int) -> bool:
    return self.active and START <= tick < (START + 1 if self.pulse else END)

  def delivered(self, tick: int) -> bool:
    return tick % self.period == 0 and (self.loss is None or not self.loss[0] <= tick < self.loss[1])


CASES = (
  Case("clear", active=False),
  Case("clear_gap", active=False, loss=(300, 309)),
  Case("reference_no_hud", hud=False),
  Case("reference"),
  Case("prealert", prealert=True),
  Case("period_30ms", period=3),
  Case("period_100ms", period=10),
  Case("delay_120ms", delay=12),
  Case("loss_at_start", loss=(300, 309)),
  Case("loss_at_end", loss=(400, 409)),
  Case("loss_during", loss=(340, 348)),
  Case("corrupt_during", corrupt=(340, 348)),
  Case("false_clear", false_clear=360),
  Case("timeout_during", loss=(340, 375)),
  Case("hidden_pulse", pulse=True, loss=(300, 301)),
  Case("same_batch_pulse", pulse=True, clear_in_batch=True),
)


class EventLoop(ClosedLoop):
  def __init__(self, case: Case, acc_type: int):
    super().__init__(Scenario(case.name, 5.5, v0=10., set_speed_kph=60.), acc_type=acc_type)
    self.case = case
    self.supervisor = SimSupervisor(self.CP, self.CP_SP)
    self.prev_cc = None
    self.visual = None
    self.can_log = []

  def _frames(self, t: float) -> list[CanData]:
    tick = self.car.frame
    case = self.case
    source_tick = tick - case.delay
    signal = case.source(source_tick) and tick != case.false_clear
    early = case.prealert and START - 50 <= source_tick < START
    frames = [f for f in self.car.can_frames() if f.address != PRE_COLLISION or f.src != 2]
    if not case.delivered(tick):
      return frames
    values = {"PRECOLLISION_ACTIVE": signal or early, "FORCE": -2000 if signal else 0, "STATE": 3 if signal else 0}
    frame = CanData(*self.car.packer.make_can_msg("PRE_COLLISION", 2, values))
    if case.corrupt and case.corrupt[0] <= tick < case.corrupt[1]:
      frame = frame._replace(dat=frame.dat[:-1] + bytes([frame.dat[-1] ^ 1]))
    frames.append(frame)
    if case.clear_in_batch and signal:
      frames.append(CanData(*self.car.packer.make_can_msg("PRE_COLLISION", 2, {})))
    return frames

  def _engaged(self, cs) -> bool:
    state = self.supervisor.tick(cs, self.prev_cc)
    if self.supervisor.sd.events.contains(ET.OVERRIDE_LONGITUDINAL):
      raise RuntimeError("Unexpected longitudinal override")
    self.visual = state.alertHudVisual
    return bool(state.enabled)

  def _set_alerts(self, cs, cc) -> None:
    cc.cruiseControl.cancel = cs.cruiseState.enabled and (not cc.enabled or not self.CP.pcmCruise)
    if self.case.hud:
      cc.hudControl.visualAlert = self.visual
    self.prev_cc = cc.as_reader()


def as_log(trace):
  """CAN packets for an independent second decode. Preserve batches and TX echoes."""
  for nanos, frames in trace:
    packet = messaging.new_message("can", len(frames), valid=True)
    packet.logMonoTime = nanos + 1_000_000_000
    for dest, frame in zip(packet.can, frames, strict=True):
      dest.address, dest.dat, dest.src = frame
    yield packet.as_reader()


def run_case(case: Case, acc_type: int) -> tuple[Result, list]:
  with isolated_params():
    loop = EventLoop(case, acc_type)
    with loop.supervisor:
      r = loop.run()
  if r.blocked_tx or r.safety_invalid or not np.all(r.cols["enabled"][START-50:START]) or loop.can_log is None:
    raise RuntimeError(f"Invalid simulation: {r.summary()}")
  if len(loop.can_log) != len(r.t) or not np.allclose(r.t, np.arange(len(r.t)) * .01, rtol=0., atol=1e-9):
    raise RuntimeError("Expected one source packet per 10 ms simulation tick")
  return r, loop.can_log


@dataclass(frozen=True)
class Score:
  case: str
  acc_type: int
  source_ticks: int
  missed_ticks: int
  lingering_ticks: int
  invalid_ticks: int
  first_disabled_ms: int | None
  enabled_end: bool
  cancel_tx: int
  tx_during: int
  positive_during: int
  positive_without_flag: int
  positive_with_lingering_flag: int
  positive_with_cut_in: int
  positive_no_brake_permit: int
  positive_after: int
  log_positive: int
  log_active: int
  log_unknown_after_active: int
  log_unknown_other: int
  log_pending_clear: int
  log_ambiguous_batches: int
  peak_during: float | None


def score(case: Case, acc_type: int, r: Result, log: PcsCoverage) -> Score:
  c = r.cols
  t = np.arange(len(r.t))
  period = t >= START
  truth = np.array([case.source(i) for i in range(len(t))])
  flag = c["stock_aeb"] > 0.
  enabled = c["enabled"] > 0.
  valid = c["can_valid"] > 0.
  disabled = np.flatnonzero(period & ~enabled)
  cancelled = c["cancel_req"] > 0.
  fresh = (c["acc_sent"] > 0.) & ~cancelled
  positive = fresh & (c["pcm_cmd"] > 0.)
  during = positive & truth
  if int((positive & valid).sum()) != log.positives:
    raise RuntimeError("ACC TX echoes disagree with independent replay")
  if log.positives != log.fresh_active + log.fresh_inactive + log.first_clear + log.uncertain_after_active + log.uncertain_other:
    raise RuntimeError("PCS coverage categories disagree with positive TX count")
  return Score(
    case=case.name, acc_type=acc_type, source_ticks=int(truth.sum()),
    missed_ticks=int((truth & ~flag).sum()), lingering_ticks=int((~truth & flag & period).sum()),
    invalid_ticks=int((period & ~valid).sum()),
    first_disabled_ms=round((int(disabled[0]) - START) * DT_CTRL * 1000) if len(disabled) else None,
    enabled_end=bool(enabled[-1]), cancel_tx=int((cancelled & period).sum()),
    tx_during=int((fresh & truth).sum()), positive_during=int(during.sum()), positive_without_flag=int((during & ~flag).sum()),
    positive_with_lingering_flag=int((positive & ~truth & flag & period).sum()),
    positive_with_cut_in=int((during & (c["acc_cut_in"] > 0.)).sum()),
    positive_no_brake_permit=int((during & (c["permit_braking"] == 0.)).sum()),
    positive_after=int((positive & (t >= END)).sum()), log_positive=log.positives, log_active=log.fresh_active,
    log_unknown_after_active=log.uncertain_after_active, log_unknown_other=log.uncertain_other,
    log_pending_clear=log.first_clear, log_ambiguous_batches=log.ambiguous_batches,
    peak_during=round(float(c["pcm_cmd"][during].max()), 3) if during.any() else None,
  )


def main() -> None:
  writer = csv.DictWriter(sys.stdout, fieldnames=list(Score.__annotations__), lineterminator="\n")
  writer.writeheader()
  for case in CASES:
    for acc_type in (1, 2):
      result, trace = run_case(case, acc_type)
      with isolated_params():
        drive = read_drive(as_log(trace))
      if drive.aeb.positive != drive.pcs_coverage.fresh_active:
        raise RuntimeError("Inconsistent fresh AEB observations")
      writer.writerow(asdict(score(case, acc_type, result, drive.pcs_coverage)))
      sys.stdout.flush()


if __name__ == "__main__":
  main()
