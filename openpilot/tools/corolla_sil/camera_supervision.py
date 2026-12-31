"""PC-only fault injection through SubMaster.update_msgs and SelfdriveD.step.

Camera and model packets are synthetic, independent at 20 Hz. Tiny image markers
exercise the event interface only. No pixels pass through VIPC or a driving model.
Other services, CAN and the panda are assumed healthy. No IPC endpoints, actual
car, wall-clock scheduling or actuator response are exercised.

All reported times are 100 Hz ticks from the first scheduled fault packet.
The preceding packet arrived at -5. Fault intervals exclude their right endpoint.
"""
import argparse
import csv
from dataclasses import dataclass
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from opendbc.car.structs import car
from openpilot.cereal import messaging
from openpilot.cereal.services import SERVICE_LIST
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.hardware import PC
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.selfdrived import selfdrived
from openpilot.tools.corolla_sil.lane_intent import _interface
from openpilot.tools.corolla_sil.pcs_supervisor import SimSupervisor
from openpilot.tools.corolla_sil.sim import isolated_params
from openpilot.tools.corolla_sil.simulated_car import SimulatedCorolla

NARROW, WIDE, CABIN, MODEL = "narrowRoadCameraState", "wideRoadCameraState", "cabinCameraState", "modelV2"
SERVICES = (NARROW, WIDE, CABIN, MODEL)
RECOVERY = 200
ORIGIN = 2000  # positive clock even during ten seconds of frequency history


@dataclass(frozen=True)
class Case:
  fault: str
  service: str = NARROW
  ticks: int = 400
  wide_present: bool = True


CASES = (
  Case("normal"), Case("black"), Case("frozen"), Case("delayed"), Case("invalid"),
  Case("silent", ticks=40), Case("silent", ticks=50), Case("silent", ticks=340), Case("silent"),
  Case("10hz", ticks=900), Case("silent", WIDE), Case("silent", WIDE, wide_present=False),
  Case("silent", CABIN), Case("invalid", CABIN), Case("silent", MODEL),
  Case("drop_1pct", MODEL), Case("drop_1.01pct", MODEL),
)


def packets(case: Case, t: int) -> list:
  """Black and frozen have fresh timestamps and IDs. Delayed packets arrive regularly with 1.2 s old metadata."""
  if t % 5:
    return []
  result = []
  for service in SERVICES:
    fault = case.fault if 0 <= t < case.ticks and case.service == service else "normal"
    if fault == "silent" or (fault == "10hz" and t % 10 == 0):
      continue
    stamp = ORIGIN + t - (120 if fault == "delayed" else 0)
    msg = messaging.new_message(service, valid=fault != "invalid", logMonoTime=stamp * 10_000_000)
    packet = getattr(msg, service)
    packet.frameId = stamp // 5
    packet.timestampEof = msg.logMonoTime
    if service == MODEL:
      packet.frameDropPerc = {"drop_1pct": 1., "drop_1.01pct": 1.01}.get(fault, 0.)
    else:
      packet.timestampSof = packet.timestampEof - 10_000_000
      marker = (ORIGIN - 5) // 5 if fault == "frozen" else packet.frameId
      packet.image = bytes([16] * 4 + [128, 128]) if fault == "black" else bytes([40 + marker % 128, 80, 120, 160, 128, 128])
    result.append(msg.as_reader())
  return result


def _car(cruise: bool):
  cs = car.CarState.new_message(canValid=True, gearShifter="drive", vEgo=15.)
  cs.cruiseState.available = True
  cs.cruiseState.enabled = cruise
  return cs


def _trace(supervisor: SimSupervisor, case: Case) -> dict:
  sd = supervisor.sd
  sm = sd.sm
  # SimSupervisor normally skips initialization. Exercise the stream discovery
  # branch with an in-memory inventory and no real VisionIpcClient.
  sd.initialized = False
  streams = [VisionStreamType.VISION_STREAM_NARROW_ROAD]
  if case.wide_present:
    streams.append(VisionStreamType.VISION_STREAM_WIDE_ROAD)
  vipc = SimpleNamespace(available_streams=lambda *args, **kwargs: streams)
  other = set(sm.services) - set(SERVICES)

  def receive(t: int):
    sm.update_msgs((ORIGIN + t) / 100., packets(case, t))
    for s in other:
      sm.alive[s] = sm.freq_ok[s] = sm.valid[s] = True
    for s in sd.sensor_packets + sd.gps_packets:
      sm.recv_frame[s] = sm.frame

  row = {"simulation": sm.simulation, "service": case.service, "fault": case.fault, "fault_ticks": case.ticks,
         "wide_present": case.wide_present, "recovery_ticks": RECOVERY}
  first: dict[str, int] = {}
  changes = []
  previous = ""
  counts = dict.fromkeys(("fault_packets", "max_packet_age_ms", "event_ticks", "active_fault", "active_recovery"), 0)
  off, on = _car(False), _car(True)
  with patch.object(selfdrived, "VisionIpcClient", vipc), patch.object(sm, "update", lambda timeout: receive(tick)):
    # Prime the actual frequency trackers with 200 regular intervals before engagement.
    for t in range(-1010, -10, 5):
      receive(t)
    for tick in range(-10, case.ticks + RECOVERY):
      ss = supervisor.tick(off if tick == -10 else on)
      if tick < 0:
        if not ss.engageable or (tick > -10 and not ss.active):
          raise RuntimeError("Invalid engagement baseline")
        continue
      s = case.service
      if sm.updated[s]:
        counts["fault_packets"] += int(tick < case.ticks)
        age = ((ORIGIN + tick) * 10_000_000 - sm.logMonoTime[s]) // 1_000_000
        counts["max_packet_age_ms"] = max(counts["max_packet_age_ms"], age)
      events = "+".join(sd.events.get_event_name(n) for n in sd.events.names)
      if events != previous:
        changes.append(f"{tick}={events or 'clear'}")
        previous = events
      counts["active_fault" if tick < case.ticks else "active_recovery"] += int(ss.active)
      counts["event_ticks"] += int(bool(events))
      for field, condition in (("not_alive", not sm.alive[s]), ("bad_freq", not sm.freq_ok[s]), ("invalid", not sm.valid[s]),
                               ("no_entry", not ss.engageable), ("soft", ss.state == selfdrived.State.softDisabling),
                               ("inactive", not ss.active), ("clear", "no_entry" in first and ss.engageable)):
        if condition:
          first.setdefault(field, tick)
      if ss.active != ss.enabled or sd.mads.enabled or sd.rk.lagging:
        raise RuntimeError("Unexpected control mode or loop lag")
  return {**row, **counts, "events": "|".join(changes),
          **{"first_" + k: first.get(k) for k in ("not_alive", "bad_freq", "invalid", "no_entry", "soft", "inactive", "clear")},
          "end_active": ss.active, "end_engageable": ss.engageable}


def probe(case: Case, simulation: bool) -> dict:
  """Use one isolated supervisor per case. Hold the synthetic PCM cruise bit high after engagement."""
  if not PC or DT_CTRL != .01 or any(SERVICE_LIST[s].frequency != 20 for s in SERVICES):
    raise RuntimeError("Requires desktop and 20 Hz camera/model services with 100 Hz supervision")
  if case not in CASES:
    raise ValueError("Unknown camera supervision case")
  with (isolated_params(), patch.object(selfdrived, "SIMULATION", simulation), patch.object(selfdrived, "REPLAY", False),
        patch.object(selfdrived.cloudlog, "event", return_value=None)):
    # SubMaster consults the environment at construction, selfdrived at import.
    os.environ.pop("REPLAY", None)
    if simulation:
      os.environ["SIMULATION"] = "1"
    else:
      os.environ.pop("SIMULATION", None)
    ci = _interface(SimulatedCorolla(v0=15., acc_type=2))
    with SimSupervisor(ci.CP, ci.CP_SP) as supervisor:
      if supervisor.sd.sm.simulation != simulation or not ci.CP.pcmCruise:
        raise RuntimeError("Unexpected service or cruise configuration")
      return _trace(supervisor, case)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected .csv output")
  rows = [probe(case, simulation) for case in CASES for simulation in (False, True)]
  with args.csv.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  main()
