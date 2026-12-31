"""Desktop-only Corolla lane-change requests from virtual CAN. No actuation or path prediction."""
import math
import os
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from opendbc.car import DT_CTRL, gen_empty_fingerprint
from opendbc.car.can_definitions import CanData
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR, STEER_THRESHOLD, ToyotaFlags
from openpilot.cereal import log
from openpilot.common.hardware import PC
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeMode
from openpilot.tools.corolla_sil.simulated_car import SimulatedCorolla

NUDGE_FRAME = 10
CAN_PER_FRAME = 5


@dataclass(frozen=True)
class Intent:
  request_s: float | None  # first matching lane-change desire
  late_bsm_s: float | None  # first same-side blindspot indication strictly after request
  persisted: bool | None  # still requesting at late_bsm_s, None when no such indication
  overlap_frames: int  # 50 ms samples with simultaneous desire and indication after the request


def _interface(car: SimulatedCorolla) -> CarInterface:
  fp = gen_empty_fingerprint()
  for f in car.can_frames():
    fp[f.src][f.address] = len(f.dat)
  model = CAR.TOYOTA_COROLLA_TSS2
  cp = CarInterface.get_params(model, fp, [], False, False, docs=False)
  cp_sp = CarInterface.get_params_sp(cp, model, fp, [], False, False, docs=False)
  if cp.flags & ToyotaFlags.HYBRID or bool(cp.flags & ToyotaFlags.HAS_BSM) != car.has_bsm:
    raise RuntimeError("Unexpected Corolla fingerprint")
  return CarInterface(cp, cp_sp)


def _frames(car: SimulatedCorolla, blinker: int, torque: int, signal: str) -> list[CanData]:
  car.driver.blinker = blinker
  pack = car.packer.make_can_msg
  overrides = [CanData(*pack("STEER_TORQUE_SENSOR", 0, {"STEER_TORQUE_DRIVER": torque}))]
  if signal:
    overrides.append(CanData(*pack("BSM", 0, {signal: 1})))
  updates = {f.address: f for f in overrides}
  frames = [updates.get(f.address, f) if f.src == 0 else f for f in car.can_frames()]
  if car.packer.counters:
    raise RuntimeError("Cannot reuse CAN frames with rolling counters")
  return frames


def replay(speed_mps: float, direction: str, bsm: tuple[bool, ...], *, has_bsm: bool = True) -> Intent:
  """One 50 ms directional nudge at t=0.50 s. Sample 0 starts the blinker, sample 40 is t=2 s.

  Assume lateral assistance active, no edge blocking and lane_change_prob=1 throughout.
  Without BSM hardware the virtual car emits no BSM frames, regardless of the input.
  Use separate processes for concurrent trials because parameter paths are process-local.
  """
  if not PC:
    raise RuntimeError("Desktop simulation only")
  if DT_MDL != .05 or CAN_PER_FRAME * DT_CTRL != DT_MDL:
    raise RuntimeError("Expected a 20 Hz model and 100 Hz CAN")
  if direction not in ("left", "right") or not math.isfinite(speed_mps) or speed_mps < 0.:
    raise ValueError("Expected left/right and a finite nonnegative speed in m/s")
  if len(bsm) <= NUDGE_FRAME or not all(isinstance(v, bool | np.bool_) for v in (*bsm, has_bsm)):
    raise ValueError("Expected boolean BSM inputs through at least t=0.50 s")

  left = direction == "left"
  desired = log.Desire.laneChangeLeft if left else log.Desire.laneChangeRight
  signal = "L_ADJACENT" if left else "R_ADJACENT"
  nudge = (STEER_THRESHOLD + 1) * (1 if left else -1)
  request = late = persisted = None
  overlap = 0
  with TemporaryDirectory() as root, patch.dict(os.environ, PARAMS_ROOT=root, OPENPILOT_PREFIX="lane", LOG_ROOT=os.path.join(root, "logs")):
    car = SimulatedCorolla(v0=speed_mps, has_bsm=has_bsm)
    ci = _interface(car)
    helper = DesireHelper()
    if helper.alc.lane_change_set_timer != AutoLaneChangeMode.NUDGE:
      raise RuntimeError("Expected the default driver-confirmed mode")
    nanos = 1_000_000_000
    # At constant speed only blinker, torque and BSM vary. Reuse bytes, never parser state.
    bundles: dict[tuple[int, int, str], list[CanData]] = {}
    for i in range(-1, len(bsm)):  # one warm-up sample with blinkers off
      blinker = 0 if i < 0 else (1 if left else 2)
      torque = nudge if i == NUDGE_FRAME else 0
      indicated = has_bsm and i >= 0 and bsm[i]
      key = (blinker, torque, signal if indicated else "")
      if key not in bundles:
        bundles[key] = _frames(car, *key)
      for _ in range(CAN_PER_FRAME):
        nanos += round(DT_CTRL * 1e9)
        cs, _ = ci.update([(nanos, bundles[key])])
      if not cs.canValid or not math.isclose(cs.vEgoRaw, speed_mps, abs_tol=.002) or cs.steeringTorque != torque or cs.steeringPressed != bool(torque):
        raise RuntimeError("Unexpected virtual CAN state")
      if (cs.leftBlinker, cs.rightBlinker) != (blinker == 1, blinker == 2):
        raise RuntimeError("Unexpected turn signal")
      if (cs.leftBlindspot, cs.rightBlindspot) != (left and indicated, not left and indicated):
        raise RuntimeError("Unexpected blindspot signal")
      helper.update(cs, lateral_active=True, lane_change_prob=1.)
      active = helper.desire == desired
      if not active and helper.desire in (log.Desire.laneChangeLeft, log.Desire.laneChangeRight):
        raise RuntimeError("Unexpected lane-change direction")
      if request is None:
        if active:
          request = i / 20.
      elif cs.leftBlindspot or cs.rightBlindspot:
        if late is None:
          late, persisted = i / 20., active
        overlap += int(active)
  return Intent(request, late, persisted, overlap)
