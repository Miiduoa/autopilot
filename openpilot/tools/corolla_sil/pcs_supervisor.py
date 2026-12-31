"""Run selfdrived synchronously on virtual car data inside the caller's isolated_params().

Only carState and prior carControl are replayed. Other services are assumed healthy
with synthetic data, including a matching panda with controlsAllowed. No camera
initialization, transport delays, parameter polling thread or hardware are exercised.
"""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from openpilot.cereal import log, messaging
from openpilot.common.hardware import PC
from openpilot.common.version import build_metadata_from_dict
from openpilot.selfdrive.selfdrived import selfdrived


class SimSupervisor:
  def __init__(self, cp, cp_sp):
    self.cp, self.cp_sp = cp, cp_sp
    self.sent = {}
    self._stack = None

  def __enter__(self):
    if not PC:
      raise RuntimeError("Desktop simulation only")
    if self._stack is not None:
      raise RuntimeError("SimSupervisor already running")
    self.sent.clear()
    # Patch socket creation only during initialization. Keep the real SubMaster
    # for its service schemas and the real selfdrived event and state machinery.
    publisher = SimpleNamespace(send=self.sent.__setitem__)
    with (patch.object(messaging, "sub_sock", return_value=None),
          patch.object(messaging, "PubMaster", return_value=publisher),
          patch.object(selfdrived, "get_build_metadata", return_value=build_metadata_from_dict({}))):
      self.sd = selfdrived.SelfdriveD(self.cp, self.cp_sp)
    self.sd.initialized = True
    self.sd.startup_event = None
    sm = self.sd.sm
    self._empty_cc = sm.data["carControl"]
    for status in (sm.valid, sm.alive, sm.freq_ok):
      status.update(dict.fromkeys(sm.services, True))
    sm.data["deviceState"] = log.DeviceState.new_message(freeSpacePercent=80.)
    sm.data["extrinsicsCalibration"] = log.ExtrinsicsCalibration.new_message(calStatus="calibrated")
    sm.data["pandaStates"] = [log.PandaState.new_message(safetyModel=s.safetyModel, safetyParam=s.safetyParam,
                                                        alternativeExperience=self.cp.alternativeExperience, controlsAllowed=True)
                              for s in self.cp.safetyConfigs]
    with ExitStack() as stack:
      stack.enter_context(patch.object(sm, "update", self._advance))
      self._stack = stack.pop_all()
    return self

  def __exit__(self, *exc):
    stack, self._stack = self._stack, None
    assert stack is not None
    return stack.__exit__(*exc)

  def _advance(self, timeout):
    sm = self.sd.sm
    sm.frame += 1
    for service in self.sd.sensor_packets + self.sd.gps_packets:
      sm.recv_frame[service] = sm.frame

  def tick(self, cs, cc=None):
    """Advance one control frame. sent contains only messages emitted on this frame."""
    if self._stack is None:
      raise RuntimeError("Use SimSupervisor as a context manager")
    self.sd.sm.data["carControl"] = self._empty_cc if cc is None else cc
    self.sent.clear()
    # Scope the in-memory receive to step(), never the enclosing replay.
    with patch.object(messaging, "recv_one", lambda sock: SimpleNamespace(carState=cs)):
      self.sd.step()
    return self.sent["selfdriveState"].selfdriveState
