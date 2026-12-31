"""Desktop stop-and-go counterexamples. No hardware, vehicle services or model inference."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.selfdrived.events import ET
from openpilot.tools.corolla_sil import moving_trace, pcs_supervisor, plant, sim

START = 1000
END = 2200
PLANTS = {"nominal": plant.NOMINAL, "slow": plant.PESSIMISTIC}


@dataclass(frozen=True)
class Trial:
  name: str
  distance: int = 0
  dropout: str = ""
  ticks: int = 0
  signal: str = ""
  when: str = ""

  def __post_init__(self):
    if (type(self.distance) is not int or self.distance not in (0, 1, 8) or self.dropout not in ("", "vision", "radar", "both") or
        type(self.ticks) is not int or not 0 <= self.ticks <= END-START or self.ticks % 5 or
        bool(self.ticks) != bool(self.dropout) or self.signal not in ("", "flag", "off") or
        self.when not in ("", "approach", "parked", "restart") or bool(self.when) != bool(self.signal) or
        (self.signal and self.dropout) or (self.when == "restart" and self.distance != 8)):
      raise ValueError("Invalid scripted scenario")

  def scenario(self):
    # At 10 seconds either stay at rest or advance with a triangular speed profile.
    shape = ([0., 1., 4., 10., 12., 14.], [5., 5., 0., 0., self.distance/2, 0.])
    return sim.Scenario(self.name, END/100., v0=5., set_speed_kph=30., targets=[sim.Target(x0=11., speed=shape)])


class Loop(sim.ClosedLoop):
  def __init__(self, trial, acc_type, vehicle):
    super().__init__(trial.scenario(), plant=PLANTS[vehicle], acc_type=acc_type)
    self.test = trial
    self.monitor = pcs_supervisor.SimSupervisor(self.CP, self.CP_SP)
    self.control = None
    self.when = None
    self.status = []

  def _frames(self, t):
    i = self.car.frame
    if self.test.signal and self.when is None:
      speed = self.car.plant.v
      if ((self.test.when == "approach" and i > 100 and speed < 2.) or
          (self.test.when == "parked" and i == START) or
          (self.test.when == "restart" and i > START and speed >= 1.9)):
        self.when = i
        if self.test.signal == "off":
          self.car._disengage("simulated PCM withdrawal")
    # An indication in the PCM status without an automatic physical disengagement.
    if self.test.signal == "flag" and self.when is not None:
      original = self.car.lockout
      self.car.lockout = True
      try:
        return super()._frames(t)
      finally:
        self.car.lockout = original
    return super()._frames(t)

  def _engaged(self, cs):
    state = self.monitor.tick(cs, self.control)
    if self.monitor.sd.events.contains(ET.OVERRIDE_LONGITUDINAL):
      raise ValueError("Unexpected override")
    self.status.append((cs.cruiseState.enabled, cs.accFaulted, cs.standstill, cs.cruiseState.standstill))
    self.visual = state.alertHudVisual
    return bool(state.enabled)

  def _set_alerts(self, cs, cc):
    cc.cruiseControl.cancel = cs.cruiseState.enabled and (not cc.enabled or not self.CP.pcmCruise)
    cc.hudControl.visualAlert = self.visual
    self.control = cc.as_reader()

  def _perceive(self, t, v_ego, a_ego, states):
    radar, model = super()._perceive(t, v_ego, a_ego, states)
    if START <= self.car.frame < START+self.test.ticks:
      if self.test.dropout in ("both", "radar"):
        radar.points = []
      if self.test.dropout in ("both", "vision"):
        _, model = super()._perceive(t, v_ego, a_ego, [])
    return radar, model


def run(trial, acc_type, vehicle, *, extend=False):
  if type(acc_type) is not int or acc_type not in (1, 2) or vehicle not in PLANTS:
    raise ValueError("Unexpected simulated combination")
  # Suppress the desktop logging socket, including planner FCW logging.
  with sim.isolated_params(), patch.object(cloudlog, "handlers", []):
    loop = Loop(trial, acc_type, vehicle)
    if extend:
      loop.sc.duration += 6.
    with loop.monitor:
      result = loop.run()
  return result, loop


def cases():
  yield Trial("still")
  yield Trial("roll1", 1)
  yield Trial("roll8", 8)
  for when in ("approach", "restart", "parked"):
    for signal in ("off", "flag"):
      yield Trial(f"{when}_{signal}", 0 if when == "approach" else 8, signal=signal, when=when)
  for ticks in (150, 250, 350):
    yield Trial(f"both{ticks}", dropout="both", ticks=ticks)
  for missing in ("vision", "radar"):
    yield Trial(missing, dropout=missing, ticks=350)


def first(mask, start=0):
  indices = np.flatnonzero(mask[start:])
  return int(indices[0])+start if len(indices) else None


def sec(i):
  return None if i is None else i/100.


def contact(gap, speed, next_speed):
  """In the last 10 ms, interpolate ego speed linearly to the stationary lead."""
  if (not np.isfinite((gap, speed, next_speed)).all() or min(speed, next_speed) < 0. or
      speed+next_speed == 0. or not 0. < gap <= .005*(speed+next_speed)+1e-9):
    raise ValueError("Invalid final interval")
  velocity = max(0., speed**2+200*(next_speed-speed)*gap)**.5
  return 2*gap/(speed+velocity), velocity


def evaluate(trial, vehicle, acc_type, r, loop):
  c, n = r.cols, len(r.t)
  if (r.can_invalid or r.safety_invalid or r.blocked_tx or not c["enabled"][100] or
      len(loop.status) != n+int(r.collided) or np.any(c["gap"] <= 0.) or np.any(np.diff(c["x"]) < 0.)):
    raise ValueError(f"Invalid run: {r.summary()}")
  ego = c["v_true"]
  active, fault, stopped, wait = np.array(loop.status[:n]).T
  pos = (c["pcm_cmd"] > .05) & (c["acc_sent"] == 1.) & (c["cancel_req"] == 0.)
  brake = (c["pcm_cmd"] < 0.) & (c["acc_sent"] == 1.) & (c["cancel_req"] == 0.) & (c["permit_braking"] == 1.)
  cancel = (c["cancel_req"] == 1.) & (c["acc_sent"] == 1.)
  stop = first(ego == 0.)
  launch = None if stop is None else first(ego > 0., stop)
  restop = None if launch is None else first(ego == 0., launch)
  coast = next((round(t*100) for t, _ in r.disengagements), None)
  pcm_off = first(~active, 100)
  disable = first(c["enabled"] == 0., 100)
  loss = first(c["lead_present"] == 0., START)
  back = None if loss is None else first(c["lead_present"] == 1., loss)
  contact_s = impact = None
  end = c["x"][-1]
  if r.collided:
    p = loop.car.plant
    if c["v_lead"][-1] or not (4. <= r.t[-1] <= 9.99 or r.t[-1] >= 14. or (trial.distance == 0 and r.t[-1] >= 4.)):
      raise ValueError("Moving lead at contact")
    offset, velocity = contact(c["gap"][-1], ego[-1], p.v)
    contact_s, impact = r.t[-1]+offset, 3.6*velocity
    end += c["gap"][-1]
    if not 0. < offset <= .0100001 or end > p.x+1e-9:
      raise ValueError("Contact outside final step")
  elif n != round(loop.sc.duration*100):
    raise ValueError("Incomplete run")
  when = loop.when
  if bool(trial.signal) != (when is not None):
    raise ValueError("Untriggered fault")
  times = {"fault": when if when is not None else START if trial.dropout else None,
           "acc_fault": first(fault), "disable": disable, "cancel": first(cancel), "coast": coast, "pcm_off": pcm_off,
           "stop": stop, "loss": loss, "back": back, "positive": first(pos, START), "launch": launch,
           "brake": None if launch is None else first(brake, launch), "restop": restop}
  return {"plant": vehicle, "acc_type": acc_type, "trial": trial.name, "lead_m": trial.distance,
          "missing": trial.dropout, "duration_s": trial.ticks/100. if trial.dropout else None,
          **{key+"_s": sec(i) for key, i in times.items()},
          "at_fault_kph": None if times["fault"] is None else 3.6*ego[times["fault"]],
          "at_fault_gap_m": None if times["fault"] is None else c["gap"][times["fault"]],
          "stop_gap_m": None if stop is None else c["gap"][stop],
          "move_m": None if stop is None else end-c["x"][stop],
          "coast_m": None if coast is None else end-c["x"][coast],
          "peak_kph": None if launch is None else 3.6*max(ego[launch:].max(), impact/3.6 if impact else 0.),
          "final_gap_m": 0. if r.collided else c["gap"][-1], "min_gap_m": r.min_gap,
          "terminal_stop": bool(not r.collided and ego[-1] == 0.), "contact_s": contact_s, "impact_kph": impact,
          "wheel_zero": int(stopped.sum()), "pcm_standstill": int(wait.sum()), "cancel_frames": int(cancel.sum()),
          "end_s": contact_s if r.collided else r.t[-1], "can_invalid": r.can_invalid, "blocked": r.blocked_tx, "rx_invalid": r.safety_invalid}


def study(vehicles=tuple(PLANTS), kinds=(1, 2)):
  for vehicle in vehicles:
    for acc_type in kinds:
      reference = {}
      for trial in cases():
        r, loop = run(trial, acc_type, vehicle)
        row = evaluate(trial, vehicle, acc_type, r, loop)
        if trial.signal or trial.dropout:
          base = reference[trial.distance]
          before = loop.when if loop.when is not None else START
          for col in ("x", "v_true", "pcm_cmd", "enabled", "lead_present", "gap"):
            np.testing.assert_array_equal(r.cols[col][:before], base.cols[col][:before])
        else:
          reference[trial.distance] = r
        yield row
        print(vehicle, acc_type, trial.name, *(row[k] for k in ("disable_s", "launch_s", "move_m", "contact_s", "impact_kph")), flush=True)


def extend_unsettled(rows):
  """Repeat every moving non-contact endpoint. Do not pool repeats into the original grid."""
  tests = {case.name: case for case in cases()}
  for row in rows:
    if str(row["terminal_stop"]) != "False" or row["contact_s"] not in (None, ""):
      continue
    trial, vehicle, acc_type = tests[row["trial"]], row["plant"], int(row["acc_type"])
    result, loop = run(trial, acc_type, vehicle, extend=True)
    repeat = evaluate(trial, vehicle, acc_type, result, loop)
    cutoff = END-1
    gap = result.cols["gap"][cutoff]
    if (abs(float(row["final_gap_m"])-gap) > 5.1e-6 or not result.cols["v_true"][cutoff] or
        any(str(row[key] or "") != str(repeat[key] or "") for key in ("stop_s", "launch_s", "coast_s", "disable_s"))):
      raise ValueError("Original observation period changed")
    yield {"cutoff_s": cutoff/100., "cutoff_gap_m": gap, "cutoff_kph": 3.6*result.cols["v_true"][cutoff], **repeat}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  rows = list(study())
  moving_trace.write(args.out/"cruise_restart.csv", rows)
  moving_trace.write(args.out/"cruise_restart_tail.csv", list(extend_unsettled(rows)))


if __name__ == "__main__":
  main()
