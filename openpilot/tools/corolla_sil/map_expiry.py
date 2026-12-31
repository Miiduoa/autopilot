"""Offline map freshness and conditional publisher recovery. No controller or alert interface."""
import argparse
import csv
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path
import time

import numpy as np

from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit import LIMIT_ADAPT_ACC, LIMIT_MAX_MAP_DATA_AGE
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.common import Mode, Policy
from openpilot.tools.corolla_sil import sim
from openpilot.tools.corolla_sil.plant import NOMINAL, PESSIMISTIC

HZ = 20
SIGN = 500.
TOLERANCE_KPH = 82.5
PLANTS = {"nominal": NOMINAL, "pessimistic": PESSIMISTIC}


@dataclass(frozen=True)
class Fault:
  first: int = 0
  resume: int = 0
  rewrite: bool = False
  position: float = SIGN


FAULTS = {
  "fresh": Fault(),
  "drop": Fault(2, 24),
  "freeze": Fault(2, 24, True),
  "late": Fault(14, 24, True),
  "brief": Fault(2, 8),
  "pulse": Fault(10, 13),
  "shift": Fault(position=580.),
}
REPAIRS = {"drop": ("ttl2", "ttl5", "watch5", "watch9"), "freeze": ("watch5",), "late": ("watch2",)}


@dataclass(frozen=True)
class Reading:
  stamp: int  # 50 ms monotonic ticks
  limit: float
  ahead: float
  distance: float


class Monitor:
  """Passive request timing from published packets and the parser's current vEgo only."""
  def __init__(self):
    self.last = -1
    self.speed = self.traveled = 0.
    self.stamp = -1
    self.anchor: Reading | None = None
    self.origin = 0.
    self.strikes = 0
    self.first: dict[str, int] = {}
    self.estimate: float | None = None
    self.reason = ""

  def observe(self, tick: int, speed: float, msg: Reading) -> None:
    if (tick != self.last + 1 or not 0 <= msg.stamp <= tick or msg.stamp not in (self.stamp, tick)
        or not all(isfinite(x) and x >= 0. for x in (speed, msg.limit, msg.ahead, msg.distance))):
      raise ValueError("Expected consecutive vehicle samples and immediate or held map packets")
    if tick:
      self.traveled += (self.speed + speed) / (2. * HZ)
    self.last, self.speed = tick, speed
    if msg.stamp != self.stamp:
      self.stamp = msg.stamp
      old = self.anchor
      traveled = self.traveled - self.origin
      # Keep the last consistent reference when a new timestamp fails.
      if (old is not None and (msg.limit, msg.ahead) == (old.limit, old.ahead) and traveled >= 10.
          and abs(msg.distance - (old.distance - traveled)) > 8.):
        self.strikes += 1
      else:
        self.strikes = 0
        self.anchor = msg if 0. < msg.ahead < msg.limit else None
        self.origin = self.traveled
    age = tick - msg.stamp
    if age > LIMIT_MAX_MAP_DATA_AGE * HZ:
      self.first.setdefault("ttl", tick)
    if age > 2 * HZ:
      self.first.setdefault("gap", tick)
    if self.strikes >= 2:
      self.first.setdefault("progress", tick)
    anchor = self.anchor
    if anchor is None or anchor.ahead >= speed or "watch" in self.first:
      return
    if age <= 2 * HZ and self.strikes < 2:
      return
    remaining = anchor.distance - (self.traveled - self.origin)
    adaptation = (speed ** 2 - anchor.ahead ** 2) / (-2. * LIMIT_ADAPT_ACC)
    if remaining <= adaptation + 6. * speed:
      self.first["watch"] = tick
      self.estimate = remaining
      self.reason = "gap" if age > 2 * HZ else "progress"


class MapReplay(sim.ClosedLoop):
  """The fixture changes only map deliveries. A request can restore the original 1 Hz source."""
  def __init__(self, plant: str, case: str, repair: str):
    if repair != "none" and repair not in REPAIRS.get(case, ()):
      raise ValueError("Unsupported publisher recovery")
    self.fault = FAULTS[case]
    self.monitor = Monitor()
    self.measured = 0.
    self.repair = repair
    self.back: int | None = None
    self.due: int | None = None
    sc = sim.Scenario(case, 25., v0=90. / 3.6, set_speed_kph=130., speed_limits=([0., self.fault.position], [90., 80.]),
                      params={"SpeedLimitMode": int(Mode.assist), "SpeedLimitPolicy": int(Policy.map_data_only), "IsMetric": True})
    super().__init__(sc, plant=PLANTS[plant])

  def _perceive(self, t, v_ego, a_ego, states):
    self.measured = float(v_ego)
    return super()._perceive(t, v_ego, a_ego, states)

  def _map_data(self, t: float):
    tick = round(t * HZ)
    fault = self.fault
    if self.due == tick and tick < fault.resume * HZ:
      self.back = tick
    if fault.first <= t < fault.resume and self.back is None:
      stamp = int(t) if fault.rewrite else self.map_t
      msg, age = self.map_msg, t - stamp
    else:
      msg, age = super()._map_data(t)
    packet = Reading(round((t - age) * HZ), msg.speedLimit if msg.speedLimitValid else 0.,
                     msg.speedLimitAhead if msg.speedLimitAheadValid else 0., msg.speedLimitAheadDistance)
    self.monitor.observe(tick, self.measured, packet)
    if self.repair != "none" and self.due is None:
      trigger = self.monitor.first.get(self.repair[:-1])
      if trigger is not None:
        self.due = ceil(trigger / HZ + int(self.repair[-1])) * HZ
    return msg, age


def first_time(result: sim.Result, mask: np.ndarray) -> float | None:
  indices = np.flatnonzero(mask)
  return float(result.t[indices[0]]) if len(indices) else None


def trial(plant: str, case: str, repair: str = "none", reference: sim.Result | None = None) -> tuple[dict, sim.Result]:
  with sim.isolated_params():
    loop = MapReplay(plant, case, repair)
    result = loop.run()
  c = result.cols
  active = result.t >= 1.
  if (result.blocked_tx or result.can_invalid or result.safety_invalid or result.disengagements or result.collided
      or not np.all(c["enabled"][active] * c["controls_allowed"][active])):
    raise RuntimeError(result.summary())
  if (not all(np.isfinite(c[k]).all() for k in ("x", "v_true", "vEgo", "speed_limit", "pcm_cmd", "a_true"))
      or c["x"][-1] <= SIGN or np.any(np.diff(c["x"]) <= 0.)):
    raise RuntimeError("Expected a finite forward trace through the sign")
  restored = None if loop.back is None else loop.back / HZ
  change = None
  if repair != "none":
    if reference is None or reference.scenario != case or restored is None:
      raise ValueError("Missing paired baseline or no actual recovery")
    before = result.t < restored
    for key in ("x", "v_true", "vEgo", "speed_limit", "pcm_cmd", "a_target"):
      np.testing.assert_array_equal(c[key][before], reference.cols[key][before])
    change = first_time(result, c["pcm_cmd"] != reference.cols["pcm_cmd"])
  limit = c["speed_limit"] * 3.6
  sign_t = float(np.interp(SIGN, c["x"], result.t))
  sign_kph = float(np.interp(SIGN, c["x"], c["v_true"])) * 3.6
  events = {key + "_s": loop.monitor.first[key] / HZ if key in loop.monitor.first else None
            for key in ("gap", "progress", "ttl", "watch")}
  alert = events["watch_s"]
  row = {"plant": plant, "scene": case, "repair": repair, **events, "why": loop.monitor.reason,
         "expected_m": loop.monitor.estimate, "actual_m": None if alert is None else SIGN - float(np.interp(alert, result.t, c["x"])),
         "lead_s": None if alert is None else sign_t - alert, "restored_s": restored,
         "invalid_s": first_time(result, limit == 0.), "lower_s": first_time(result, abs(limit - 80.) < .01),
         "cmd_change_s": change, "decel_s": first_time(result, c["a_true"] <= -.2),
         "sign_s": sign_t, "sign_kph": sign_kph, "over": int(sign_kph > TOLERANCE_KPH), "end_kph": float(c["v_true"][-1]) * 3.6}
  return row, result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  start = time.process_time()
  with args.csv.open("w", newline="") as f:
    writer = None
    for plant in PLANTS:
      for scene in FAULTS:
        baseline = None
        for repair in ("none", *REPAIRS.get(scene, ())):
          row, result = trial(plant, scene, repair, baseline)
          if repair == "none":
            baseline = result
          if writer is None:
            writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
          writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})
          f.flush()
          print(f"{plant} {scene} {repair} {row['sign_kph']:.3f} km/h, cumulative CPU {time.process_time() - start:.1f} s", flush=True)


if __name__ == "__main__":
  main()
