"""Desktop camera-loss experiments on motion sensing. No live inputs or outputs."""
import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import moving_replay, moving_trace, receipt_trace, view_onset, view_replay, view_stream
from openpilot.tools.corolla_sil.moving_gate import Virtual


@dataclass(frozen=True)
class Wheel:
  stamp: int
  speed: float
  stopped: bool
  valid: bool

  @classmethod
  def read(cls, now, cs):
    return cls(now, cs.vEgoRaw, cs.standstill, cs.canValid and not cs.vehicleSensorsInvalid)

  def zero(self, now):
    return self.stamp == now and self.valid and self.stopped and self.speed == 0.


@dataclass(frozen=True)
class Test:
  name: str
  image: view_onset.Pattern
  bias: int = 0  # 20 Hz ticks from t=5 s
  fault: str = "none"
  lag: int = 0  # 100 Hz transport lag with receipt timestamps substituted for source timestamps

  def __post_init__(self):
    if (self.fault not in ("none", "missing", "stale", "motion", "status") or
        type(self.bias) is not int or self.bias < 0 or type(self.lag) is not int or self.lag < 0 or
        (self.lag and self.fault != "none")):
      raise ValueError("Invalid auxiliary fault")

  @property
  def missing(self):
    return self.image.missing

  @property
  def flags(self):
    return self.image.flags

  def observation(self, tick, x):
    readout, bad = self.image.observation(tick, x)
    return readout + (.001 if 100 <= tick < 100+self.bias else 0.), bad

  def sensor(self, samples):
    i = len(samples)-1
    if self.lag:
      return replace(samples[max(0, i-self.lag)], stamp=i)
    if i == 503:
      # Corrupt only the auxiliary monitor's copy. No changes to the simulator bus.
      if self.fault == "missing":
        return None
      if self.fault == "stale":
        return samples[-2]
      if self.fault == "motion":
        return Wheel(i, .01/3.6, False, True)
      if self.fault == "status":
        return replace(samples[-1], stopped=False)
    return samples[-1]


def cases():
  profiles = {p.name: p for p in view_onset.patterns()}
  for name in ("normal", "on30", "on22", "on21", "pulse", "alternating", "good1", "good2", "late49"):
    yield Test(name, profiles[name])
  for n in (4, 5):
    yield Test(f"bias{n}", profiles["on30"], n)
  for fault in ("missing", "stale", "motion", "status"):
    yield Test(fault, profiles["on30"], fault=fault)
  yield Test("double", profiles["pulse"], fault="missing")
  for lag in (2, 3):
    yield Test(f"lag{lag}", profiles["on22"], lag=lag)


class Verified:
  """Require exact position equality and fresh zero wheels throughout each 50 ms interval.

  A position mismatch immediately suppresses the extra output. Keep a previously
  authorized line in quarantine for at most six ticks since last confirmation,
  usable only at the identical position with uninterrupted wheel evidence.
  """
  def __init__(self):
    self.tick = self.samples = self.quiet = self.healthy = 0
    self.x = self.last = self.saved = None

  def observe(self, packet: Wheel | None):
    self.quiet = self.quiet+1 if packet is not None and packet.zero(self.samples) else 0
    self.samples += 1
    if not self.quiet:
      self.saved = self.last = None

  def apply(self, candidates, x, invalid):
    t = self.tick
    if self.samples != 5*t+1 or not np.isfinite(x) or x < 0.:
      raise ValueError("Missing 100 Hz monitoring slot or 20 Hz decision")
    self.tick += 1
    selected = next((z for z in candidates if z > x), None)
    still = x == self.x and self.quiet >= 6
    self.x = x
    if not still:
      self.last = None
    if self.saved is not None and t-self.saved[0] > 6:
      self.saved = None
    if invalid:
      self.healthy = 0
      if self.last is not None and t-self.last[0] <= 6:
        self.saved = (t, x, self.last[1])
    elif t % 2 == 0:
      self.healthy += 1
      if self.healthy >= 2:
        self.saved = None
    if selected is not None and self.quiet:
      self.last = t, selected
    if still and self.saved is not None and self.saved[1] == x:
      z = self.saved[2]
      self.saved = t, x, z
      if selected is None and z > x:
        return (z,)
    return candidates


def replay(case, test):
  profile = replace(view_replay.PROFILES["live40"], missing=test.image.missing)
  stream = view_stream.Stream(case.world, profile, case.delay)
  empty = Virtual(((),)*len(case.world.actors), False, stopped_hold=12, recheck=True)
  selector = view_onset.Overlay(empty, stream, test, Verified)
  samples, quiet = [], []

  class Monitor(moving_replay.Replay):
    def _engaged(self, cs):
      samples.append(Wheel.read(self.car.frame, cs))
      selector.guard.observe(test.sensor(samples))
      quiet.append(selector.guard.quiet)
      return super()._engaged(cs)

  def factory(lines, speed, plant):
    loop = Monitor(lines, speed, plant)
    loop.selection = selector
    return loop

  metrics, result, log = moving_replay.execute(case.world.scene, empty, case.plant, loop_factory=factory)
  x = result.cols["x"]
  raw = [replace(d, candidates=row, line=next((z for z in row if z > x[t*5]), None))
         for t, (d, row) in enumerate(zip(log, selector.raw, strict=True))]
  plan = stream.audit(result, raw)
  if plan != selector.plan or len(quiet) != len(x):
    raise ValueError("Unexpected change to perception")
  boxes = [[moving_trace.Box(i, -1, z, None) for z in row] for i, row in enumerate(plan.depths)]
  tagged = receipt_trace.tag(boxes, plan, x, raw, result.t[-1])
  holds = []
  for t, (old, new) in enumerate(zip(raw, log, strict=True)):
    if old.line == new.line:
      continue
    origin = next(j for j in range(t-1, -1, -1) if raw[j].line == new.line)
    here = test.observation(t, x[t*5])[0]
    if (old.line is not None or new.line is None or
        here != test.observation(t-1, x[t*5-5])[0] or here != test.observation(origin, x[origin*5])[0] or
        quiet[t*5] < 5*(t-origin)+1 or np.any(result.cols["v_true"][origin*5:t*5+1] != 0.) or
        (t//2 not in test.image.flags and t//2-1 not in test.image.flags)):
      raise ValueError("Unverified stationary addition")
    holds.append((t, origin, tagged[origin].chosen[0].received-case.delay))
  first = next((i for i in range(250, len(quiet)) if quiet[i]), None)
  return ((stream, (metrics, result, log)), raw, holds), first


def study(directory, reports):
  case, = [c for c in view_replay.study(directory, reports) if c.name == "107"]
  if case.delay != 5 or len(case.world.actors) != 159:
    raise ValueError("Expected run 107")
  rows, prior = [], {}
  for test in cases():
    # Only the auxiliary wheel channel changes within each set of shared controls.
    key = test.image, test.bias
    if key not in prior:
      prior[key] = view_onset.simulate(case, test, view_onset.Pending)
    old = prior[key]
    new, zero = replay(case, test)
    pair = view_replay.compare(case, "pending", "verified", old[0], new[0])
    for name, data in (("pending", old), ("verified", new)):
      for row in view_onset.evaluate(case, test.image, name, data, pair["line_s"]):
        rows.append({"test": test.name, "bias_ticks": test.bias, "wheel_fault": test.fault,
                     "lag_ms": test.lag*10, "zero_s": zero/100. if zero is not None and name == "verified" else None, **row})
    print(test.name, [(r["loss_s"], r["back_s"], r["launch_s"], r["contact_ids"]) for r in rows[-4::2]], flush=True)
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(args.out/"view_still.csv", study(args.directory, args.reports))


if __name__ == "__main__":
  main()
