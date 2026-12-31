"""Offline transfer of a 10 Hz error schedule to a synthetic crossing on the Corolla SIL.

Each NPZ entry is 80 rows of [matched, depth ratio, rightward error in metres].
Capture at 0..7.9 s, deliver at 0.15..8.05 s. There is no evidence after the
last delivery. An unresolved hold persists, with no invented clearance or
extra measurements. Score the 20 s trajectory only through first contact.
"""
import argparse
import csv
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import PARAM
from openpilot.tools.corolla_sil.group_score import score
from openpilot.tools.corolla_sil.junction import PLANTS, TURN, JunctionLoop, forecast, inputs, validate_replay
from openpilot.tools.corolla_sil.junction_nav import JunctionNav
from openpilot.tools.corolla_sil.sim import isolated_params
from openpilot.tools.corolla_sil.yield_trials import check_straight
from openpilot.tools.corolla_sil.yielding import DURATION, FRAME, PERSON, SIGNALS, Camera, Motion, Reading

PERIOD = 100  # milliseconds per sensor sample, two model ticks
COUNT = 80
DELAY = 150  # milliseconds from capture to availability
LAST_DELIVERY = (COUNT - 1) * PERIOD + DELAY
TRACE = tuple[tuple[float, float, float], ...]
IDEAL = ((1., 1., 0.),) * COUNT
MISS = ((0., 0., 0.),) * COUNT
MOTIONS = {"walker": Motion(PERSON, 5.75), "curb": Motion(PERSON, 5.75, stop=1.5), "empty": None}
APPROACH = inputs(SIGNALS["green"], "right")


def load(path: Path) -> dict[str, TRACE]:
  traces = {}
  with np.load(path, allow_pickle=False) as archive:
    for name in archive.files:
      a = archive[name]
      if not name or name in traces or a.shape != (COUNT, 3) or a.dtype.kind != 'f' or not np.isfinite(a).all():
        raise ValueError(f"Invalid name or residual array: {name}")
      matched, ratio, dx = a.T
      if np.any((matched != 0.) & (matched != 1.)) or np.any(ratio[matched == 1.] <= 0.) or np.any(a[matched == 0.] != 0.):
        raise ValueError(f"Expected [1, positive depth ratio, lateral error] or [0, 0, 0]: {name}")
      traces[name] = tuple(zip(matched.tolist(), ratio.tolist(), dx.tolist(), strict=True))
  if not traces:
    raise ValueError("Empty trace archive")
  return traces


class RangeGate:
  """10 Hz counterpart of CrossingGate('predict'). Two consecutive samples span 100 ms."""
  def __init__(self, *, velocity: str = "pair"):
    if velocity not in ("pair", "trend", "both"):
      raise ValueError("Unknown lateral velocity comparison")
    self.velocity = velocity
    self.history: deque[float] = deque(maxlen=2 if velocity == "pair" else 6)
    self.previous: Reading | None = None
    self.clear_since: int | None = None
    self.hold: float | None = None

  def lateral_speed(self) -> float:
    """Causal least-squares slope over uninterrupted, equally spaced samples."""
    n = len(self.history)
    if n < 2:
      raise ValueError("At least two observations required")
    if n == 2:
      return (self.history[1] - self.history[0]) * 1000. / PERIOD
    weights = [i - (n - 1) / 2. for i in range(n)]
    slope = sum(w * y for w, y in zip(weights, self.history, strict=True)) / sum(w * w for w in weights)
    return slope * 1000. / PERIOD

  def update(self, obs: Reading | None, x: float, speed: float) -> None:
    prev, self.previous = self.previous, obs
    if obs is None:
      self.history.clear()
      self.clear_since = None
      return
    self.history.append(obs.y)
    conflict = abs(obs.y) <= obs.bound
    if prev is not None:
      if obs.ms != prev.ms + PERIOD:
        raise ValueError("Missing captures must be explicit")
      velocities = [self.lateral_speed()]
      if self.velocity == "both" and len(self.history) > 2:
        velocities.append((obs.y - prev.y) * 1000. / PERIOD)
      for vy in velocities:
        if not conflict and obs.y * vy < 0.:
          enter = (abs(obs.y) - obs.bound) / abs(vy)
          leave = (abs(obs.y) + obs.bound) / abs(vy)
          earliest = max(0., obs.near - x) / max(speed, 30. / 3.6)
          conflict = enter <= 4. and leave >= earliest
    if conflict:
      self.hold = obs.near
    if conflict or abs(obs.y) < obs.bound + .25 or prev is None:
      self.clear_since = None
    elif self.clear_since is None or prev.y * obs.y <= 0.:
      self.clear_since = obs.ms
    elif obs.ms - self.clear_since >= 400:
      self.hold = None


class Feed:
  """Sample in the simulated camera frame. Preserve capture-time pose through the delay."""
  def __init__(self, motion: Motion | None, trace: TRACE, *, velocity: str = "pair"):
    if len(trace) != COUNT or PERIOD % FRAME or DELAY % FRAME:
      raise ValueError("Inconsistent sensor or model timing")
    self.camera = Camera(motion, delay_ms=DELAY)
    self.trace = trace
    self.gate = RangeGate(velocity=velocity)
    self.pending: deque[tuple[int, Reading | None, float, float]] = deque()
    self.deliveries: list[tuple[int, bool]] = []
    self.next_ms = 0

  def sample(self, ms: int, x: float) -> Reading | None:
    if ms % PERIOD or not 0 <= ms < COUNT * PERIOD:
      raise ValueError("Not a capture instant")
    matched, ratio, dx = self.trace[ms // PERIOD]
    reading = self.camera.sample(ms, x)
    if not matched or reading is None:
      return None
    # Camera is 1.5 m behind the front bumper. Camera x points right, synthetic y points left.
    depth = PERSON.station - x + 1.5
    return replace(reading, near=reading.near + (ratio - 1.) * depth, y=reading.y - dx)

  def step(self, ms: int, x: float, speed: float) -> float | None:
    if ms != self.next_ms:
      raise ValueError("Expected sequential model ticks from zero")
    self.next_ms += FRAME
    if ms < COUNT * PERIOD and ms % PERIOD == 0:
      self.pending.append((ms, self.sample(ms, x), x, speed))
    if self.pending and self.pending[0][0] + DELAY == ms:
      _, reading, position, velocity = self.pending.popleft()
      self.gate.update(reading, position, velocity)
      self.deliveries.append((ms, reading is not None))
    return self.gate.hold


class RangeLoop(JunctionLoop):
  def __init__(self, plant: str, nav: JunctionNav, feed: Feed):
    super().__init__(APPROACH, plant, "pace", nav)
    self.sc.duration = DURATION
    self.feed = feed
    self.holds: list[int] = []
    self.yields: list[int] = []
    self.changed: list[int] = []

  def _forecast(self, t: float, v: float, a: float, waiting: bool) -> tuple[float, bool]:
    prior = super()._forecast(t, v, a, waiting)
    x, ms = self.car.plant.x, round(t * 1000.)
    near = self.feed.step(ms, x, v)
    if near is None:
      return prior
    self.holds.append(ms)
    if x >= near:
      return prior
    self.yields.append(ms)
    # Same 20 Hz synthetic stop policy as YieldLoop, using the most recent gate decision.
    boundary = max(x + .01, min(self.obs.line, near))
    braking, stop = forecast(x, v, a, boundary, True, self.evidence.last)
    decision = min(prior[0], braking), prior[1] or stop
    if decision != prior:
      self.changed.append(ms)
    return decision


def evaluate(scene: str, plant: str, trace: TRACE, *, velocity: str = "pair") -> dict:
  motion = MOTIONS[scene]
  feed = Feed(motion, trace, velocity=velocity)
  with isolated_params(), JunctionNav(APPROACH.route, TURN) as nav:
    Params().put_bool(PARAM, True, block=True)
    loop = RangeLoop(plant, nav, feed)
    result = loop.run()
  validate_replay(loop, result)
  check_straight(float(loop.CP.steerActuatorDelay), result)
  if len(feed.deliveries) != COUNT or feed.pending:
    raise RuntimeError("Incomplete delivery timeline")
  metrics = score((motion,) if motion else (), result, duration=DURATION)
  hit = metrics["contact_s"]
  end = hit if hit is not None else float(result.t[-1])

  def first(times: list[int]) -> float | None:
    return times[0] / 1000. if times and times[0] / 1000. <= end else None

  available = [(ms, valid) for ms, valid in feed.deliveries if ms / 1000. <= end]
  seen = [ms for ms, valid in available if valid]
  complete = LAST_DELIVERY / 1000. <= end
  return {
    "scene": scene, "plant": plant, "horizon_s": DURATION,
    "delivery_slots": len(available), "deliveries": len(seen),
    "delivery_s": first(seen), "last_delivery_s": seen[-1] / 1000. if seen else None,
    "hold_s": first(loop.holds), "yield_s": first(loop.yields), "changed_s": first(loop.changed),
    "hold_at_cutoff": LAST_DELIVERY in loop.holds if complete else None,
    "yield_at_cutoff": LAST_DELIVERY in loop.yields if complete else None,
    **{k: v for k, v in metrics.items() if not k.startswith("b_")},
  }


def schedules(traces: dict[str, TRACE]) -> dict[tuple[str, TRACE], list[tuple[str, str]]]:
  """Share only identical inputs for the same scene. Empty trace names denote controls."""
  groups = defaultdict(list)
  for scene in ("walker", "curb"):
    groups[scene, IDEAL].append(("", "ideal"))
    groups[scene, MISS].append(("", "miss"))
    for name, trace in traces.items():
      mask = tuple((matched, matched, 0.) for matched, _, _ in trace)
      groups[scene, mask].append((name, "mask"))
      groups[scene, trace].append((name, "residual"))
  groups["empty", MISS].append(("", "empty"))
  return groups


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("traces", type=Path, help="NPZ with one (80, 3) residual array per trace")
  parser.add_argument("--jobs", type=int, default=4)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  groups = schedules(load(args.traces))
  tasks = [(scene, plant, trace) for (scene, trace), plant in product(groups, PLANTS)]
  print(f"{len(tasks)} distinct replays", flush=True)
  with ProcessPoolExecutor(args.jobs) as pool, args.csv.open("w", newline="") as f:
    writer = None
    for (scene, _, trace), metrics in zip(tasks, pool.map(evaluate, *zip(*tasks, strict=True)), strict=True):
      for name, mode in groups[scene, trace]:
        row = {"trace": name, "mode": mode, **metrics}
        if writer is None:
          writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
          writer.writeheader()
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
