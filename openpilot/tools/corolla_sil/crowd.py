"""Fixed external-camera counterfactuals, only for the desktop Corolla SIL.

All positions use one nearly stationary camera coordinate system. Detections
are never transformed into a synthetic moving camera view. The reference
labels enter the controller only in the explicitly named diagnostic arms.
"""
import argparse
import csv
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise, product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil.junction import PLANTS, forecast
from openpilot.tools.corolla_sil.kitti_labels import Sequence, load
from openpilot.tools.corolla_sil.kitti_range import locate
from openpilot.tools.corolla_sil.kitti_stationary import verify
from openpilot.tools.corolla_sil.kitti_tracks import FRAMES, SOURCES, track
from openpilot.tools.corolla_sil.range_replay import DELAY, PERIOD, RangeGate
from openpilot.tools.corolla_sil.sim import ClosedLoop, Result, Scenario, isolated_params
from openpilot.tools.corolla_sil.video_eval import associate
from openpilot.tools.corolla_sil.yielding import FRAME, Reading

OFFSETS = (0, 12, 24, 36)  # initial distance behind the camera plane (m)
POLICIES = ("sticky", "expire", "zone")
ZONES = ("zone", "brief", "live")
# Frame of anonymous (id, right, forward) measurements, or a transport outage.
Frame = tuple[tuple[int, float, float], ...] | None
Stream = tuple[Frame, ...]


def project(p2: np.ndarray, obs: list[np.ndarray]) -> Stream:
  frames = []
  for boxes in obs:
    points = locate(p2, boxes[:, 1:5], 1.70, "fixed")
    if not np.isfinite(points).all():
      raise ValueError("Non-physical fixed-height projection")
    frames.append(tuple((int(tid), float(x), float(z)) for tid, (x, z) in zip(boxes[:, 0], points, strict=True)))
  return tuple(frames)


def matched_only(gt: np.ndarray, obs: list[np.ndarray]) -> list[np.ndarray]:
  """Diagnostic ablation AFTER tracking. Never used for the all-output arm."""
  filtered = []
  for i, boxes in enumerate(obs):
    assigned = associate(boxes[:, 1:5], boxes[:, 5], boxes[:, 0].astype(int), gt[gt[:, 0] == i, 2:6])
    filtered.append(boxes[np.isin(boxes[:, 0], assigned)])
  return filtered


def labels(seq: Sequence) -> Stream:
  """Idealized label control including occluded instances."""
  return tuple(tuple((int(row[1]), float(row[6]), float(row[8])) for row in seq.people[seq.people[:, 0] == i]) for i in range(seq.frames))


class Memory:
  """Compare last-known conflicts per anonymous ID with one shared crossing zone."""
  def __init__(self, policy: str, offset: int):
    if policy not in (*POLICIES, "brief", "live"):
      raise ValueError("Unknown hold policy")
    self.policy = policy
    self.offset = offset
    self.gates: dict[int, RangeGate] = {}
    self.misses: dict[int, int] = {}
    self.clear = 0
    self.unconfirmed = False
    self.line: float | None = None
    self.next_ms = 0
    self.candidates: list[float] = []

  def at(self, position: float) -> float | None:
    """If the nearest line was passed during transport, look for another forward conflict."""
    if self.policy == "live" and self.line is not None and self.line <= position:
      return min((near for near in self.candidates if near > position), default=self.line)
    return self.line

  def update(self, ms: int, frame: Frame, x: float, speed: float) -> None:
    if ms != self.next_ms:
      raise ValueError("Expected every capture including missing data")
    self.next_ms += PERIOD
    if frame is None:  # no fresh evidence, break velocity histories and clearance streaks
      for gate in self.gates.values():
        gate.update(None, x, speed)
      self.clear = 0
      self.unconfirmed = False
      self.misses.clear()
      return

    active = set()
    candidates = []
    for tid, right, depth in frame:
      if tid in active or not np.isfinite([right, depth]).all() or depth <= 0.:
        raise ValueError("Invalid external-camera frame")
      active.add(tid)
      gate = self.gates.setdefault(tid, RangeGate(velocity="both"))
      near = self.offset + depth - .30
      reading = Reading(ms, near, -right, 1.20)
      gate.update(reading, x, speed)
      self.misses[tid] = 0
      if self.policy in ZONES and near > x:
        # Require a short, continuous history for the predictive part only.
        # Limit how far noise alone can extend the lateral band.
        vy = float(np.clip(gate.lateral_speed(), -2.5, 2.5)) if len(gate.history) >= 3 else 0.
        if abs(right) <= 1.45 or (right * vy > 0. and abs(right) <= 1.45 + .8 * abs(vy)):
          candidates.append(near)

    for tid in list(self.gates.keys() - active):
      gate = self.gates[tid]
      gate.update(None, x, speed)
      self.misses[tid] = self.misses.get(tid, 0) + 1
      if self.policy in ZONES or gate.hold is None or (self.policy == "expire" and self.misses[tid] >= 5):
        del self.gates[tid], self.misses[tid]

    if self.policy in ZONES:
      if candidates:
        self.clear = 0
        # Post-hoc comparison only. Apply the first forecast immediately,
        # but shorten the hold if a *single*, distant conflict disappears.
        self.unconfirmed = self.policy == "brief" and self.line is None and min(candidates) - x >= 20.
        # A hypothesized near edge 4 m ahead of the camera limits retreat
        # of the stop target. Once past it use the nearest observed conflict.
        edge = self.offset + 4.
        self.candidates = candidates
        self.line = min(candidates + ([edge] if edge > x else []))
      else:
        self.clear += 1
        if self.unconfirmed or self.clear >= 12:
          self.line = None
          self.candidates = []
          self.unconfirmed = False
    else:
      self.line = min((g.hold for g in self.gates.values() if g.hold is not None and g.hold > x), default=None)


class CrowdLoop(ClosedLoop):
  def __init__(self, stream: Stream, policy: str, offset: int, plant: str):
    self.stream = stream
    self.memory = Memory(policy, offset)
    self.pending: deque[tuple[int, Frame, float, float]] = deque()
    self.log: list[tuple[int, bool, bool]] = []
    duration = (len(stream) - 1) * .1 + .01
    super().__init__(Scenario("crowd", duration, v0=30. / 3.6, set_speed_kph=30.), plant=PLANTS[plant])

  def _perceive(self, t: float, v_ego: float, a_ego: float, states: list):
    ms = round(t * 1000.)
    x = self.car.plant.x
    if ms != FRAME * len(self.log):
      raise RuntimeError("Incomplete perception clock")
    if ms % PERIOD == 0:
      self.pending.append((ms, self.stream[ms // PERIOD], x, v_ego))
    if self.pending and ms == self.pending[0][0] + DELAY:
      self.memory.update(*self.pending.popleft())
    line = self.memory.at(x)
    waiting = line is not None and x < line
    acceleration, stop = forecast(x, v_ego, a_ego, line or 0., waiting, None)
    self.log.append((ms, waiting, line is not None and not waiting))
    self.sc.e2e_accel = ([t], [acceleration])
    radar, model = super()._perceive(t, v_ego, a_ego, states)
    model.action.shouldStop = stop
    return radar, model


def simulate(stream: Stream, policy: str, offset: int, plant: str):
  with isolated_params():
    loop = CrowdLoop(stream, policy, offset, plant)
    result = loop.run()
  validate(result)
  if len(result.t) != 10 * (len(stream) - 1) + 1 or loop.memory.next_ms != (len(stream) - 2) * PERIOD:
    raise RuntimeError("Incomplete capture or delivery timeline")
  return result, loop.log


def validate(result: Result) -> None:
  c = result.cols
  if result.blocked_tx or result.can_invalid or result.safety_invalid or result.disengagements or result.collided:
    raise RuntimeError(f"Invalid longitudinal replay: {result.summary()}")
  if not np.all(c["enabled"][result.t >= 1.] * c["controls_allowed"][result.t >= 1.]) or any(c["cancel_req"]):
    raise RuntimeError("Unexpected loss of simulated control")
  if not all(np.isfinite(c[key]).all() for key in ("x", "v_true", "a_true", "pcm_cmd")) or np.any(np.diff(c["x"]) < 0.):
    raise RuntimeError("Expected finite forward trace")


def occupied(gt: np.ndarray, t: float, front: float) -> bool:
  """Scoring only. Any labeled pedestrian center in the next 20 m at this instant?"""
  frame, part = divmod(round(t * 100), 10)
  now = gt[gt[:, 0] == frame]
  points = now[:, [6, 8]]
  if part:
    after = gt[gt[:, 0] == frame + 1]
    _, left, right = np.intersect1d(now[:, 1], after[:, 1], return_indices=True)
    points = points[left] + (after[right][:, [6, 8]] - points[left]) * (part / 10.)
  return bool(np.any((np.abs(points[:, 0]) <= 1.20) & (points[:, 1] > front) & (points[:, 1] <= front + 20.)))


def evaluate(key: int, source: str, mode: str, policy: str, offset: int, plant: str, stream: Stream, gt: np.ndarray) -> dict:
  from openpilot.tools.corolla_sil.crowd_score import score

  result, log = simulate(stream, policy, offset, plant)
  metrics = score(gt, result, offset)
  end = metrics["end_s"]
  ticks = [(ms, waiting, passed) for ms, waiting, passed in log if ms / 1000. <= end + 1e-10]
  waits = [ms for ms, waiting, _ in ticks if waiting]
  releases = [tick[0] for prev, tick in pairwise(ticks) if prev[1] and not tick[1]]
  speed = result.cols["v_true"]
  starts = np.flatnonzero((speed[:-1] == 0.) & (speed[1:] > 0.) & (result.t[1:] <= end + 1e-10)) + 1
  if len(starts) != metrics["restarts"]:
    raise RuntimeError("Restart count mismatch")
  ahead = sum(occupied(gt, result.t[i], result.cols["x"][i] - offset) for i in starts)
  delivered = [v for i, v in enumerate(stream) if (i * PERIOD + DELAY) / 1000. <= end + 1e-10]
  return {
    "seq": key, "source": source, "mode": mode, "policy": policy, "offset": offset, "plant": plant,
    "horizon_s": float(result.t[-1]), "delivery_slots": len(delivered), "invalid": delivered.count(None),
    "observations": sum(len(v) for v in delivered if v is not None),
    "wait_s": waits[0] / 1000. if waits else None, "waiting_ticks": len(waits), "passed_ticks": sum(p for _, _, p in ticks),
    "releases": len(releases), "release_s": releases[0] / 1000. if releases else None,
    "occupied_restarts": ahead, **metrics,
  }


def cases(directory: Path, cache: Path, faults: bool, comparison_policy: str | None = None):
  data = load(directory)
  poses = verify(directory)
  for key, n in FRAMES.items():
    seq = data[key]
    if seq.frames != n or poses[key]["frames"] != n:
      raise ValueError("Expected full stationary sequences")
    streams: list[tuple[str, str, str, Stream]] = []
    if comparison_policy == "live":
      streams.append(("truth", "ideal", "live", labels(seq)))
    if not faults and comparison_policy is None:
      streams.append(("none", "blind", "sticky", ((),) * n))
      streams.extend(("truth", "ideal", policy, labels(seq)) for policy in POLICIES)
    for source in SOURCES:
      obs = track(cache, key, source, "guarded")
      raw = project(seq.p2, obs)
      if comparison_policy is not None:
        streams.append((source, "all", comparison_policy, raw))
      elif faults:
        # From capture t=3 s through the last frame, compare a signalled
        # camera outage to a silent detector failure on otherwise valid frames.
        for mode, missing in (("outage", None), ("silent", ())):
          streams.append((source, mode, "zone", raw[:30] + (missing,) * (n - 30)))
      else:
        matched = project(seq.p2, matched_only(seq.people, obs))
        for policy in POLICIES:
          streams.extend(((source, "all", policy, raw), (source, "matched", policy, matched)))
    for (source, mode, policy, stream), offset, plant in product(streams, OFFSETS[2:] if faults else OFFSETS, PLANTS):
      yield key, source, mode, policy, offset, plant, stream, seq.people


def controls(brief: bool = False):
  """Known negative scenes. Ghost detections are injected after tracking, no real person in the lane."""
  n = 121
  empty = np.empty((0, 11))
  side = np.zeros((n, 11))
  side[:, 0], side[:, 1], side[:, 6], side[:, 8] = np.arange(n), 1., 1.4, 8.
  ghost = ((1, 0., 8.),)
  tests = (
    ("empty", ((),) * n, empty),
    ("spike", ((),) * 10 + (ghost,) + ((),) * (n - 11), empty),
    ("persistent", (ghost,) * n, empty),
    ("side", (((1, 1.4, 8.),),) * n, side),
  )
  for (mode, stream, gt), policy, plant in product(tests, ("brief",) if brief else POLICIES, PLANTS):
    yield 0, "synthetic", mode, policy, 24, plant, stream, gt


def comparison(directory: Path, cache: Path):
  """Replay all outputs, synthetic negatives and a paired counterexample to brief holds."""
  yield from controls(brief=True)
  # Same observations as "spike", except now the person is real and remains
  # in the path after the detector silently misses all subsequent captures.
  hidden = np.zeros((111, 11))
  hidden[:, 0], hidden[:, 1], hidden[:, 8] = np.arange(10, 121), 1., 8.
  for brief in (False, True):
    for key, source, mode, policy, offset, plant, stream, _ in controls(brief):
      if mode == "spike":
        yield key, source, "hidden", policy, offset, plant, stream, hidden
  yield from cases(directory, cache, False, "brief")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("cache", type=Path)
  group = parser.add_mutually_exclusive_group()
  group.add_argument("--faults", action="store_true")
  group.add_argument("--controls", action="store_true")
  group.add_argument("--brief", action="store_true")
  group.add_argument("--live", action="store_true")
  parser.add_argument("--jobs", type=int, default=4)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.live:
    tasks = list(cases(args.directory, args.cache, False, "live"))
  elif args.brief:
    tasks = list(comparison(args.directory, args.cache))
  else:
    tasks = list(controls() if args.controls else cases(args.directory, args.cache, args.faults))
  print(f"{len(tasks)} longitudinal replays", flush=True)
  with ProcessPoolExecutor(args.jobs) as pool, args.csv.open("w", newline="") as f:
    writer = None
    for row in pool.map(evaluate, *zip(*tasks, strict=True)):
      if writer is None:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
      writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
