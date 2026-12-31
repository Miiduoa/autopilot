"""Desktop-only screening of delayed recorded detections along the virtual straight path.

The virtual car's exact forward displacement is available only in simulation.
Neither the images, the detector outputs nor the other road users respond to it.
"""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from openpilot.tools.corolla_sil.kitti_motion import DT, Motion
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_projection import apply, capture_ids, track_velocity

BUMPER = 1.50
Schedule = tuple[tuple[float, ...], ...]


def swept_depths(captures: np.ndarray, motion: Motion, start: int, end: int, *, half_width: float = 1.20) -> Schedule:
  frames, _, z = swept_observations(captures, motion, start, end, half_width=half_width)
  depths: list[list[float]] = [[] for _ in range(end - start + 1)]
  for frame, depth in zip(frames, z, strict=True):
    depths[frame].append(float(depth))
  return tuple(tuple(sorted(row)) for row in depths)


def swept_observations(captures: np.ndarray, motion: Motion, start: int, end: int,
                       *, half_width: float = 1.20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Emit relative receipt frame, anonymous capture index and absolute Z in the start camera, before the virtual 35 m depth test.

  The regression includes warm history. Only in-window captures with in-window
  delivery may generate candidates. There is no longitudinal extrapolation.
  """
  n = len(motion.speed)
  if not 0 <= start < end < n:
    raise ValueError("Invalid window")
  if not math.isfinite(half_width) or half_width < 1.20:
    raise ValueError("Expected a finite screening band covering the full contact width")
  frames, tracks = capture_ids(captures, n)
  world = apply(motion.integrated[frames], captures[:, 2:])
  velocity = track_velocity(frames, tracks, world)
  inverse = np.linalg.inv(motion.integrated[start])
  local = apply(inverse @ motion.integrated[frames], captures[:, 2:])
  x, _, z = local.T
  vx = np.clip(velocity @ inverse[0, :3], -2.5, 2.5)
  future = x + (LAG * DT + 1.5) * vx
  crosses = (np.minimum(x, future) <= half_width) & (np.maximum(x, future) >= -half_width)
  selected = crosses & (frames >= start) & (frames + LAG <= end)
  return frames[selected] + LAG - start, np.flatnonzero(selected), z[selected]


@dataclass(frozen=True)
class Virtual:
  depths: Schedule
  combine: bool
  hold: int = 3
  reference: Schedule | None = None  # diagnostic only, inspected after the replay
  stopped_hold: int | None = None
  recheck: bool = False

  def __post_init__(self):
    if self.reference is not None and len(self.reference) != len(self.depths):
      raise ValueError("Inconsistent reference length")
    if not self.depths or any(not math.isfinite(z) for row in self.depths for z in row):
      raise ValueError("Expected a nonempty timeline of finite absolute depths")
    if not isinstance(self.hold, int) or isinstance(self.hold, bool) or self.hold < 0:
      raise ValueError("Invalid hold duration")
    if type(self.recheck) is not bool or (self.recheck and (self.combine or self.hold > 3)):
      raise ValueError("Recheck requires replacement and at most three frames of history")
    if self.stopped_hold is not None and (self.combine or type(self.stopped_hold) is not int or self.stopped_hold < self.hold):
      raise ValueError("Stationary extension requires replacement and at least the normal hold duration")

  def __len__(self) -> int:
    return len(self.depths)


class Selection:
  """Independent history for one trajectory. Expires on the 10 Hz reception clock."""
  def __init__(self, plan: Virtual):
    self.plan = plan
    self.recent: deque[tuple[int, tuple[float, ...]]] = deque()
    self.current: tuple[float, ...] = ()
    self.pending: deque[tuple[int, tuple[float, ...]]] = deque()
    self.tick = 0
    self.last_distance: float | None = None

  def at(self, tick: int, distance: float) -> tuple[float, ...]:
    if tick != self.tick or tick // 2 >= len(self.plan) or not math.isfinite(distance) or distance < 0.:
      raise ValueError("Invalid perception clock or forward displacement")
    self.tick += 1
    if tick % 2 == 0:
      frame = tick // 2
      # Only extend a still-current bound while the simulated camera has not
      # advanced for a full 100 ms. Do not refresh the last measurement time.
      extension = self.plan.stopped_hold
      stationary = distance == self.last_distance
      self.last_distance = distance
      lifetime = self.plan.hold
      if extension is not None and stationary and self.recent and any(z > distance for z in self.recent[-1][1]):
        lifetime = extension
      while self.recent and self.recent[0][0] + lifetime < frame:
        self.recent.popleft()
      # Match the camera-relative horizon of cross. The bumper affects only the
      # stop line. Replay will reject passed lines on both control updates.
      new = tuple(z - BUMPER - .30 for z in self.plan.depths[frame] if 0. < z - distance <= 35.)
      if new:
        if not self.plan.combine:
          self.recent.clear()
        self.recent.append((frame, new))
      self.current = tuple(sorted({line for _, lines in self.recent for line in lines}))
      if self.plan.recheck:
        self._recheck(frame, distance)
    return self.current

  def _recheck(self, frame: int, distance: float) -> None:
    """Revisit a previously distant report only in a gap. Never renew it or enter stationary retention."""
    while self.pending and frame - self.pending[0][0] > self.plan.hold:
      self.pending.popleft()
    if not self.current:
      for _, row in reversed(self.pending):
        lines = {z - BUMPER - .30 for z in row if 0. < z - distance <= 35.}
        if lines:
          self.current = tuple(sorted(lines))
          break
    distant = tuple(z for z in self.plan.depths[frame] if z - distance > 35.)
    if distant:
      self.pending.append((frame, distant))


def compare(plan: Virtual, travel: np.ndarray, poses: np.ndarray, end: float) -> dict:
  """Counterfactual target choice on the *same* resulting path, through first contact.

  The reference is a static notification schedule, not a second simulated car.
  Only the first different target precedes any change caused by the decision.
  """
  if plan.reference is None or len(travel) != 10 * (len(plan) - 1) + 1 or len(poses) != len(plan) or not 0. <= end <= (len(plan) - 1) * DT + 1e-9:
    raise ValueError("Missing reference or inconsistent horizons")
  counts = {"reference_only": 0, "virtual_only": 0, "nearer": 0, "farther": 0}
  first: dict = {"first_change_s": None, "lateral_m": None, "forward_delta_m": None, "heading_deg": None}
  selector = Selection(plan)
  for tick in range(math.floor(20 * end + 1e-9) + 1):
    frame = tick // 2
    position = travel[5 * tick]
    bound = next((z for z in selector.at(tick, position) if z > position), None)
    previous = next((z for z in plan.reference[frame] if z > position), None)
    if previous is None and bound is None:
      continue
    if bound is None:
      counts["reference_only"] += 1
    elif previous is None:
      counts["virtual_only"] += 1
    elif abs(bound - previous) <= 1e-8:
      continue
    else:
      counts["nearer" if bound < previous else "farther"] += 1
    if first["first_change_s"] is None:
      pose = poses[frame]
      first = {"first_change_s": tick / 20., "lateral_m": float(pose[0, 3]), "forward_delta_m": float(travel[10 * frame] - pose[2, 3]),
               "heading_deg": math.degrees(math.atan2(pose[0, 2], pose[2, 2]))}
  return {**counts, **first}
