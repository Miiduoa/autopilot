"""Post-hoc stationary-distance references, identity changes and near-edge geometry for KITTI."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import parallax_reach_score as reach, parallax_side as side, parallax_station as ps, pixel_evidence


def front(vertices):
  """Nearest edge of an oriented box footprint inside the 1.80 m-wide lane swept by a straight car."""
  if vertices.shape != (4, 2) or not np.isfinite(vertices).all():
    raise ValueError("Expected four cyclic XZ vertices")
  depths = []
  for (x, z), (u, w) in zip(vertices, np.roll(vertices, -1, axis=0), strict=True):
    if abs(x) <= .9:
      depths.append(z)
    if x != u:
      for boundary in (-.9, .9):
        ratio = (boundary-x)/(u-x)
        if 0. <= ratio <= 1.:
          depths.append(z+(w-z)*ratio)
  return float(min(depths)) if depths else None


def box_gap(scene, p):
  i = side.identify(scene, p)
  local = np.array([[1., 0., 1.], [1., 0., -1.], [-1., 0., -1.], [-1., 0., 1.]])*scene.radius[i]
  vertices = scene.centers[i]+local @ scene.axes[i].T
  z = front(vertices[:, [0, 2]])
  return z-ps.BUMPER if z is not None else None


@dataclass(frozen=True)
class Person:
  pid: int
  xyz: np.ndarray
  gap: float
  occ: int


@dataclass(frozen=True)
class Truth:
  person: Person | None
  count: int
  box_pid: int | None
  box_gap: float | None
  empty: bool
  near_empty: bool


def truth(people, scene):
  """The square reference uses the same centre definition as the old surface evidence."""
  primary, physical = [], []
  for p in people:
    if 3. <= p[8] <= 20.:
      pid = int(p[1])
      if abs(p[6]) <= 1.2:
        primary.append(Person(pid, p[6:9], float(p[8]-.30-ps.BUMPER), int(p[10])))
      gap = box_gap(scene, p)
      if gap is not None:
        physical.append((gap, pid))
  person = min(primary, key=lambda p: (p.gap, p.pid)) if primary else None
  gap, owner = min(physical) if physical else (None, None)
  return Truth(person, len(primary), owner, gap, reach.no_actor(scene), not pixel_evidence.nearby(scene))


@dataclass(frozen=True)
class Transition:
  previous: int
  pid: int
  gap: float
  change: float
  event: str


def transitions(frames, poses):
  """Compare new targets to the preceding nearest footprint centre transferred to the receipt camera."""
  last = None
  for t, frame in enumerate(frames):
    person = frame.person
    if person is None:
      continue
    if last is not None:
      i, previous = last
      if t-i <= 11 and (t-i > 1 or previous.pid != person.pid):
        stationary = np.linalg.inv(poses[t]) @ poses[i] @ np.append(previous.xyz, 1.)
        gap = float(stationary[2]-.30-ps.BUMPER)
        event = "return" if previous.pid == person.pid else "switch" if t-i == 1 else "follow"
        yield t, Transition(i, previous.pid, gap, person.gap-gap, event)
    last = t, person
