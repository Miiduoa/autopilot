"""Desktop lateral feedback and time-continuous axis-aligned overlap on prescribed longitudinal motion."""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil.traffic import LENGTH

DT = .1
STEPS = 40  # four seconds after the request
WIDTH = 1.80
ACCEL = 1.8
MODES = ("stay", "commit", "return", "clear", "checked")
EPS = 1e-10


@dataclass(frozen=True)
class Tracks:
  """One interval per row. X is absolute, Y relative to our front. Both refer to the other's front center."""
  frame: np.ndarray
  ids: np.ndarray
  x: np.ndarray
  y: np.ndarray
  vx: np.ndarray
  vy: np.ndarray
  width: np.ndarray
  length: np.ndarray
  duration: np.ndarray


@dataclass(frozen=True)
class Trace:
  x: np.ndarray
  vx: np.ndarray
  ax: np.ndarray
  switch: int | None = None


@dataclass(frozen=True)
class Hit:
  time: float  # seconds after the nudge
  ids: tuple[int, ...]


def overlap(path: Trace, tracks: Tracks, lateral=0., forward=0.) -> Hit | None:
  """Earliest contact including a tangent at a single instant. Lateral acceleration is constant per interval."""
  i = tracks.frame
  duration = tracks.duration
  if np.any((i < 0) | (i >= len(path.x)) | (duration < 0.) | (duration > DT) | ((i == len(path.x)-1) & (duration > 0.))):
    raise ValueError("Invalid time coverage")
  # Intersect the linear longitudinal slab first. A singleton at either track end is observable.
  lower, upper = -LENGTH-forward, tracks.length+forward
  moving = tracks.vy != 0.
  rate = np.where(moving, tracks.vy, 1.)
  ta, tb = (lower-tracks.y)/rate, (upper-tracks.y)/rate
  lo = np.where(moving, np.maximum(0., np.minimum(ta, tb)), 0.)
  hi = np.where(moving, np.minimum(duration, np.maximum(ta, tb)), duration)
  use = (lo <= hi+EPS) & (moving | ((tracks.y >= lower-EPS) & (tracks.y <= upper+EPS)))
  if not np.any(use):
    return None
  k, t, stop = i[use], lo[use], hi[use]
  # At slab entry, look for contact or the first root on the same side.
  half = (WIDTH+tracks.width[use])/2. + lateral
  if np.any(half <= 0.):
    raise ValueError("Invalid lateral margin")
  a = -.5 * path.ax[k]
  b = tracks.vx[use] - path.vx[k]
  x = tracks.x[use]-path.x[k] + t*(b+a*t)
  sign = np.where(x < 0., -1., 1.)
  b = sign*(b+2.*a*t)
  a = sign*a
  c = np.abs(x)-half
  inside = c <= EPS
  # Solve a*u^2 + b*u + c = 0 for u >= 0. With c > 0 the first crossing
  # has nonpositive derivative. Use the conjugate form for b < 0.
  disc = b*b - 4.*a*c
  root = np.sqrt(np.maximum(0., disc))
  u = np.full_like(root, np.inf)
  valid = ~inside & (disc >= -EPS)
  use_sum = valid & (b < 0.)
  np.divide(2.*c, root-b, out=u, where=use_sum)
  np.divide(-b-root, 2.*a, out=u, where=valid & ~use_sum & (a < 0.))
  u[inside] = 0.
  contact = (t+u <= stop+EPS) & (u >= -EPS)
  if not np.any(contact):
    return None
  times = k[contact]*DT + t[contact] + u[contact]
  earliest = float(times.min())
  ties = tracks.ids[use][contact][times <= earliest+EPS]
  return Hit(earliest, tuple(int(uid) for uid in np.unique(ties)))


def step(x: float, v: float, target: float):
  """Idealized lateral translation only. No steering, yaw or longitudinal control."""
  a = min(ACCEL, max(-ACCEL, 4.*(target-x)-4.*v))
  return x + DT*(v+.5*DT*a), v + DT*a, a


def predict(x: float, v: float, target: float, n: int) -> Trace:
  positions, velocities, commands = np.zeros((3, n+1))
  positions[0], velocities[0] = x, v
  for j in range(n):
    x, v, a = step(x, v, target)
    positions[j+1], velocities[j+1], commands[j] = x, v, a
  return Trace(positions, velocities, commands)


def check(x: float, v: float, origin: float, target: float, snapshot: Tracks, *, require_target: bool = True) -> bool:
  """Require a clear return and optionally a conflict with continuing, under the same two-second forecast."""
  def risk(goal):
    return overlap(predict(x, v, goal, 20), snapshot, .25, 1.) is not None
  return not risk(origin) and (not require_target or risk(target))


def feedback(x0: float, origin: float, target: float, mode: str, warning: tuple[bool, ...],
             observe: Callable[[int], Tracks], *, v0: float = 0.) -> Trace:
  """A single irreversible return may be initiated before the front center crosses the nominal lane boundary."""
  if mode not in MODES or target == origin or len(warning) != 16:
    raise ValueError("Expected a maneuver, two lane centers and 16 samples from request through 2 s")
  if mode == "stay":
    return predict(x0, v0, origin, STEPS)
  positions, velocities, commands = np.zeros((3, STEPS+1))
  positions[0] = x = x0
  velocities[0] = v = v0
  switch = None
  for j in range(STEPS):
    progress = (x-origin)/(target-origin)
    if mode != "commit" and switch is None and 0 < j < len(warning) and warning[j] and progress < .5:
      if mode == "return" or check(x, v, origin, target, observe(j), require_target=mode == "checked"):
        switch = j
    x, v, a = step(x, v, origin if switch is not None else target)
    positions[j+1], velocities[j+1], commands[j] = x, v, a
  return Trace(positions, velocities, commands, switch)


def settled(path: Trace, goal: float):
  return abs(path.x[-1]-goal) <= .3 and abs(path.vx[-1]) <= .3
