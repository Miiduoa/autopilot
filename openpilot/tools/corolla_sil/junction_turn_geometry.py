"""Continuous crossing-time bounds for rotating rectangles on a fixed rear-axle replay."""
from dataclasses import dataclass
from functools import cache
from itertools import pairwise

import numpy as np

from openpilot.tools.corolla_sil import junction
from openpilot.tools.corolla_sil.junction_feedback import Trace
from openpilot.tools.corolla_sil.junction_path import EXIT_STRAIGHT, TAIL
from openpilot.tools.corolla_sil.route_turns import VEHICLE_WIDTH, path
from openpilot.tools.corolla_sil.sim import CAR_LENGTH

CURVE = junction.geometry("right")
END = CURVE[0][-1] + EXIT_STRAIGHT
FRONT = CAR_LENGTH - TAIL
CORNER = float(np.hypot(FRONT, VEHICLE_WIDTH / 2))
HALF = .30  # square pedestrian half side
WALK = 1.20
EPS = 1e-9  # m, shrink witnesses and expand outer bounds for rounding


@cache
def crossing(station: float) -> tuple[complex, complex]:
  """Fixed point and forward tangent of the *road*, independent of any driven pose."""
  if not 0. < station <= END:
    raise ValueError("Crossing outside the replay")
  knots = np.array([s for s in CURVE[0] if s < station] + [station])
  # Integrate each linear ramp independently so its breakpoints are exact.
  parts = [np.linspace(s, e, int(np.ceil((e-s)/.001))+1)[1:] for s, e in pairwise(knots)]
  x = np.r_[0., np.concatenate(parts)]
  rear, heading = path(np.diff(x), np.interp((x[1:] + x[:-1])/2, *CURVE))
  return complex(rear[-1]), complex(heading[-1])


@dataclass
class Motion:
  t: np.ndarray
  x: np.ndarray
  rear: np.ndarray
  heading: np.ndarray
  curvature: np.ndarray


def motion(t: np.ndarray, x: np.ndarray, trace: Trace) -> Motion:
  """Put stopped samples back into the clock and clip only the final interval."""
  if not trace.result.exited or x[-1] < END:
    raise ValueError("Incomplete turn")
  n = int(np.searchsorted(x, END))
  end_t = np.interp(END, x[n-1:n+1], t[n-1:n+1])
  clocks, stations = np.r_[t[:n], end_t], np.r_[x[:n], END]
  ds = np.diff(stations)
  curvature = np.zeros_like(ds)
  curvature[ds > 0.] = trace.curvature
  rear, heading = path(ds, curvature)
  if not np.allclose(rear[np.r_[True, ds > 0.]], trace.rear, rtol=0., atol=1e-9):
    raise ValueError("Lost rear-axle alignment")
  return Motion(clocks, stations, rear, heading, curvature)


def lateral(rear, heading, half):
  """Allowed pedestrian center y at local x=0 from all four separating axes."""
  center = rear + (CAR_LENGTH/2-TAIL)*heading
  left, right = np.full(center.shape, -np.inf), np.full(center.shape, np.inf)
  for axis in (np.ones_like(center), np.full_like(center, 1j), heading, 1j*heading):
    local = axis.conjugate() * heading
    radius = CAR_LENGTH/2 * np.abs(local.real) + VEHICLE_WIDTH/2 * np.abs(local.imag) + half*(np.abs(axis.real) + np.abs(axis.imag))
    # Keep exact edge contact despite one-ULP differences in the two
    # projection sums. The inward/outward guard EPS is much larger.
    radius = np.nextafter(radius, np.inf)
    gap = (center * axis.conjugate()).real
    parallel = axis.imag == 0.
    divisor = np.where(parallel, 1., axis.imag)
    a, b = (gap-radius)/divisor, (gap+radius)/divisor
    left = np.maximum(left, np.where(parallel, np.where(np.abs(gap) > radius, np.inf, -np.inf), np.minimum(a, b)))
    right = np.minimum(right, np.where(parallel, np.inf, np.maximum(a, b)))
  return left, right


@dataclass
class Samples:
  t: np.ndarray
  rear: np.ndarray
  heading: np.ndarray
  inflation: np.ndarray

  def intervals(self, sign: int, outer: bool) -> tuple[np.ndarray, np.ndarray]:
    if sign not in (-1, 1):
      raise ValueError("Expected one of two crossing directions")
    lo, hi = lateral(self.rear, self.heading, HALF + self.inflation + EPS if outer else HALF - EPS)
    # Pedestrian y(t) = sign * speed * (t - center_time).
    return (self.t-hi/WALK, self.t-lo/WALK) if sign > 0 else (self.t+lo/WALK, self.t+hi/WALK)


def samples(m: Motion, station: float, count: int) -> Samples:
  """Constant-speed arc interpolation inside each original 10 ms motion interval."""
  if count < 1:
    raise ValueError("Need at least one subinterval")
  origin, tangent = crossing(station)
  local = tangent.conjugate()
  ds = np.diff(m.x)
  # Even a fully rotated corner cannot reach the crossing plane outside
  # this broad phase. Include the entire interval's rear-axle travel.
  i = np.flatnonzero(np.abs(((m.rear[:-1]-origin)*local).real) <= CORNER+HALF+ds+EPS)
  step = ds[i, None]
  dt = np.diff(m.t)[i, None]
  fraction = (np.arange(count) + .5)/count
  arc = step * fraction
  yaw = arc * m.curvature[i, None]
  start = (m.rear[i, None]-origin) * local
  initial = m.heading[i, None]*local
  rear = start + arc*np.sinc(yaw/(2*np.pi))*initial*np.exp(.5j*yaw)
  heading = initial*np.exp(1j*yaw)
  time = m.t[i, None] + dt*fraction
  # Half a subinterval bounds translation + rotation of *any* material
  # point and translation of the pedestrian. Inflate on both world axes.
  radius = (step*(1.+CORNER*np.abs(m.curvature[i, None])) + WALK*dt)/(2*count)
  return Samples(time.ravel(), rear.ravel(), heading.ravel(), np.repeat(radius.ravel(), count))


def connected(lo, hi) -> tuple[float, float]:
  """Never fill a hole between separate possible crossing-time windows."""
  keep = np.flatnonzero(lo <= hi)
  order = keep[np.argsort(lo[keep])]
  if not len(order) or np.any(lo[order][1:] > np.maximum.accumulate(hi[order])[:-1]):
    raise ValueError("Expected one connected crossing-time window")
  return float(lo[order[0]]), float(np.max(hi[order]))
