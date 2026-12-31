"""Time registration sensitivity for fixed desktop replays. Positive lag delays all annotated people.

A person observed at time s is compared with the car at t = s + lag.
Neither detections nor control receive annotations or timing perturbations.
"""
import numpy as np

from openpilot.tools.corolla_sil.crowd_score import EPS, HIGH, LOW, _first_contact

LIMIT = .30


def slab(start, end, lo, hi):
  """Closed subinterval of [0, 1] between two limits. Empty iff left > right."""
  delta = end - start
  fixed = delta == 0.
  left = np.divide(lo - start, delta, where=~fixed, out=np.full(start.shape, -np.inf))
  right = np.divide(hi - start, delta, where=~fixed, out=np.full(start.shape, np.inf))
  a, b = np.maximum(0., np.minimum(left, right)), np.minimum(1., np.maximum(left, right))
  outside = fixed & ((start < lo - EPS) | (start > hi + EPS))
  return np.where(outside, 2., a), b


def project(s0, s1, z0, z1, t0, t1, front0, front1):
  """Project each rectangle in (s, t) clipped by LOW[1] <= z(s)-front(t) <= HIGH[1] onto t-s.

  For a nonempty polygon the extrema are at vertices. Both cuts are
  parallel so each vertex lies on an original edge, also for a point or
  segment. There is no assumption of forward motion or nonzero velocity.
  """
  low = np.full(s0.shape, np.inf)
  high = np.full(s0.shape, -np.inf)
  for s, z in ((s0, z0), (s1, z1)):
    a, b = slab(z - front0, z - front1, LOW[1], HIGH[1])
    use = a <= b + EPS
    low = np.minimum(low, np.where(use, t0 - s + a*(t1-t0), np.inf))
    high = np.maximum(high, np.where(use, t0 - s + b*(t1-t0), -np.inf))
  for t, front in ((t0, front0), (t1, front1)):
    a, b = slab(z0 - front, z1 - front, LOW[1], HIGH[1])
    use = a <= b + EPS
    low = np.minimum(low, np.where(use, t - s0 - b*(s1-s0), np.inf))
    high = np.maximum(high, np.where(use, t - s0 - a*(s1-s0), -np.inf))
  return low, high


def unite(low, high):
  """Clip to the timing experiment and unite overlapping closed intervals."""
  left, right = np.maximum(low, -LIMIT), np.minimum(high, LIMIT)
  use = left <= right + EPS
  if not use.any():
    return []
  left = left[use].clip(-LIMIT, LIMIT)
  right = np.maximum(left, right[use].clip(-LIMIT, LIMIT))
  order = np.argsort(left)
  a, b = left[order], np.maximum.accumulate(right[order])
  gaps = a[1:] > b[:-1] + EPS
  return list(zip(a[np.r_[True, gaps]].tolist(), b[np.r_[gaps, True]].tolist(), strict=True))


def windows(gt, front):
  """Union of lags producing at least one contact anywhere on the observed paths."""
  if (gt.ndim != 2 or gt.shape[1] < 9 or gt.dtype.kind not in "iuf" or front.ndim != 1 or front.dtype.kind not in "iuf" or
      not len(front) or (len(front)-1) % 10 or not np.isfinite(front).all()):
    raise ValueError("Expected 10 Hz labels and aligned finite 100 Hz trajectory")
  # Check frame indices, time bounds, IDs, coordinates and duplicates using the existing scorer.
  gt, front = gt.astype(float, copy=False), front.astype(float, copy=False)
  original = _first_contact(gt, front, 0.)[0]
  if not len(gt):
    return []
  frame, ids, x, z = gt[np.lexsort((gt[:, 0], gt[:, 1]))][:, [0, 1, 6, 8]].T
  adjacent = np.r_[(np.diff(ids) == 0) & (np.diff(frame) == 1), False]
  after = np.arange(len(gt)) + adjacent
  a, b = slab(x, x[after], LOW[0], HIGH[0])
  # Include car segments on either side of an endpoint, even at exactly +/- LIMIT.
  steps = round(LIMIT*100)
  ticks = (10*frame.astype(int))[:, None] + np.arange(-steps-1, 11+steps)
  valid = ((a <= b + EPS)[:, None] & (ticks >= 0) & (ticks < max(1, len(front)-1)))
  row, col = np.nonzero(valid)
  i = ticks[row, col]
  j = np.minimum(i+1, len(front)-1)
  s, ds = frame[row]/10., adjacent[row]/10.
  p, dp = z[row], z[after[row]] - z[row]
  bounds = project(s + a[row]*ds, s + b[row]*ds, p + a[row]*dp, p + b[row]*dp, i/100., j/100., front[i], front[j])
  spans = unite(*bounds)
  if (original is not None) != includes(spans, 0.):
    raise ValueError("Nominal overlap disagrees with first-contact scoring")
  return spans


def includes(spans, lag):
  return any(a-EPS <= lag <= b+EPS for a, b in spans)


def shifted(gt, front, frames):
  """Independent score at a whole 10 Hz frame shift with observations cropped to the replay."""
  if not isinstance(frames, int) or abs(frames)/10. > LIMIT:
    raise ValueError("Expected an integer number of frames in range")
  moved = gt.astype(float, copy=True)
  moved[:, 0] += frames
  valid = (moved[:, 0] >= 0) & (10*moved[:, 0] < len(front))
  return _first_contact(moved[valid], front, 0.)


def checked(gt, front):
  spans = windows(gt, front)
  mask = []
  for frames in range(-3, 4):
    hit = shifted(gt, front, frames)[0] is not None
    if hit != includes(spans, frames/10.):
      raise ValueError("Interval disagrees with shifted first-contact scoring")
    mask.append(str(int(hit)))
  return spans, "".join(mask)

def excess(spans, prior):
  """Positive-length exposed parts, with their infimum/supremum. Shared endpoints may belong to both."""
  result = []
  for left, right in spans:
    start = left
    for a, b in prior:
      if a > start + EPS and right > start + EPS:
        result.append((start, min(a, right)))
      start = max(start, b)
      if start >= right:
        break
    if start + EPS < right:
      result.append((start, right))
  return result


def first_at(gt, front, lag):
  """First contact for a specified, possibly fractional lag. Requires inputs validated by windows().

  Split the shifted person segments at integer car ticks, cropping both
  ends. Intersect the two *spatial* slabs along each resulting segment.
  """
  if not np.isfinite(lag) or abs(lag) > LIMIT:
    raise ValueError("Invalid diagnostic lag")
  if not len(gt):
    return None
  frame, ids, x, z = gt[np.lexsort((gt[:, 0], gt[:, 1]))][:, [0, 1, 6, 8]].T
  adjacent = np.r_[(np.diff(ids) == 0) & (np.diff(frame) == 1), False]
  after = np.arange(len(gt)) + adjacent
  time = 10*frame + lag*100.
  first, last = np.maximum(time, 0.), np.minimum(time + 10*adjacent, len(front)-1)
  # A shifted 0.1 s interval has at most ten interior vehicle ticks.
  grid = np.floor(first)[:, None] + np.arange(12)
  grid = np.clip(grid, first[:, None], last[:, None])
  frac = (grid - time[:, None])/10.
  lateral = x[:, None] + frac*(x[after]-x)[:, None]
  depth = z[:, None] + frac*(z[after]-z)[:, None] - np.interp(grid, np.arange(len(front)), front)
  a, b = slab(lateral[:, :-1], lateral[:, 1:], LOW[0], HIGH[0])
  c, d = slab(depth[:, :-1], depth[:, 1:], LOW[1], HIGH[1])
  start = np.maximum(a, c)
  i, j = np.nonzero((first <= last + EPS)[:, None] & (start <= np.minimum(b, d) + EPS))
  if not len(i):
    return None
  times = (grid[i, j] + start[i, j] * (grid[i, j+1] - grid[i, j]))/100.
  when = float(times.min())
  k = int(np.flatnonzero(times <= when + EPS)[0])
  row, col = i[k], j[k]

  def value(array):
    return array[row, col] + start[row, col]*(array[row, col+1]-array[row, col])

  side, end = np.minimum(np.abs([value(lateral), value(depth)] - LOW), np.abs([value(lateral), value(depth)] - HIGH)) <= EPS
  kind = ("corner" if side else "front" if value(depth) > 0. else "rear") if end else ("side" if side else "overlap")
  return when, int(ids[row]), kind
