"""Anonymous desktop stereo range candidates. No labels, actor identities, vehicle IO or control policy."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import parallax_grid as pg, parallax_motion as pm, pixel_depth as pd
from openpilot.tools.corolla_sil.moving_gate import BUMPER

DELAYS = (0, 2, 5)
KEEP = 5
METHODS = ("peak", "cell", "raw", "face", "gps", "fallback", "minimum")
EPS = 1.e-9


def cells(grid):
  if grid.shape != (len(pg.X), len(pd.Z)) or not np.isfinite(grid).all() or (grid < 0.).any():
    raise ValueError("Invalid stereo evidence")
  i, j = np.nonzero(grid >= pd.MIN_AREA)
  return np.column_stack((pg.X[i], np.full(len(i), .45), pd.Z[j]))


@dataclass(frozen=True)
class Candidate:
  source: int
  x: float
  distance: float


def project(cloud, source, shift, relative=None):
  """Map anonymous centres into the receipt camera, assuming static surfaces. Choose the nearest ahead."""
  if (cloud.ndim != 2 or cloud.shape[1] != 3 or not np.isfinite(cloud).all() or shift not in (.30, .50)
      or source < 1 or (relative is not None and (relative.shape != (4, 4) or not np.isfinite(relative).all()))):
    raise ValueError("Bad capture geometry")
  if relative is not None:
    cloud = cloud @ relative[:3, :3].T + relative[:3, 3]
  x, _, z = cloud.T
  gap = z-shift-BUMPER
  valid = np.flatnonzero((abs(x) <= 1.2+EPS) & (gap > EPS) & (z <= 20.+EPS))
  if not valid.size:
    return None
  nearest = valid[np.argmin(gap[valid])]
  return Candidate(source, float(x[nearest]), float(gap[nearest]))


def select(history):
  """Return current-first fallback and temporal minimum. Newest first, break distance ties by recency."""
  available = [c for c in history if c is not None]
  if not available:
    return None, None
  return available[0], min(available, key=lambda c: c.distance)


def station(t, delay, full, peaks, integrated, gps):
  if type(delay) is not int or delay not in DELAYS or not 1 <= t < len(full):
    raise ValueError("Invalid delivery or latency")
  i = t-delay
  if i < 1:
    return dict.fromkeys(METHODS)  # t=0 warm-up and unavailable initial packets
  inv = np.linalg.inv(integrated[t])
  direct = None if t == i else inv @ integrated[i]
  mapped = None if t == i else np.linalg.inv(gps[t]) @ gps[i]
  face = project(full[i], i, .50, direct)
  retained = [face]
  for j in range(i-1, max(0, i-KEEP-1), -1):
    retained.append(project(full[j], j, .50, inv @ integrated[j]))
  fallback, minimum = select(retained)
  return {"peak": project(peaks[i], i, .30, direct), "cell": project(full[i], i, .30, direct),
          "raw": project(full[i], i, .50), "face": face, "gps": project(full[i], i, .50, mapped),
          "fallback": fallback, "minimum": minimum}


def stream(grids, integrated, gps):
  n = len(grids)
  if n < 2 or any(p.shape != (n, 4, 4) or not np.isfinite(p).all() for p in (integrated, gps)):
    raise ValueError("Expected one paired pose per acquisition")
  full, peaks = [], []
  for t, grid in enumerate(grids):
    full.append(cells(grid))
    peaks.append(pm.peaks(grid))
    if t:
      yield {delay: station(t, delay, full, peaks, integrated, gps) for delay in DELAYS}
