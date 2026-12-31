"""Offline anonymous stereo evidence. Compare two adjacent upright bands and left-right agreement."""
from string import ascii_letters, digits

import numpy as np

from openpilot.tools.corolla_sil import parallax_near_consistency as consistency, pixel_depth as pd

RADIUS = 22
CENTER = slice(RADIUS-12, RADIUS+13)
LABELS = ("face", "broad", "upper", "lower", "upper_lr", "lower_lr", "flank_lr")
ALPHABET = digits+ascii_letters+"+/:!_~@"
EMPTY = "-"


def encode(index):
  if index is None:
    return EMPTY
  if not isinstance(index, (int, np.integer)) or not 0 <= index < len(pd.Z):
    raise ValueError("Invalid depth code")
  return ALPHABET[index]


def decode(value):
  if not isinstance(value, str) or len(value) != 1:
    raise ValueError("Expected a single depth code")
  return None if value == EMPTY else float(pd.Z[ALPHABET.index(value)]-.5)


def areas(x, y, z, focal):
  """Match the old bins exactly and return the three bands separately."""
  if x.ndim != 1 or x.shape != y.shape or x.shape != z.shape or not np.isfinite([x, y, z]).all() or not 0. < focal < np.inf:
    raise ValueError("Invalid point cloud")
  length = 2*RADIUS+4
  ok = (abs(x) < (RADIUS+2)/10.) | (x == -(RADIUS+2)/10.)
  use = ok & (y >= -.15) & (y < 1.05) & (z >= 2.5) & (z < 20.5)
  a = np.searchsorted([.25, .65], y[use], side="right")
  i = np.floor(10*x[use]).astype(int)+length//2
  j = np.floor(4*z[use]).astype(int)-10
  hist = np.bincount((a*length+i)*72+j, weights=z[use]**2/focal, minlength=3*length*72).reshape(3, length, 72)
  sat = np.pad(hist.cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
  area = sat[:, 4:, 4:]-sat[:, :-4, 4:]-sat[:, 4:, :-4]+sat[:, :-4, :-4]
  return np.round(np.maximum(area, 0.), 6)


def closest(mask):
  columns = np.flatnonzero(mask.any(axis=0))
  return int(columns[0]) if len(columns) else None


def extract(total, agreed, obstruction):
  if total.shape != (3, 2*RADIUS+1, len(pd.Z)) or agreed.shape != total.shape or np.any(agreed > total+1.1e-6):
    raise ValueError("Invalid layers")
  a, b, c = total[:, CENTER] >= pd.MIN_AREA
  u, m, l = agreed >= pd.MIN_AREA
  wide = ((u | l) & m) & (pd.Z < 8.)
  if obstruction and (not 250 <= obstruction <= 1950 or obstruction % 25):
    raise ValueError("Invalid broad estimate")
  codes = (closest(a & b & c), None if not obstruction else (obstruction-250)//25,
           closest(a & b), closest(b & c), closest((u & m)[CENTER]), closest((m & l)[CENTER]), closest(wide))
  return dict(zip(LABELS, map(encode, codes), strict=True))


def inspect(raw, reverse, left, right, previous, expected):
  """The previous evidence only checks reconstruction; it never supplies a new depth."""
  from openpilot.tools.corolla_sil.parallax_clear import support

  v, u, good = consistency.agree(raw, reverse)
  points = pd.xyz(2*u+96.5, 2*v+98.5, raw[v, u].astype(float)/8., left, right)
  focal = left[0, 0]*left[1, 1]/4.
  total = areas(*points, focal)
  checked = areas(*(p[good] for p in points), focal)
  obstruction = support(*points, focal).obstruction
  if expected is not None and obstruction != expected:
    raise ValueError("Inconsistent broad surface")
  if not np.array_equal((total.min(axis=0) >= pd.MIN_AREA), previous >= pd.MIN_AREA):
    raise ValueError("Inconsistent three-band surface")
  signal = extract(total, checked, obstruction)
  return signal, total, checked, len(good), int(good.sum())


def detail(total, agreed):
  """Strongest centre column in the near band selected independently of identity or annotated location."""
  result = {}
  for label, field in (("raw", total[:, CENTER]), ("lr", agreed[:, CENTER])):
    near = field[:, :, pd.Z < 8.]
    best = np.minimum(near[1], np.maximum(near[0], near[2]))
    i, j = np.unravel_index(best.argmax(), best.shape)
    result.update({label+"_x": pd.X[i], label+"_z": pd.Z[j], label+"_triple": near.min(axis=0).max(),
                   **{label+"_"+k: near[b, i, j] for b, k in enumerate(("upper", "mid", "lower"))}})
  return result
