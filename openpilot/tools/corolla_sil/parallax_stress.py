"""Desktop-only. Stress the R43 distance estimates with dropped pairs. No actor labels or vehicle IO."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import parallax_return as previous

METHODS = ("distinct", "wide", "gap")
PERIOD = 10
FAULTS = ((0, 0),) + tuple((width, phase) for width in (1, 2) for phase in range(PERIOD))
EPS = previous.station.EPS
CENTER = previous.motion.WIDTH
SHIFT = .30+previous.station.BUMPER


def drop(stamps: np.ndarray, width: int, phase: int) -> np.ndarray:
  """Discard matched pairs at 10 Hz slots before constant transport latency. Never reassign a later packet."""
  if (type(width) is not int or type(phase) is not int or (width, phase) not in FAULTS or stamps.ndim != 1 or
      len(stamps) < 2 or not np.issubdtype(stamps.dtype, np.signedinteger)):
    raise ValueError("Invalid burst or acquisition timeline")
  slots = np.flatnonzero(stamps >= 0)
  frames = stamps[slots]
  if (stamps[0] != 0 or (stamps < -1).any() or (np.diff(frames) <= 0).any() or
      (frames > slots).any() or (slots-frames > 1).any()):
    raise ValueError("Expected unique ordered pairs, including the initial frame")
  kept = stamps.copy()
  # Slot 0 is unused warm-up. A prior re-pairing hole stays empty.
  selected = slots[(slots > 0) & ((slots-phase) % PERIOD < width)]
  kept[selected] = -1
  return kept


@dataclass(frozen=True)
class Peak:
  key: int
  x: float
  z: float
  vx: float
  at: float
  depth: float

  @property
  def gap(self) -> float:
    return self.depth-SHIFT


def predict(anchors, poses: np.ndarray, i: int, t: int) -> Peak | None:
  """Current observed peak, moving into the centre by receipt. No extrapolation beyond t."""
  if not 0 < i <= t < len(poses) or t-i > 6:
    raise ValueError("Unexpected exposure or delivery time")
  options = []
  # Invert the actual capture transform. Rounded KITTI calibration matrices are not exactly orthonormal.
  source = np.linalg.inv(poses[i, :3, :3])
  for a in anchors:
    if a.tick > i:
      raise ValueError("Future peak in history")
    if a.tick != i:
      continue
    x, _, z = source @ (a.world-poses[i, :3, 3])
    vx = float(a.velocity @ poses[i, :3, 0])
    if not np.isfinite((x, z, vx)).all():
      raise ValueError("Nonfinite surface motion")
    if abs(x) <= CENTER+EPS or -np.sign(x)*vx < .45-EPS:
      continue
    at, _, depth = a.moved(poses[t], t)
    if not np.isfinite((at, depth)).all():
      raise ValueError("Nonfinite delivery position")
    if abs(at) <= CENTER+EPS and 3.-EPS <= depth <= 20.+EPS:
      options.append(Peak(a.key, float(x), float(z), vx, float(at), float(depth)))
  return min(options, key=lambda p: (p.depth, abs(p.at), p.key), default=None)


@dataclass(frozen=True)
class Observation:
  t: int
  i: int
  origin: str
  face: float | None
  distinct: float | None
  peak: Peak | None

  def estimate(self, method: str) -> float | None:
    if method not in METHODS:
      raise ValueError("Unknown comparison")
    if method == "distinct" or self.peak is None or (method == "gap" and self.face is not None):
      return self.distinct
    return self.peak.gap


def forecast(signal, masks, poses, stamps, primary, pairs, delay):
  """R43 and two extra alternatives. The R42 inward and R43 distinct selections have priority."""
  for d in previous.ref.candidates(signal, masks, poses, stamps, primary, delay):
    options = previous.candidates(d, pairs[d.i], poses)
    # The three-band study arm does not supply R43's distinct selector.
    prior = previous.select(options, [])["distinct"]
    origin = "distinct" if prior is not None else "enter" if d.reason == "enter" else "linked"
    base = prior.estimate if prior is not None else d.lines["inward"]
    peak = predict(primary[d.i], poses, d.i, d.t) if origin == "linked" else None
    if peak is not None and base is not None and peak.gap >= base-EPS:
      peak = None
    yield Observation(d.t, d.i, origin, d.lines["face"], base, peak)


def sweep(signal, masks, peaks, grids, poses, stamps):
  """Build tracks from scratch per fault. All methods see identical delivered observations."""
  fields = previous.images.masks.unpack(signal, masks["masks"])
  if int(signal["frames"]) != len(stamps) or len(fields) != int(masks["samples"]):
    raise ValueError("Inconsistent exposure manifest")
  pair = previous.unpack(peaks, fields, "pair")
  for width, phase in FAULTS:
    live = drop(stamps, width, phase)
    primary = dict(previous.ref.anchors(grids, poses, live))
    pairs = previous.history(pair, poses, live)
    for delay in previous.station.DELAYS if width == 0 else (5,):
      observed = {}
      for r in forecast(signal, fields, poses, live, primary, pairs, delay):
        if live[r.t-delay] != r.i or r.t in observed:
          raise ValueError("Receipt time inconsistent with delivered frames")
        observed[r.t] = r
      if len(observed) != np.count_nonzero(live[1:len(live)-delay] > 0):
        raise ValueError("Unexpected number of receipts")
      yield (delay, width, phase), observed
