"""Desktop stereo experiment. Re-fit motion only on current surfaces following an exposure gap. No labels or actuator IO."""
from dataclasses import dataclass, replace

import numpy as np

from openpilot.tools.corolla_sil import parallax_conflict as lateral, parallax_motion as motion, parallax_return as middle
from openpilot.tools.corolla_sil import parallax_stress as old

METHODS = ("gap", "single", "mixed", "prefer")
EPS = old.EPS


@dataclass(frozen=True)
class Surfaces:
  tall: np.ndarray
  pair: np.ndarray


@dataclass(frozen=True)
class Fit:
  velocity: np.ndarray
  points: str  # latest first, 3 for a full column, 2 for an adjacent-band peak, - for no exposure


@dataclass(frozen=True)
class Pick:
  route: str
  x: float
  z: float
  vx: float
  at: float
  points: str
  gap: float


@dataclass(frozen=True)
class Result:
  original: old.Observation
  single: Pick | None
  mixed: Pick | None

  def estimate(self, method):
    if method not in METHODS:
      raise ValueError("Unknown method")
    pick = {"gap": None, "single": self.single, "mixed": self.mixed, "prefer": self.single or self.mixed}[method]
    return self.original.estimate("gap") if pick is None else pick.gap


def surfaces(tall, pair, poses):
  """Per-image feature extraction. No temporal association across undelivered images."""
  if len(tall) != len(poses):
    raise ValueError("Wrong stereo timeline")
  def world(index, grid):
    return motion.peaks(grid) @ poses[index, :3, :3].T + poses[index, :3, 3]
  return {i: Surfaces(world(i, grid), world(i, pair[i]) if i in pair else np.empty((0, 3))) for i, grid in enumerate(tall) if i}


def match(near, far, key, rotation, dt):
  """Reciprocal nearest neighbours within the original tracker ellipse, in common (current camera) axes."""
  if not len(far):
    return None
  def costs(points, p):
    x, _, z = ((points-p) @ rotation).T
    return (x/(.25+.18*dt))**2+(z/.75)**2
  cost = costs(far, near[key])
  idx = int(np.argmin(cost))
  if cost[idx] > 1.+EPS or np.count_nonzero(cost <= cost[idx]+EPS) > 1:
    return None
  reverse = costs(near, far[idx])
  return idx if np.count_nonzero(reverse <= cost[idx]+EPS) == 1 else None


def fit(history: dict[int, Surfaces], axes, i, key, channel, mixed):
  """Walk backwards through supplied exposures. Only an absent exposure permits a longer link."""
  if (channel not in ("pair", "tall") or type(mixed) is not bool or i < motion.HISTORY or not history or
      max(history) != i or min(history) <= i-motion.HISTORY or not 4 <= len(history) < motion.HISTORY):
    raise ValueError("Expected a partial causal window ending at the current exposure")
  now = history[i]
  near = now.pair if channel == "pair" else now.tall
  points = [near[key]]
  ticks = [i]
  ids = ["2" if channel == "pair" else "3"]
  for j in sorted(history, reverse=True)[1:]:
    d = ticks[-1]-j
    frame = history[j]
    options = ((frame.tall, "3"),) if channel == "tall" else ((frame.tall, "3"), (frame.pair, "2")) if mixed else ((frame.pair, "2"),)
    for far, kind in options:
      idx = match(near, far, key, axes, d)
      if idx is not None:
        near, key = far, idx
        ticks.append(j)
        points.append(far[key])
        ids.extend(["-"]*(d-1)+[kind])
        break
    else:
      break
  if len(ticks) < 4 or "-" not in ids:
    return None
  seconds = .1*(np.array(ticks)-np.mean(ticks))
  offsets = np.array(points)-np.mean(points, axis=0)
  velocity = seconds @ offsets/(seconds @ seconds)
  residual = (offsets-seconds[:, None]*velocity) @ axes
  if (not np.isfinite(residual).all() or np.linalg.norm(velocity) > 3.5 or np.max(abs(residual[:, 0])) > .18 or
      np.max(abs(residual[:, 2])) > .50):
    return None
  return Fit(velocity, "".join(ids))


def recover(history, poses, decision, signal, masks, current, mixed):
  """Use original R42, R43, R44 acceptance criteria at the current positions, with a new motion fit."""
  i, t = decision.i, decision.t
  source = poses[i]
  xyz = history[i].pair
  if decision.reason != "base":
    if not np.array_equal(xyz, current.xyz):
      raise ValueError("Changed current adjacent-band measurements")
    results = [fit(history, source[:3, :3], i, key, "pair", mixed) for key in range(len(xyz))]
    v = np.zeros_like(xyz)
    n = np.ones(len(xyz), dtype=int)
    side = middle.images.masks.isolated(signal, i)
    for key, model in enumerate(results):
      if model is None:
        continue
      v[key] = model.velocity
      n[key] = len(model.points.replace("-", ""))
      track = lateral.Anchor(key, i, xyz[key], model.velocity)
      w = lateral.compare(track, masks[i], side, decision.lines["outer"], source, poses[t], i, t)
      if w is not None and w.paired and w.entering:
        return Pick("side", w.x, w.z, w.vx, w.at, model.points, decision.lines["outer"])
    tracks = replace(current, ids=np.arange(len(xyz)), size=n, velocity=v)
    pick = middle.select(middle.candidates(decision, tracks, poses), [])["distinct"]
    if pick is not None:
      model = results[pick.key]
      assert model is not None
      return Pick("middle", pick.x, pick.z, pick.vx, pick.moving_x, model.points, pick.estimate)

  if decision.lines["face"] is None:
    # R44 needs a current full-height peak. A paired (two-band) peak cannot create one.
    cloud = history[i].tall
    local = (cloud-source[:3, 3]) @ np.linalg.inv(source[:3, :3]).T
    moving, fits = [], {}
    for key in np.flatnonzero(abs(local[:, 0]) > old.CENTER+EPS):
      model = fit(history, source[:3, :3], i, key, "tall", False)
      if model is not None:
        fits[key] = model
        moving.append(lateral.Anchor(int(key), i, cloud[key], model.velocity))
    peak = old.predict(moving, poses, i, t)
    if peak is not None:
      return Pick("tall", peak.x, peak.z, peak.vx, peak.at, fits[peak.key].points, peak.gap)
  return None


def forecast(signal, fields, poses, stamps, primary, pairs, delay, clouds):
  """Advance histories only with the exposures consumed by the R44 comparison."""
  observations = old.forecast(signal, fields, poses, stamps, primary, pairs, delay)
  decisions = lateral.candidates(signal, fields, poses, stamps, primary, delay)
  history = {}
  for original, d in zip(observations, decisions, strict=True):
    i = original.i
    if (original.t, i) != (d.t, d.i) or i <= max(history, default=0):
      raise ValueError("Misaligned exposures")
    history = {j: v for j, v in history.items() if i-j < motion.HISTORY}
    history[i] = clouds[i]
    base = original.estimate("gap")
    alternatives: list[Pick | None] = [None, None]
    if (original.origin == "linked" and base == original.distinct and i >= motion.HISTORY and
        4 <= len(history) < motion.HISTORY and (d.reason != "base" or original.face is None)):
      for arm in range(2):
        if arm and d.reason == "base":
          alternatives[1] = alternatives[0]
          break
        pick = recover(history, poses, d, signal, fields, pairs[i], bool(arm))
        if pick is not None and (base is None or pick.gap < base-EPS):
          alternatives[arm] = pick
    yield Result(original, *alternatives)


def sweep(signal, masks, peaks, grids, poses, stamps):
  fields = middle.images.masks.unpack(signal, masks["masks"])
  if int(signal["frames"]) != len(stamps) or len(fields) != int(masks["samples"]):
    raise ValueError("Wrong stereo file")
  pair = middle.unpack(peaks, fields, "pair")
  clouds = surfaces(grids, pair, poses)
  for width, phase in old.FAULTS:
    live = old.drop(stamps, width, phase)
    tall = dict(lateral.anchors(grids, poses, live))
    pairs = middle.history(pair, poses, live)
    for delay in middle.station.DELAYS if width == 0 else (5,):
      observed = {}
      for result in forecast(signal, fields, poses, live, tall, pairs, delay, clouds):
        t, i = result.original.t, result.original.i
        if t in observed or live[t-delay] != i:
          raise ValueError("Repeated or mismatched receipt")
        observed[t] = result
      if len(observed) != np.count_nonzero(live[1:len(live)-delay] > 0):
        raise ValueError("Missing receipt")
      yield (delay, width, phase), observed
