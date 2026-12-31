"""Desktop-only, causal evidence for or against an anonymous nearer lateral depth competing with a central depth."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import parallax_conflict_images as images, parallax_layers_gate as gate, parallax_motion as pm
from openpilot.tools.corolla_sil import parallax_station as ps, parallax_station_broad as prior

AGE = 3
METHODS = ("face", "linked", "gated", "outer", "overlap", "unsigned", "fresh", "inward")


@dataclass(frozen=True)
class Anchor:
  key: int
  tick: int
  world: np.ndarray
  velocity: np.ndarray

  def moved(self, pose, now):
    """Propagate a fitted peak in the local world, then transform to camera 0."""
    if now < self.tick:
      raise ValueError("Future observation")
    return (self.world+(now-self.tick)*.1*self.velocity-pose[:3, 3]) @ pose[:3, :3]


@dataclass(frozen=True)
class Witness:
  key: int
  age: int
  col: float
  x: float
  z: float
  vx: float
  at: float
  depth: float
  paired: bool
  entering: bool


@dataclass(frozen=True)
class Decision:
  t: int
  i: int
  lines: dict
  reason: str
  witness: Witness | None

  @property
  def conflict(self):
    """A side-only measurement, or two disjoint ±.75 m comparison intervals. This never changes the selected depth."""
    if self.reason == "base":
      return "base"
    if self.lines["linked"] is None:
      return "single"
    return "separate" if self.lines["linked"]-self.lines["outer"] > 1.5+ps.EPS else "tied"


def compare(track, xs, side, gap, source, delivery, i, t):
  """Same-time volume overlap and a constant-velocity projection to the actual receipt, never beyond."""
  if not (0 <= i-track.tick <= AGE and 0 <= t-i <= max(ps.DELAYS)+1 and 0 < gap and 2.5 <= side < 7.5):
    raise ValueError("Invalid comparison age or depth")
  x, _, z = track.moved(source, i)
  at, _, depth = track.moved(delivery, t)
  vx = float(track.velocity @ source[:3, 0])
  if not np.isfinite([x, z, vx, at, depth]).all() or not len(xs) or not np.isfinite(xs).all():
    raise ValueError("Invalid track projection")
  col = float(xs[abs(xs-x).argmin()])
  if abs(z-(side+.5)) >= 1.-ps.EPS:
    return None
  paired = abs(x-col) < .4-ps.EPS
  speed = -np.sign(x)*vx
  entering = (abs(x) > pm.WIDTH+ps.EPS and speed >= .45-ps.EPS and abs(at) <= pm.WIDTH+ps.EPS
              and depth > ps.BUMPER+.5 and abs(depth-.5-ps.BUMPER-gap) < 1.-ps.EPS)
  return Witness(track.key, i-track.tick, col, float(x), float(z), vx, float(at), float(depth), bool(paired), bool(entering))


def resolve(t, i, lines, witnesses):
  """For a closer live side measurement, compare four gates against always taking that measurement."""
  near, core = lines["gated"], lines["linked"]
  if near is None or (core is not None and near >= core):
    raise ValueError("No competing measurement")
  paired = [w for w in witnesses if w.paired]
  closing = [w for w in paired if w.entering]
  estimates = dict(lines, outer=near, overlap=near if paired else core, unsigned=near if any(w.entering for w in witnesses) else core,
                   fresh=near if any(not w.age for w in closing) else core, inward=near if closing else core)
  reason = "enter" if closing else "motion" if paired else "lateral" if witnesses else "depth"
  sample = min(closing or paired or witnesses, key=lambda w: (w.age, abs(w.col-w.x), w.key), default=None)
  return Decision(t, i, estimates, reason, sample)


def anchors(grids, poses, stamps):
  """Consume only unique matched exposures. Let each skipped frame age tracks but never feed its image."""
  if len(grids) != len(poses) or len(stamps) != len(poses):
    raise ValueError("Expected matching timelines")
  tracker = pm.Tracker()
  active = {}
  missing = np.zeros_like(grids[0])
  for slot, index in enumerate(stamps[1:], start=1):
    if index == -1:
      continue
    if index <= 0 or int(index) != index or not slot-1 <= index <= slot or index < tracker.t:
      raise ValueError("Invalid exposure sequence")
    i = int(index)
    while tracker.t < i:
      tracker.step(missing, poses[tracker.t])
    tracks = tracker.step(grids[i], poses[i])
    active = {key: a for key, a in active.items() if i-a.tick <= AGE}
    for key, point, speed in zip(tracks.ids, tracks.xyz, tracks.velocity, strict=True):
      active[int(key)] = Anchor(int(key), i, point, speed)
    yield i, tuple(active.values())


def candidates(signal, masks, poses, stamps, history, delay):
  """No identities or label coordinates enter the decision. Inconclusive comparisons retain the R40 estimate."""
  for t, i, old in gate.candidates(signal, poses, stamps, delay):
    lines = {k: old[k] for k in METHODS[:3]}
    near, core = old["gated"], old["linked"]
    side = images.isolated(signal, i)
    if side is None or near is None or near == old["checked"] or (core is not None and near >= core):
      yield Decision(t, i, dict(lines, **dict.fromkeys(METHODS[3:], core)), "base", None)
      continue
    measured = prior.transfer(side, np.linalg.inv(poses[t]) @ poses[i])
    if measured is None or abs(measured-near) > ps.EPS or near == old["checked"]:
      raise ValueError("Candidate is not exclusively lateral")
    readings = [compare(tr, masks[i], side, near, poses[i], poses[t], i, t) for tr in history[i]]
    yield resolve(t, i, lines, [w for w in readings if w is not None])
