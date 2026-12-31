"""Receipt-side recovery experiments for a stopped desktop vehicle, never car logic."""
from dataclasses import dataclass, replace

import numpy as np

from openpilot.tools.corolla_sil import camera_pedestrian, lattice, moving_replay, video_eval, view_replay, view_restart, view_stream
from openpilot.tools.corolla_sil.moving_gate import Virtual

POLICIES = ("flag", "any", "agree", "monitor")
FAULTS = ("recover", "silent", "glimpse", "side", "stale", "common", "both_side", "clear", "unmarked")
DURATION = 40
COUNT = 3


def match(first, second):
  """Equal cardinality and a greedy one-to-one match at 0.5 IoU. Both empty also matches."""
  if len(first) != len(second):
    return False
  ids = np.arange(1, 1+len(first))
  return bool((video_eval.associate(first, np.ones(len(first)), ids, second) > 0).all())


@dataclass(frozen=True)
class Receipt:
  stamp: int
  valid: bool
  boxes: int
  other: int
  agrees: bool


def perturb(name, frame, start, p2, primary, secondary):
  """Apply faults to the two synthetic box outputs, never to the evaluation labels."""
  if name not in FAULTS:
    raise ValueError("Unknown sensor fault")
  recovered = start+DURATION
  stamp = frame
  blank = start <= frame < recovered
  a, b = primary, secondary
  if blank:
    a, b = a[:0], b[:0]
  elif frame >= recovered:
    if name in ("common", "stale", "silent", "unmarked") or (name == "glimpse" and frame >= recovered+COUNT):
      a = a[:0]
    if name in ("common", "stale"):
      b = b[:0]
      if name == "stale":
        stamp = recovered-1  # Repeat the final blank with its old timestamp.
    if name in ("side", "both_side"):
      def outside(boxes):
        u = .5*(boxes[:, 0]+boxes[:, 2])
        return boxes[np.abs(u-p2[0, 2]) > .25*p2[0, 0]]
      a = outside(a)
      if name == "both_side":
        b = outside(b)
  packet = Receipt(stamp, not blank or name == "unmarked", len(a), len(b), match(a, b))
  return a, packet


def clear_world(world, cut):
  """Synthetic negative control. End all pedestrian tracks at the same boundary in sensor and both scorers."""
  def without_people(group):
    keep = ~group.pedestrian
    return replace(group, centers=group.centers[keep], axes=group.axes[keep], radius=group.radius[keep],
                   pedestrian=group.pedestrian[keep])

  if not 0 < cut < len(world.actors):
    raise ValueError("Clear control outside recording")
  scene = world.scene
  scene = replace(scene, gt=scene.gt[scene.gt[:, 0] < cut], gps_gt=scene.gps_gt[scene.gps_gt[:, 0] < cut])
  return replace(world, scene=scene, actors=world.actors[:cut]+[without_people(group) for group in world.actors[cut:]])


class Pair:
  """Two grid spacings on the same simulated optics. No assumption of independent errors."""
  def __init__(self, world, fault, start, blind=None):
    if blind is not None and (fault != "common" or type(blind) is not int or blind < 0 or start+DURATION+blind >= len(world.actors)):
      raise ValueError("Expected a finite secondary outage after status recovery")
    self.blind = blind
    self.primary = world.camera
    self.other = lattice.camera(world, 3)
    self.fault, self.start, self.p2 = fault, start, world.p2
    self.receipts: list[Receipt] = []

  def observe(self, scene, transform, min_height, min_fraction):
    primary = self.primary.observe(scene, transform, min_height, min_fraction)
    secondary = self.other.observe(scene, transform, min_height, min_fraction)
    recovered = self.blind is not None and len(self.receipts) >= self.start+DURATION+self.blind
    boxes, packet = perturb("recover" if recovered else self.fault, len(self.receipts), self.start, self.p2, primary.boxes, secondary.boxes)
    self.receipts.append(packet)
    return replace(primary, boxes=boxes)


@dataclass(frozen=True)
class State:
  blocked: bool
  extra: bool
  eligible: bool
  streak: int


class Recovery:
  """A flag can retain a prior line at standstill only. Valid ordinary lines always take precedence."""
  def __init__(self, policy):
    if policy not in POLICIES:
      raise ValueError("Unknown policy")
    self.policy = policy
    self.last_x = self.previous = self.anchor = None
    self.invalid = self.blocked = self.eligible = False
    self.streak = 0

  def step(self, x, ordinary, frame=None, receipt=None):
    if (frame is None) != (receipt is None):
      raise ValueError("An observation needs its expected capture index")
    stopped = self.last_x == x
    if not stopped:
      self.anchor, self.blocked, self.streak = None, False, 0
    if receipt is not None:
      if not receipt.valid and not self.invalid and stopped:
        self.anchor = self.previous
      self.invalid = not receipt.valid
      self.eligible = receipt.valid
      if self.policy != "flag":
        content = receipt.boxes > 0 if self.policy == "any" else receipt.agrees
        self.eligible = receipt.valid and receipt.stamp == frame and content
      if self.anchor is not None:
        self.streak = self.streak+1 if self.eligible else 0
        self.blocked = self.streak < (1 if self.policy == "flag" else COUNT)
        if not self.blocked and self.policy != "monitor":
          self.anchor = None
    self.last_x = x
    self.previous = next((v for v in ordinary if v > x), None)
    extra = self.blocked and self.previous is None and self.anchor is not None and self.anchor > x
    return ((self.anchor,) if extra else ordinary), State(self.blocked, extra, self.eligible, self.streak)


class AuditOverlay(view_stream.LiveSelection):
  def __init__(self, empty, stream, sensor, policy):
    super().__init__(empty, stream)
    self.sensor = sensor
    self.recovery = Recovery(policy)
    self.original = []
    self.states: list[State] = []

  def at(self, tick, distance):
    ordinary = super().at(tick, distance)
    self.original.append(ordinary)
    frame = tick//2-self.stream.delay
    # Read the current delivery once, not the current image or the intervening 20 Hz tick.
    if tick%2 == 0 and frame >= 0:
      answer, state = self.recovery.step(distance, ordinary, frame, self.sensor.receipts[frame])
    else:
      answer, state = self.recovery.step(distance, ordinary)
    self.states.append(state)
    return answer


def run(case, start, fault, policy, *, blind=None):
  world = case.world if fault != "clear" else clear_world(case.world, start+DURATION)
  sensor = Pair(world, fault, start, blind)
  stream = view_stream.Stream(replace(world, camera=sensor), view_replay.PROFILES["live40"], case.delay)
  empty = Virtual(((),)*len(world.actors), False, stopped_hold=12, recheck=True)
  gate = AuditOverlay(empty, stream, sensor, policy)

  def factory(lines, speed, plant):
    replay = moving_replay.Replay(lines, speed, plant)
    replay.selection = gate
    return replay

  metrics, result, log = moving_replay.execute(world.scene, empty, case.plant, loop_factory=factory)
  camera_pedestrian.startup(result.cols["can_valid"], result.cols["enabled"])
  if view_restart.onset(metrics["stop_s"], len(world.actors)) != start:
    raise ValueError("Fault trigger disagrees with observed stop")
  # Check causality of every intervention. The original gate is audited on the actual simulated trajectory.
  raw = []
  anchor = 2*(start+stream.delay)-1
  for i, (original, decision, state) in enumerate(zip(gate.original, log, gate.states, strict=True)):
    x = result.cols["x"][5*i]
    line = next((v for v in original if v > x), None)
    raw.append(replace(decision, candidates=original, line=line))
    if state.extra != (line != decision.line):
      raise ValueError("Unexpected decision modification")
    if state.extra and (i <= anchor or line is not None or decision.line != log[anchor].line or fault == "unmarked"
                        or np.any(result.cols["v_true"][5*anchor:5*i+1] != 0.)):
      raise ValueError("Intervention without a line at continuous standstill")
  if stream.audit(result, raw) != gate.plan:
    raise ValueError("Base history mismatch")
  return (stream, (metrics, result, log)), gate.states
