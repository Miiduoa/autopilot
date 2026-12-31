"""Desktop-only crossing observations for the synthetic junction model.

The observer emits timestamped center positions with assumed dimensions.
Only the separate evaluator knows whether a track is real or a false alarm.
"""
import math
from collections import deque
from dataclasses import dataclass, replace

from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import PARAM
from openpilot.tools.corolla_sil.junction import CASES, TURN, Inputs, JunctionLoop, forecast, inputs, validate_replay
from openpilot.tools.corolla_sil.junction_conflicts import ACTORS, Actor
from openpilot.tools.corolla_sil.junction_nav import JunctionNav
from openpilot.tools.corolla_sil.route_turns import VEHICLE_WIDTH
from openpilot.tools.corolla_sil.sim import Result, isolated_params

FRAME = round(DT_MDL * 1000)
DURATION = 20.
METHODS = ("inside", "predict")
SIGNALS = {case.name: case for case in CASES}
PERSON, CAR = ACTORS


@dataclass(frozen=True)
class Motion:
  actor: Actor
  center: float  # hypothetical time at lane center without interruption
  side: int = -1  # initially on right
  stop: float | None = None  # distance short of center where motion ends

  def y(self, t: float) -> float:
    remaining = self.actor.speed * (self.center - t)
    return self.side * (max(remaining, self.stop) if self.stop is not None else remaining)


@dataclass(frozen=True)
class Reading:
  ms: int
  near: float  # observed crossing's near edge relative to the initial bumper, using exact odometry
  y: float
  bound: float  # overlap half-width along y


@dataclass(frozen=True)
class Camera:
  source: Motion | None
  delay_ms: int = 150
  van: bool = False
  blackout: tuple[int, int] = (0, 0)
  bias_y: float = 0.
  fov_deg: float = 120.

  def __post_init__(self):
    if self.delay_ms < 0 or self.delay_ms % FRAME:
      raise ValueError("Use an integer number of model frames")
    if not 0. < self.fov_deg < 180.:
      raise ValueError("Expected a finite forward field of view")

  def sample(self, ms: int, x: float) -> Reading | None:
    if self.source is None or self.blackout[0] <= ms < self.blackout[1]:
      return None
    y = self.source.y(ms / 1000.)
    actor = self.source.actor
    distance = actor.station - x + 1.5
    if distance <= 0. or abs(y) > distance * math.tan(math.radians(self.fov_deg / 2.)):
      return None
    if self.van:
      # Center ray vs van on actor's initial side, 1 m before its crossing.
      depth = self.source.side * y
      near = max(0., distance - 5.5) / distance
      far = (distance - 1.) / distance
      if depth * far >= 1.55 and depth * near <= 3.55:
        return None
    return Reading(ms, actor.station - actor.width / 2., y + self.bias_y, (VEHICLE_WIDTH + actor.length) / 2.)


@dataclass(frozen=True)
class Scene:
  name: str
  signal: str
  truth: Motion | None
  camera: Camera

  @property
  def approach(self) -> Inputs:
    return inputs(SIGNALS[self.signal], "right")


def scenes() -> tuple[Scene, ...]:
  walker = Motion(PERSON, 5.75)
  vehicle = Motion(CAR, 5.75)
  stop = replace(walker, stop=0.)
  curb = replace(walker, stop=1.5)
  return (
    Scene("empty", "green", None, Camera(None)),
    Scene("pedestrian", "green", walker, Camera(walker)),
    Scene("vehicle", "green", vehicle, Camera(vehicle)),
    Scene("wrong_green_person", "wrong_green", walker, Camera(walker)),
    Scene("wrong_green_car", "wrong_green", vehicle, Camera(vehicle)),
    Scene("blocked_person", "green", walker, Camera(walker, van=True)),
    Scene("blocked_car", "green", vehicle, Camera(vehicle, van=True)),
    Scene("late_delivery", "green", vehicle, Camera(vehicle, delay_ms=350, van=True)),
    Scene("brief_loss", "green", walker, Camera(walker, blackout=(2000, 5000))),
    Scene("miss", "green", walker, Camera(None)),
    Scene("phantom", "green", None, Camera(walker)),
    Scene("curb", "green", curb, Camera(curb)),
    Scene("curb_bias", "green", curb, Camera(curb, bias_y=.5)),
    Scene("standing", "green", stop, Camera(stop)),
    Scene("standing_lost", "green", stop, Camera(stop, blackout=(5000, 30000))),
    Scene("early_person", "green", Motion(PERSON, 2.), Camera(Motion(PERSON, 2.))),
    Scene("early_car", "green", Motion(CAR, 3.), Camera(Motion(CAR, 3.))),
    Scene("other_side", "green", Motion(CAR, 6., 1), Camera(Motion(CAR, 6., 1))),
    Scene("late_person", "green", Motion(PERSON, 7.25), Camera(Motion(PERSON, 7.25))),
    Scene("late_car", "green", Motion(CAR, 7.25), Camera(Motion(CAR, 7.25))),
    Scene("line_far_person", "line_far", Motion(PERSON, 8.75), Camera(Motion(PERSON, 8.75))),
    Scene("line_far_car", "line_far", Motion(CAR, 8.75), Camera(Motion(CAR, 8.75))),
    Scene("normal_red", "red", walker, Camera(walker)),
    Scene("after_green", "red", Motion(PERSON, 14.75), Camera(Motion(PERSON, 14.75))),
    Scene("hidden_person", "green", walker, Camera(walker, blackout=(0, 3500))),
    Scene("hidden_car", "green", vehicle, Camera(vehicle, blackout=(0, 3500))),
    Scene("at_line_person", "green", walker, Camera(walker, blackout=(0, 5000))),
    Scene("at_line_car", "green", vehicle, Camera(vehicle, blackout=(0, 5000))),
  )


class CrossingGate:
  """Ablation on delayed measurements. No access to motion, scenario or true signal."""
  def __init__(self, method: str, *, horizon: float = 4.):
    if method not in METHODS:
      raise ValueError(method)
    if not math.isfinite(horizon) or horizon <= 0.:
      raise ValueError("Expected a positive finite prediction horizon")
    self.horizon = horizon
    self.method = method
    self.history: deque[Reading] = deque(maxlen=3)
    self.hold: float | None = None
    self.clear_since: int | None = None
    self.previous_side = 0

  def update(self, obs: Reading | None, x: float, v: float) -> float | None:
    if self.method == "inside":
      return obs.near if obs is not None and abs(obs.y) <= obs.bound else None

    if obs is None:
      self.history.clear()
      self.clear_since = None
      return self.hold
    if self.history and obs.ms != self.history[-1].ms + FRAME:
      raise ValueError("Missing frames must be explicit")
    self.history.append(obs)
    conflict = abs(obs.y) <= obs.bound
    if not conflict and len(self.history) == 3:
      # Fit a constant lateral rate over 100 ms. Both predicted times are
      # relative to capture, so use the ego travel at the same instant.
      vy = (obs.y - self.history[0].y) * 1000. / (obs.ms - self.history[0].ms)
      if obs.y * vy < 0.:
        enter = (abs(obs.y) - obs.bound) / abs(vy)
        leave = (abs(obs.y) + obs.bound) / abs(vy)
        earliest = max(0., obs.near - x) / max(v, 30. / 3.6)
        conflict = enter <= self.horizon and leave >= earliest

    if conflict:
      self.hold = obs.near
    side = 1 if obs.y > 0. else -1
    if conflict or abs(obs.y) < obs.bound + .25 or len(self.history) < 3:
      self.clear_since = None
    elif self.clear_since is None or self.previous_side != side:
      self.clear_since = obs.ms
    elif obs.ms - self.clear_since >= 400:
      self.hold = None
    self.previous_side = side
    return self.hold


class YieldLoop(JunctionLoop):
  def __init__(self, approach: Inputs, plant: str, nav: JunctionNav, camera: Camera, method: str, *, horizon: float = 4.):
    super().__init__(approach, plant, "pace", nav)
    self.sc.duration = DURATION
    self.camera = camera
    self.gate = CrossingGate(method, horizon=horizon)
    self.pending: deque[tuple[Reading | None, float, float]] = deque()
    self.captures: list[int] = []
    self.delivered: list[int] = []
    self.flagged: list[int] = []
    self.yielding: list[int] = []
    self.changed: list[int] = []
    self.frame_ms = 0

  def _forecast(self, t: float, v: float, a: float, waiting: bool) -> tuple[float, bool]:
    prior = super()._forecast(t, v, a, waiting)
    ms = round(t * 1000)
    if ms != self.frame_ms:
      raise ValueError("Expected sequential model frames")
    self.frame_ms += FRAME
    x = self.car.plant.x
    reading = self.camera.sample(ms, x)
    if reading is not None:
      self.captures.append(ms)
    self.pending.append((reading, x, v))
    if ms < self.camera.delay_ms:
      return prior
    delivered, position, speed = self.pending.popleft()
    if delivered is not None:
      self.delivered.append(ms)
    near = self.gate.update(delivered, position, speed)
    if near is None:
      return prior
    self.flagged.append(ms)
    if x >= near:
      return prior
    self.yielding.append(ms)
    # Retain the original stop profile. Re-evaluate an observed conflict
    # even if a late measurement arrives after the perceived stop line.
    boundary = max(x + .01, min(self.obs.line, near))
    braking, stop = forecast(x, v, a, boundary, True, self.evidence.last)
    decision = min(prior[0], braking), prior[1] or stop
    if decision != prior:
      self.changed.append(ms)
    return decision


def replay(approach: Inputs, plant: str, camera: Camera, method: str, *, duration: float = DURATION,
           horizon: float = 4.) -> tuple[YieldLoop, Result]:
  with isolated_params(), JunctionNav(approach.route, TURN) as nav:
    Params().put_bool(PARAM, True, block=True)
    loop = YieldLoop(approach, plant, nav, camera, method, horizon=horizon)
    loop.sc.duration = duration
    result = loop.run()
  validate_replay(loop, result)
  return loop, result
