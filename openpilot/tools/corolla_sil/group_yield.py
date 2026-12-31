"""Offline two-person crossing experiment. Track association receives only anonymous measurements."""
from collections import deque
from dataclasses import dataclass, field, replace

from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import PARAM
from openpilot.tools.corolla_sil.junction import TURN, JunctionLoop, forecast, inputs, validate_replay
from openpilot.tools.corolla_sil.junction_nav import JunctionNav
from openpilot.tools.corolla_sil.sim import Result, isolated_params
from openpilot.tools.corolla_sil.yield_trials import check_straight
from openpilot.tools.corolla_sil.yielding import DURATION, FRAME, PERSON, SIGNALS, Camera, CrossingGate, Motion, Reading

METHODS = ("nearest", "tracks", "projected")
APPROACH = inputs(SIGNALS["green"], "right")
MAX_GAP_MS = 500
PROJECTED_GAP_MS = 1250
Pair = tuple[Camera, Camera]


@dataclass(frozen=True)
class RangeCamera(Camera):
  bias_x: float = 0.

  def sample(self, ms: int, x: float) -> Reading | None:
    # Perturb the range estimate, never the physical line of sight.
    obs = super().sample(ms, x)
    return replace(obs, near=obs.near + self.bias_x) if obs is not None else None


@dataclass(frozen=True)
class Trial:
  name: str
  truth: tuple[Motion, ...]
  cameras: Pair


def trials() -> tuple[Trial, ...]:
  # Stagger the two walking paths by one metre along the approach.
  a = Motion(PERSON, 5.75)
  b = Motion(replace(PERSON, station=36.5), 7.5, side=1)
  stopped = replace(b, stop=0.)
  later = replace(b, center=12.)
  curb = replace(b, stop=1.5)
  gap = Camera(b, blackout=(6300, 30000))
  empty = Camera(None)
  edge = replace(b, stop=1.18)
  parallel = replace(b, center=a.center, side=a.side)

  def swap(name: str, offset: float, reveal_ms: int) -> Trial:
    # B disappears before reaching the center. Only the departing A is then seen.
    cameras = (RangeCamera(a, blackout=(0, reveal_ms), bias_x=-offset),
               RangeCamera(b, blackout=(6300, 30000), bias_x=offset))
    return Trial(name, (a, stopped), cameras)

  def pair(name: str, other: Motion, camera: Camera | None = None) -> Trial:
    return Trial(name, (a, other), (Camera(a), camera or Camera(other)))

  return (
    Trial("empty", (), (empty, empty)),
    Trial("one", (a,), (Camera(a), empty)),
    Trial("empty_phantom", (), (Camera(a), empty)),
    pair("opposite", b),
    pair("following", replace(b, side=-1)),
    pair("standing", stopped),
    pair("brief_gap", b, Camera(b, blackout=(6300, 6700))),
    pair("long_gap", b, Camera(b, blackout=(6300, 7300))),
    # The measurement stream is identical until the end in these three trials.
    pair("lost_standing", stopped, gap),
    pair("lost_moving", b, gap),
    Trial("lost_phantom", (a,), (Camera(a), gap)),
    pair("curb", curb),
    pair("curb_bias", curb, Camera(curb, bias_y=-.5)),
    pair("second_wave", later),
    pair("early_reveal", later, Camera(later, blackout=(0, 8500))),
    pair("late_reveal", later, Camera(later, blackout=(0, 10500))),
    pair("at_line", later, Camera(later, blackout=(0, 11600))),
    pair("miss", later, empty),
    Trial("phantom", (a,), (Camera(a), Camera(later))),
    pair("edge", edge),
    pair("edge_bias", edge, Camera(edge, bias_y=.28)),
    swap("swap_32", .32, 6700),
    swap("swap_33", .33, 6700),
    swap("swap_33_early", .33, 6600),
    swap("swap_33_late", .33, 6800),
    # Indistinguishable transverse motion can defeat even a velocity check.
    Trial("parallel_swap", (replace(a, stop=0.), parallel),
          (RangeCamera(a, blackout=(5300, 30000), bias_x=-.33), RangeCamera(parallel, blackout=(0, 5500), bias_x=.33))),
    # Swap which person stops and disappears.
    Trial("first_lost_standing", (replace(a, stop=0.), b), (Camera(a, blackout=(5300, 30000)), Camera(b))),
    Trial("first_lost_moving", (a, b), (Camera(a, blackout=(5300, 30000)), Camera(b))),
  )


@dataclass
class Track:
  last: Reading
  gate: CrossingGate = field(default_factory=lambda: CrossingGate("predict"))
  vy: float | None = None


class GroupGate:
  """Compare one history for the nearest lateral target vs gated nearest-neighbour tracks."""
  def __init__(self, method: str):
    if method not in (*METHODS, "refit"):
      raise ValueError(method)
    self.method = method
    self.projected = method in ("projected", "refit")
    self.max_gap_ms = PROJECTED_GAP_MS if self.projected else MAX_GAP_MS
    self.single = CrossingGate("predict")
    self.tracks: list[Track] = []
    self.next_ms = 0

  def update(self, ms: int, readings: tuple[Reading, ...], x: float, v: float) -> list[float]:
    if ms != self.next_ms or any(r.ms != ms for r in readings):
      raise ValueError("Expected sequential, synchronized captures")
    self.next_ms += FRAME
    obs = sorted(readings, key=lambda r: (abs(r.y), r.near, r.y, r.bound))
    if self.method == "nearest":
      hold = self.single.update(obs[0] if obs else None, x, v)
      return [] if hold is None else [hold]

    # Each detection and track can participate in at most one match. Retain
    # an unresolved hold after loss, but never associate across a long gap.
    candidates = []
    for i, track in enumerate(self.tracks):
      p = track.last
      dt = ms - p.ms
      if dt > self.max_gap_ms:
        continue
      for j, r in enumerate(obs):
        dx, dy = r.near - p.near, r.y - p.y
        if self.projected and dt > FRAME:
          # After a gap, require consistency with the last measured velocity.
          if track.vy is None or abs(dy - track.vy * dt / 1000.) > .15:
            continue
        if abs(dx) <= .35 and abs(dy) <= .15 + 3. * dt / 1000.:
          candidates.append((dx ** 2 + dy ** 2, i, j))
    used: set[int] = set()
    matches: dict[int, Reading] = {}
    for _, i, j in sorted(candidates):
      if i not in matches and j not in used:
        matches[i] = obs[j]
        used.add(j)
    for j, r in enumerate(obs):
      if j not in used:
        matches[len(self.tracks)] = r
        self.tracks.append(Track(r))
    holds: list[float] = []
    for i, track in enumerate(self.tracks):
      point = matches.get(i)
      if point is not None:
        dt = point.ms - track.last.ms
        vy = (point.y - track.last.y) * 1000. / FRAME if dt == FRAME else None
        # Experimental refit after one or two missing frames. Association
        # must already have succeeded with the projected position check.
        if self.method == "refit" and FRAME < dt <= 3 * FRAME and track.vy is not None:
          estimate = (point.y - track.last.y) * 1000. / dt
          if abs(estimate - track.vy) <= .2 and abs(point.near - track.last.near) <= .05:
            vy = estimate
        track.vy = vy
        track.last = point
      hold = track.gate.update(point, x, v)
      if hold is not None:
        holds.append(hold)
    self.tracks = [tr for tr in self.tracks if tr.gate.hold is not None or ms - tr.last.ms <= self.max_gap_ms]
    return holds


@dataclass(frozen=True)
class Event:
  ms: int
  visible_a: bool
  visible_b: bool
  holds: int
  changed: bool


class GroupLoop(JunctionLoop):
  def __init__(self, plant: str, nav: JunctionNav, cameras: Pair, method: str):
    super().__init__(APPROACH, plant, "pace", nav)
    self.cameras = cameras
    self.delay = cameras[0].delay_ms
    if self.delay != cameras[1].delay_ms:
      raise ValueError("Requires a single camera clock")
    self.gate = GroupGate(method)
    self.pending: deque[tuple[int, tuple[Reading | None, ...], float, float]] = deque()
    self.events: list[Event] = []

  def _forecast(self, t: float, v: float, a: float, waiting: bool) -> tuple[float, bool]:
    prior = super()._forecast(t, v, a, waiting)
    ms = round(t * 1000)
    x = self.car.plant.x
    self.pending.append((ms, tuple(camera.sample(ms, x) for camera in self.cameras), x, v))
    if ms < self.delay:
      return prior
    capture, samples, position, speed = self.pending.popleft()
    if ms != capture + self.delay:
      raise ValueError("Unexpected delivery delay")
    holds = self.gate.update(capture, tuple(s for s in samples if s is not None), position, speed)
    near = min((edge for edge in holds if x < edge), default=None)
    decision = prior
    if near is not None:
      boundary = max(x + .01, min(self.obs.line, near))
      braking, stop = forecast(x, v, a, boundary, True, self.evidence.last)
      decision = min(prior[0], braking), prior[1] or stop
    self.events.append(Event(ms, samples[0] is not None, samples[1] is not None, len(holds), decision != prior))
    return decision


def replay(plant: str, cameras: Pair, method: str, *, duration: float = DURATION) -> tuple[GroupLoop, Result]:
  with isolated_params(), JunctionNav(APPROACH.route, TURN) as nav:
    Params().put_bool(PARAM, True, block=True)
    loop = GroupLoop(plant, nav, cameras, method)
    loop.sc.duration = duration
    result = loop.run()
  validate_replay(loop, result)
  check_straight(float(loop.CP.steerActuatorDelay), result)
  return loop, result
