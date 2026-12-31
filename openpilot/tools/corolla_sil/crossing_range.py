"""Desktop approach to a stationary pedestrian with and without a cruise lead-in."""
from dataclasses import dataclass
from itertools import product
import math

from openpilot.tools.corolla_sil import crossing_rays as rays, moving_replay as replay
from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual

PRE = 30  # 10 Hz samples before the exercise when cruise is already active
GAPS = (17, 18, 19, 20, 21, 22, 24)


@dataclass(frozen=True)
class Case:
  plant: str
  pre: int
  gap: int
  source: str
  delay: int

  def __post_init__(self):
    if (not all(type(i) is int for i in (self.pre, self.gap, self.delay)) or self.plant not in replay.PLANTS or
        self.pre not in (0, PRE) or self.gap not in GAPS or self.source not in ("rays", "ideal") or
        self.delay not in (0, 2, 5) or (self.source == "rays" and not self.delay)):
      raise ValueError("Unknown desktop approach")


def grid():
  for plant, delay in product(replay.PLANTS, (2, 5)):
    yield Case(plant, 0, 18, "rays", delay)
    yield Case(plant, PRE, 18, "rays", delay)
    yield Case(plant, PRE, 24, "rays", delay)
    yield Case(plant, 0, 24, "ideal", delay)
    for gap in GAPS:
      yield Case(plant, PRE, gap, "ideal", delay)
  for plant, pre in product(replay.PLANTS, (0, PRE)):
    yield Case(plant, pre, 18, "ideal", 0)


class Approach(Selection):
  """Use the same camera and crossing in translated coordinates, or an unconditional synthetic alert."""
  def __init__(self, case):
    super().__init__(Virtual(((),)*(rays.N+case.pre), False))
    self.case = case
    self.camera = rays.Camera(10)
    self.gate = rays.Gate("wide")
    self.boxes = rays.world("stay", 30).frames[0]
    self.line = None
    self.frames, self.on = [], []

  def at(self, tick, distance):
    if tick != self.tick or tick//2 >= len(self.plan) or not math.isfinite(distance) or distance < 0.:
      raise ValueError("Bad motion or perception clock")
    self.tick += 1
    i = tick//2-self.case.pre
    if i < 0:
      return ()
    if i == 0 and tick % 2 == 0:
      self.line = distance+self.case.gap
    if self.line is None:
      raise ValueError("Missing entry")
    if tick % 2 == 0:
      frame = (self.camera.observe(self.boxes, rays.LINE-(self.line-distance))
               if self.case.source == "rays" else rays.Evidence(count=3))
      self.frames.append(frame)
      received = self.frames[i-self.case.delay] if i >= self.case.delay else rays.Evidence()
      self.on.append(self.gate.receive(received))
    return (self.line,) if self.on[-1] else ()


def capture(case):
  with replay.isolated_params():
    observer = Approach(case)
    loop = replay.Replay(observer.plan, 30./3.6, case.plant)
    loop.selection = observer
    result = loop.run()
  replay.validate(result)
  return result, loop.log, observer.frames, observer.on
