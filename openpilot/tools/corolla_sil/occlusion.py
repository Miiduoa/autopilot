"""PC-only synthetic crossing experiment. Measure capture, delivery and response separately.

The occluder only blocks a line of sight. No image inference, steering, real module
or stock PCS braking is simulated. Ground truth is never a Scenario target.
"""
import argparse
import csv
import math
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from openpilot.common.hardware import PC
from openpilot.common.realtime import DT_MDL
from openpilot.tools.corolla_sil.crossing import EDGE, PLANTS, RADIUS, START, Crossing, Track, contact_time
from openpilot.tools.corolla_sil.sim import ClosedLoop, Result, Scenario, Target, isolated_params
from openpilot.tools.corolla_sil.tracking_noise import NOISE_SD, NoisyTrack

FRAME_MS = round(DT_MDL * 1000)
CAMERA_OFFSET = 1.5  # m behind front bumper, centered
RANGE = 60.0         # m, longitudinal
HORIZON = 9.0        # s after START
DELAYS = (0, 150, 350)
SEEDS = (11, 73)
METHODS = ("raw", "fit", "early_fit", "slope_gate")


@dataclass(frozen=True)
class Scene:
  person: Crossing
  parked: bool = True

  def visible(self, elapsed: float, gap: float) -> bool:
    if elapsed < 0. or not 0. < gap <= RANGE:
      return False
    if not self.parked:
      return True
    # A 4.5 x 2 m opaque van on the pedestrian's starting side, ending
    # 1 m before the crossing. Intersect the camera-to-person-center ray
    # with its longitudinal slab and compare the lateral interval.
    distance = gap + CAMERA_OFFSET
    side = 1 if self.person.y0 > 0. else -1
    depth = side * self.person.y(elapsed)
    near = max(0., distance - 5.5) / distance
    far = (distance - 1.) / distance
    return depth * far < 1.55 or depth * near > 3.55


def scenes() -> dict[str, Scene]:
  p = Crossing("walk_stop", 30, 32., walk_for=3., visible_after=0.)
  curb = replace(p, name="curb_stop", walk_for=1.75)  # stops at -1.50 m
  run = replace(p, name="run_stop", gap=20., vy=3., walk_for=1.2)
  people = [
    Scene(p), Scene(curb), Scene(replace(p, name="open"), False),
    Scene(replace(p, name="left", y0=3.6, vy=-1.2)),
    Scene(replace(p, name="walk_near", gap=24.)),
    Scene(replace(p, name="walk_far", gap=42.)),
    Scene(run), Scene(replace(run, name="run_near", gap=12.)),
    Scene(replace(p, name="urban", kph=50, gap=58.)),
    Scene(replace(p, name="urban_near", kph=50, gap=45.)),
    Scene(replace(p, name="cross_clear", walk_for=6.)),
    Scene(replace(p, name="wait", y0=-1.5, vy=0.)),
    Scene(replace(p, name="miss", missed=True)),
    Scene(replace(p, name="loss", dropout=(1.8, 2.8))),
    Scene(replace(curb, name="curb_loss", dropout=(1.8, 2.8))),
  ]
  return {s.person.name: s for s in people}


class EarlyFit(NoisyTrack):
  """Experimental estimator for comparison only. Use a short history for strong inward motion."""
  def velocity(self, now: float, y: float) -> float:
    fitted = super().velocity(now, y)
    if 3 <= len(self.samples) < 5:
      # Positions must be successively closer to the center and span >= 30 cm.
      t0, y0 = self.samples[0]
      if abs(y0) - abs(y) >= .30 and all(abs(a[1]) > abs(b[1]) for a, b in zip(self.samples, self.samples[1:], strict=False)):
        return (y - y0) / (now - t0)
    return fitted


class SlopeGate(NoisyTrack):
  """Ablation: how often does a slope above the assumed jitter level arrive too late?"""
  def velocity(self, now: float, y: float) -> float:
    slope = super().velocity(now, y)
    if not slope:
      return 0.
    center = sum(t for t, _ in self.samples) / len(self.samples)
    # Standard error for the simulated independent Gaussian perturbations.
    # This is not calibrated for a real tracker or for repeated testing.
    sigma = NOISE_SD / math.sqrt(sum((t - center) ** 2 for t, _ in self.samples))
    return slope if abs(slope) >= 2.5 * sigma else 0.


@dataclass(frozen=True)
class Frame:
  time_ms: int
  observation: tuple[float, float] | None


class Stream:
  """Deliver in capture order after a fixed number of model steps, including missing observations."""
  def __init__(self, delay_ms: int, method: str, seed: int | None):
    if delay_ms < 0 or delay_ms % FRAME_MS or method not in METHODS or (seed is None and method != "raw"):
      raise ValueError("Expected a nonnegative whole-frame delay and a known tracker configuration")
    self.delay_ms = delay_ms
    self.queue: deque[Frame] = deque()
    self.track: Track = Track()
    if seed is not None:
      tracker_cls = {"raw": NoisyTrack, "fit": NoisyTrack, "early_fit": EarlyFit, "slope_gate": SlopeGate}[method]
      self.track = tracker_cls(seed, method != "raw")
    self.next_ms = 0
    self.first_capture_ms: int | None = None
    self.first_delivery_ms: int | None = None

  def update(self, ms: int, obs: tuple[float, float] | None) -> tuple[float, float] | None:
    if ms != self.next_ms:
      raise ValueError("Expected sequential capture timestamps")
    self.next_ms += FRAME_MS
    self.queue.append(Frame(ms, obs))
    if ms < self.delay_ms:
      return None
    frame = self.queue.popleft()
    # Noise and loss are indexed by capture, consuming one pair of draws per
    # frame (including hidden frames). The tracker never gets a newer y value.
    lead = self.track.lead(frame.time_ms / 1000., frame.observation, "retained")
    if self.first_delivery_ms is None and self.track.last is not None:
      self.first_capture_ms = frame.time_ms
      self.first_delivery_ms = ms
    return lead


@dataclass(frozen=True)
class Trial:
  scene: Scene
  plant: str
  delay_ms: int
  method: str = "raw"
  seed: int | None = None


class OcclusionLoop(ClosedLoop):
  def __init__(self, trial: Trial):
    if not PC:
      raise RuntimeError("Desktop simulation only")
    person = trial.scene.person
    super().__init__(Scenario(person.name, START + HORIZON, v0=person.kph / 3.6, set_speed_kph=person.kph), plant=PLANTS[trial.plant])
    self.scene = trial.scene
    self.stream = Stream(trial.delay_ms, trial.method, trial.seed)
    self.crossing_x: float | None = None
    self.visible_ms: int | None = None
    self.target = Target(radar=False, vision_prob=.9, vision_delay=0., vision_range=RANGE)

  def _perceive(self, t: float, v_ego: float, a_ego: float, states: list):
    ms = round((t - START) * 1000)
    if ms >= 0:
      p = self.scene.person
      ego = self.car.plant.x
      if self.crossing_x is None:
        self.crossing_x = ego + p.gap
      elapsed = ms / 1000.
      gap = self.crossing_x - ego
      visible = self.scene.visible(elapsed, gap)
      if visible and self.visible_ms is None:
        self.visible_ms = ms
      # Ideal longitudinal ranging and odometry. Preserve the road coordinate
      # at capture, then account for the vehicle's travel up to delivery.
      obs = (ego + gap, p.y(elapsed)) if visible and p.visible(elapsed) else None
      lead = self.stream.update(ms, obs)
      if lead is not None:
        x, self.target.y = lead
        states = [(self.target, x - ego, 0.)]
    return super()._perceive(t, v_ego, a_ego, states)


def run_trial(trial: Trial) -> tuple[OcclusionLoop, Result]:
  with isolated_params():
    loop = OcclusionLoop(trial)
    r = loop.run()
  if r.blocked_tx or r.can_invalid or r.safety_invalid or r.disengagements or loop.crossing_x is None:
    raise RuntimeError(f"Invalid simulation: {r.summary()}")
  if not np.all(r.cols["enabled"][r.t >= START]) or not np.all((r.cols["accel_cmd"] >= -3.5) & (r.cols["accel_cmd"] <= 2.)):
    raise RuntimeError(f"Inactive or out-of-bounds control: {trial}")
  return loop, r


def score(trial: Trial, loop: OcclusionLoop, r: Result) -> dict:
  p = trial.scene.person
  t, c = r.t - START, r.cols
  x = loop.crossing_x
  assert x is not None
  hit = contact_time(p, t, c["x"], x)
  cutoff = hit if hit is not None else t[-1]
  keep = (t >= 0.) & (t <= cutoff + 1e-9)
  ms = np.rint(t * 1000).astype(int)

  def before_hit(event_ms: int | None) -> int | None:
    return event_ms if event_ms is not None and event_ms <= cutoff * 1000 + 1e-6 else None

  def first(mask: np.ndarray) -> int | None:
    indices = np.flatnonzero(keep & mask)
    return int(ms[indices[0]]) if indices.size else None

  def gap_at(event_ms: int | None) -> float | None:
    return x - RADIUS - float(np.interp(event_ms / 1000., t, c["x"])) if event_ms is not None else None

  visible = before_hit(loop.visible_ms)
  delivered = before_hit(loop.stream.first_delivery_ms)
  lead = first(c["lead_present"] > 0.)
  request = first((c["acc_sent"] > 0.) & (c["cancel_req"] == 0.) & (c["pcm_cmd"] <= -.5))
  braking = first(c["a_true"] <= -.5)
  stopped = hit is None and c["v_true"][-1] <= .05
  peak = max(0., -float(c["a_true"][keep].min()))
  enters = min(p.y0, p.y(HORIZON)) <= EDGE and max(p.y0, p.y(HORIZON)) >= -EDGE
  return {
    "name": p.name, "plant": trial.plant, "kph": p.kph, "gap_m": p.gap, "parked": trial.scene.parked, "delay_ms": trial.delay_ms,
    "method": trial.method, "seed": trial.seed, "visible_ms": visible, "visible_gap_m": gap_at(visible),
    "capture_ms": loop.stream.first_capture_ms if delivered is not None else None, "delivered_ms": delivered,
    "lead_ms": lead, "request_ms": request, "braking_ms": braking, "braking_gap_m": gap_at(braking),
    "contact_s": hit, "impact_kph": None if hit is None else float(np.interp(hit, t, c["v_true"]) * 3.6),
    "peak_decel": peak, "enters_path": enters, "curb_brake": not enters and peak > 1.,
    "end_kph": float(c["v_true"][-1] * 3.6) if hit is None else None,
    "stopped_gap_m": float(x - RADIUS - c["x"][-1]) if stopped else None,
  }


def evaluate(trial: Trial) -> dict:
  return score(trial, *run_trial(trial))


def trials(noise: bool) -> list[Trial]:
  world = scenes()
  if noise:
    names = ("walk_stop", "curb_stop", "run_stop", "urban", "wait", "loss", "curb_loss")
    return [Trial(world[name], plant, 150, method, seed) for name in names for plant in PLANTS for seed in SEEDS for method in METHODS]
  return [Trial(scene, plant, delay) for scene in world.values() for plant in PLANTS for delay in DELAYS]


def approach_trials() -> list[Trial]:
  """Paired sensitivity check only. Alter the initial and cruise speeds before the experiment."""
  world = scenes()
  names = ("walk_stop", "walk_near", "run_stop", "run_near", "urban", "urban_near", "loss", "miss", "curb_stop", "curb_loss")
  return [Trial(replace(s, person=replace(s.person, kph=s.person.kph - 10)), plant, 150)
          for s in (world[n] for n in names) for plant in PLANTS]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  group = parser.add_mutually_exclusive_group()
  group.add_argument("--noise", action="store_true")
  group.add_argument("--approach", action="store_true")
  parser.add_argument("--jobs", type=int, default=4)
  args = parser.parse_args()
  runs = approach_trials() if args.approach else trials(args.noise)
  with ProcessPoolExecutor(args.jobs) as pool, args.csv.open("w", newline="") as f:
    for i, row in enumerate(pool.map(evaluate, runs)):
      if i == 0:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
      writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
