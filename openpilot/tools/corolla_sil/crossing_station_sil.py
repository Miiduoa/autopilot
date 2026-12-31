"""Pair five anonymous range strategies in the unmodified synthetic 25 s desktop loop."""
from dataclasses import replace

import numpy as np

from openpilot.tools.corolla_sil import crossing_body as b, crossing_body_sil as sil, crossing_corridor as corridor
from openpilot.tools.corolla_sil import crossing_corridor_finish as finish, crossing_rays as rays, crossing_station as station
from openpilot.tools.corolla_sil import moving_replay as replay
from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual

OFFSETS = (240, 300, 540, 720, 900)
STARTS = (0, 115, 125, 135, 145)
GRID = tuple(f"z{z}_{t}" for z in OFFSETS for t in STARTS)
CLEAR = ("edge", "return", "flash", "echo")
STRESS = ("low", "lost", "blank", "late", "plus", "minus")
CASES = (*GRID, *CLEAR, *STRESS)
EMPTY = station.Sample(b.Frame(rays.Evidence()))


def shifted(world, path):
  """Change the second trajectory for rendering and for scoring, never the policy."""
  gt = world.scene.gt.copy()
  gt[gt[:, 1] == 2, 6] = path
  frames = tuple((a, replace(z, left=x-.3, right=x+.3)) for (a, z), x in zip(world.frames, path, strict=True))
  return rays.World(replace(world.scene, gt=gt, gps_gt=gt.copy()), frames)


def create(name):
  if name not in CASES:
    raise ValueError("Unknown challenge")
  key = name if name in GRID else "z540_0" if name in CLEAR else finish.NAME
  sensor = corridor.Sweep(key, True)
  if name in ("edge", "return"):
    t = np.arange(b.N)
    path = np.interp(t, [115, 133, 148, 166], [-4.8, -2.1, -2.1, -4.8 if name == "return" else -2.1])
    sensor.world = shifted(sensor.world, path)
    sensor.image = list(sensor.world.frames)
    sensor.surface = sensor.image.copy()
  if name in ("flash", "echo"):
    for i in range(145, 146 if name == "flash" else 152):
      a, z = sensor.world.frames[i]
      sensor.surface[i] = sensor.image[i] = (a, replace(z, left=-.30, right=.30))
  if name == "low":
    for i, (a, z) in enumerate(sensor.world.frames):
      sensor.surface[i] = sensor.image[i] = (a, replace(z, height=.20))
  if name in ("lost", "blank", "late"):
    for i in range(120 if name == "lost" else 150, b.N):
      sensor.surface[i] = sensor.image[i] = () if name == "blank" else None
  return sensor


class Sensor:
  def __init__(self, name, cache):
    self.name, self.cache = name, cache
    self.raw = create(name)
    self.scene = finish.Continued(self.raw).scene

  def capture(self, i, travel):
    j = min(i, b.N-1)
    img, scan = self.raw.image[j], self.raw.surface[j]
    bias = ({"plus": 1., "minus": -1.}.get(self.name, 0.) if i >= 130 else 0.)
    key = travel, img, scan, bias
    if key not in self.cache:
      frame = self.raw.capture(j, travel)
      optical, n = station.stereo(self.raw.camera, img, travel, bias)
      if n != frame.camera.count:
        raise ValueError("Camera mask changed")
      self.cache[key] = station.Sample(frame, optical, station.planar(scan, travel, bias))
    return self.cache[key]


class Live(Selection):
  def __init__(self, sensor, mode, delay):
    super().__init__(Virtual(((),)*(finish.END+1), False))
    self.sensor, self.delay = sensor, delay
    self.positions = station.Positions(mode, delay)
    self.samples, self.sent, self.path = [], [], []

  def at(self, tick, distance):
    if tick != self.tick:
      raise ValueError("Skipped tick")
    self.tick += 1
    self.path.append(distance)
    if not tick % 2:
      i = tick//2
      self.samples.append(self.sensor.capture(i, distance))
      data = self.samples[i-self.delay] if i >= self.delay else EMPTY
      self.sent.append(self.positions.step(data))
    return self.sent[-1]


def simulate(sensor, plant, mode, delay):
  live = Live(sensor, mode, delay)

  def factory(plan, speed, car):
    loop = replay.Replay(plan, speed, car)
    loop.selection = live
    return loop

  _, result, log = replay.execute(sensor.scene, live.plan, plant, loop_factory=factory)
  if any(d.candidates != live.sent[i//2] for i, d in enumerate(log)):
    raise ValueError("Replay inputs diverged")
  return live, (result, [d.line for d in log])


def lookup(sensor, mode, delay, archive):
  indices = list(range(len(archive)))
  live = Live(sensor, mode, delay)
  for tick in range(2*finish.END+1):
    if not indices:
      return None
    x = archive[indices[0]][0].cols["x"][tick*5]
    choice = min((z for z in live.at(tick, x) if z > x), default=None)
    indices = [j for j in indices if archive[j][1][tick] == choice]
  return (indices[0], live) if indices else None


def audit(live, result, applied, mode, delay):
  np.testing.assert_array_equal(live.path, result.cols["x"][::5])
  original = sil.audit([f.original for f in live.samples], "margin", delay)
  for i, flag in enumerate(original):
    start = 0 if mode in ("retain", "memory") else i-delay
    seen = live.samples[max(0, start):max(0, i-delay+1)]
    extras = {f.optical for f in seen} if mode != "fixed" else set()
    if mode in ("spread", "memory"):
      extras.update(f.corners for f in seen)
    extras.discard(None)
    expected = ((rays.LINE,) if flag else ())+tuple(sorted(extras))
    if expected != live.sent[i]:
      raise ValueError("History mismatch")
    for j in range(i*2, min(i*2+2, len(live.path))):
      if min((z for z in expected if z > live.path[j]), default=None) != applied[j]:
        raise ValueError("Admissibility mismatch")


def batch(pair):
  plant, delay = pair
  cache, archive, records = {}, [], {}
  for name in CASES:
    sensor = Sensor(name, cache)
    for mode in station.MODES:
      match = lookup(sensor, mode, delay, archive)
      if match is None:
        live, trace = simulate(sensor, plant, mode, delay)
        index = len(archive)
        archive.append(trace)
        print(plant, delay, index+1, name, mode, flush=True)
      else:
        index, live = match
      audit(live, *archive[index], mode, delay)
      records[name, mode] = index, live.samples, live.sent
  return plant, delay, archive, records
