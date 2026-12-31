"""Causal desktop-only lateral motion study using the unmodified 25-second station model."""
from dataclasses import replace

import numpy as np

from openpilot.tools.corolla_sil import crossing_inward as policy, crossing_station_sil as old
from openpilot.tools.corolla_sil import moving_replay as replay
from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual

FAST = ("run24", "run54", "right54", "run90")
SEEN = ("freeze", "reverse", "twitch", "jump")
TRAPS = ("silence", "substitute")
NEW = FAST+SEEN+TRAPS
CASES = old.CASES+NEW
EMPTY = policy.Reading(old.EMPTY, ())
END = old.finish.END


def create(name):
  if name not in NEW:
    return old.create(name)
  offset = 240 if name == "run24" else 900 if name == "run90" else 540
  src = old.create(f"z{offset}_0")
  t = np.arange(old.b.N)
  stand = np.full(old.b.N, -4.8)
  enter = np.clip(.15*(t-115), 0., 4.8)-4.8
  back = np.interp(t, [115, 123, 131], [-4.8, -3.6, -4.8])
  if name in FAST:
    start = 135 if offset == 540 else 145
    path = np.clip(.30*(t-start), 0., 4.8)-4.8
    if name == "right54":
      path *= -1.
  elif name in TRAPS:
    path = enter
  elif name == "freeze":
    path = np.minimum(enter, -3.6)
  else:
    path = back if name == "reverse" else stand
  src.world = old.shifted(src.world, path)
  src.image = list(src.world.frames)
  src.surface = src.image.copy()
  if name == "silence":
    src.surface[124:] = src.image[124:] = [None]*(old.b.N-124)
  if name == "substitute":
    # The nearer pedestrian keeps crossing. Both sources instead show a retreating return.
    src.surface[:] = src.image[:] = list(old.shifted(src.world, back).frames)
  if name in ("twitch", "jump"):
    stop = 136 if name == "twitch" else old.b.N
    for i in range(135, stop):
      a, z = src.surface[i]
      shift = .15 if name == "twitch" else .30
      src.surface[i] = (a, replace(z, left=z.left+shift, right=z.right+shift))
  return src


class Sensor(old.Sensor):
  def __init__(self, name, cache, extra):
    self.name, self.cache, self.extra = name, cache, extra
    self.raw = create(name)
    self.scene = old.finish.Continued(self.raw).scene

  def capture(self, i, travel):
    sample = super().capture(i, travel)
    surface = self.raw.surface[min(i, old.b.N-1)]
    bias = ({"plus": 1., "minus": -1.}.get(self.name, 0.) if i >= 130 else 0.)
    key = surface, travel, bias
    if key not in self.extra:
      self.extra[key] = policy.scan(surface, travel, bias)
    return policy.Reading(sample, self.extra[key])


class Live(Selection):
  def __init__(self, sensor, mode, delay):
    super().__init__(Virtual(((),)*(END+1), False))
    self.sensor, self.delay = sensor, delay
    self.monitor = policy.Monitor(mode, delay)
    self.frames, self.sent, self.x = [], [], []

  def at(self, tick, distance):
    if tick != self.tick:
      raise ValueError("Skipped 20 Hz decision")
    self.tick += 1
    self.x.append(distance)
    if tick % 2 == 0:
      i = tick//2
      self.frames.append(self.sensor.capture(i, distance))
      received = self.frames[i-self.delay] if i >= self.delay else EMPTY
      self.sent.append(self.monitor.step(received))
    return self.sent[-1]


def simulate(sensor, plant, mode, delay):
  live = Live(sensor, mode, delay)

  def factory(plan, speed, car):
    loop = replay.Replay(plan, speed, car)
    loop.selection = live
    return loop

  _, result, log = replay.execute(sensor.scene, live.plan, plant, loop_factory=factory)
  if any(d.candidates != live.sent[i//2] for i, d in enumerate(log)):
    raise ValueError("Replay changed candidate history")
  return live, (result, [d.line for d in log])


def lookup(sensor, mode, delay, archive):
  options = list(range(len(archive)))
  live = Live(sensor, mode, delay)
  for i in range(2*END+1):
    if not options:
      return None
    distance = archive[options[0]][0].cols["x"][i*5]
    selected = min((z for z in live.at(i, distance) if z > distance), default=None)
    options = [j for j in options if archive[j][1][i] == selected]
  return (options[0], live) if options else None


def batch(pair, reuse=()):
  plant, delay = pair
  archive = list(reuse)
  traces, cases, ids, cache, extra = [], {}, {}, {}, {}
  for name in CASES:
    sensor = Sensor(name, cache, extra)
    for mode in policy.MODES:
      match = lookup(sensor, mode, delay, archive)
      if match is None:
        live, item = simulate(sensor, plant, mode, delay)
        idx = len(archive)
        archive.append(item)
        print(plant, delay, len(archive)-len(reuse), name, mode, flush=True)
      else:
        idx, live = match
      if idx not in ids:
        ids[idx] = len(traces)
        traces.append(archive[idx])
      np.testing.assert_array_equal(live.x, archive[idx][0].cols["x"][::5])
      cases[name, mode] = ids[idx], live.frames, live.sent
  return plant, delay, traces, cases
