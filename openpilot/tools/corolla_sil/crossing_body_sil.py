"""Execute the whole-body sight experiment through the original desktop SIL and audit every exposure."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_body as body, crossing_body_scene as scenes, crossing_rays as rays
from openpilot.tools.corolla_sil import crossing_rays_sil as old, crossing_side_sil as prev, moving_replay, moving_trace
from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual


class Live(Selection):
  def __init__(self, sensor, rule, delay):
    if type(delay) is not int or delay not in (2, 5):
      raise ValueError("Invalid latency")
    super().__init__(Virtual(((),)*body.N, False))
    self.sensor, self.delay = sensor, delay
    self.gate = body.Gate(rule, delay)
    self.frames, self.flags, self.x = [], [], []

  def receive(self, i, travel):
    if i != len(self.frames):
      raise ValueError("Unexpected frame index")
    self.frames.append(self.sensor.capture(i, travel))
    self.x.append(travel)
    delivered = self.frames[i-self.delay] if i >= self.delay else body.Frame(rays.Evidence())
    self.flags.append(self.gate.step(delivered))
    return self.flags[-1]

  def at(self, tick, distance):
    if tick != self.tick:
      raise ValueError("Skipped selection tick")
    self.tick += 1
    if tick % 2 == 0:
      self.receive(tick//2, distance)
    return (rays.LINE,) if self.flags[-1] else ()


def audit(frames, rule, delay):
  """Independent computation from the most recent veto and most recent clear sample."""
  alert = old.reconstruct([f.camera for f in frames], "watch", delay)
  if rule not in ("watch", "image"):
    alert[delay:] |= np.array([f.buffer >= 3 for f in frames[:-delay]])
  if rule not in body.CHECKS:
    return alert
  key, time = body.CHECKS[rule]
  qualified = np.zeros(len(alert), bool)
  qualified[delay:] = [getattr(f, key)-1.2 > 1.5*(time+.1*delay) for f in frames[:-delay]]
  ticks = np.arange(len(alert))
  blocked = np.maximum.accumulate(np.where(alert, ticks, -1))
  clear = np.maximum.accumulate(np.where(qualified & ~alert, ticks, -1))
  return blocked > clear


def simulate(sensor, plant, delay, rule):
  live = Live(sensor, rule, delay)

  def factory(plan, speed, car):
    loop = moving_replay.Replay(plan, speed, car)
    loop.selection = live
    return loop

  _, result, log = moving_replay.execute(sensor.world.scene, live.plan, plant, loop_factory=factory)
  applied = np.array([d.line is not None for d in log])
  np.testing.assert_array_equal(prev.actual(live.flags, result), applied)
  return live, result, applied


def lookup(sensor, rule, delay, archive):
  candidates = list(range(len(archive)))
  live = Live(sensor, rule, delay)
  for i in range(body.N):
    if not candidates:
      return None
    position = archive[candidates[0]][0].cols["x"][10*i]
    active = live.receive(i, position) and position < rays.LINE
    candidates = [j for j in candidates if archive[j][1][2*i] == active]
  return (candidates[0], live) if candidates else None


def trial(pair, sensors, rules, archive=None):
  plant, delay = pair
  if archive is None:
    archive = []
  tests = []
  for sensor in sensors:
    for rule in rules:
      match = lookup(sensor, rule, delay, archive)
      if match is None:
        live, result, applied = simulate(sensor, plant, delay, rule)
        idx = len(archive)
        archive.append((result, applied))
        print("SIL", plant, delay, idx, sensor.name, rule, flush=True)
      else:
        idx, live = match
      result, applied = archive[idx]
      np.testing.assert_array_equal(live.x, result.cols["x"][::10])
      flags = audit(live.frames, rule, delay)
      np.testing.assert_array_equal(flags, live.flags)
      np.testing.assert_array_equal(prev.actual(flags, result), applied)
      tests.append((sensor.name, rule, idx, live.frames, flags))
  return plant, delay, archive, tests


def group(pair):
  return trial(pair, (scenes.Sensor(name) for name in scenes.cases()), body.RULES)


def main():
  from openpilot.tools.corolla_sil.crossing_body_score import tables

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
    tables_by_name = tables(pool.map(group, prev.grid()), args.reports)
  args.out.mkdir(exist_ok=True, parents=True)
  for name, rows in tables_by_name.items():
    moving_trace.write(args.out/(name+".csv"), rows)


if __name__ == "__main__":
  main()
