"""Causal image/vehicle feedback from synthetic depth, offline only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_rays as rays, moving_replay, moving_trace
from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual


class Observer(Selection):
  def __init__(self, world, name, rule, delay, spacing=10):
    if type(delay) is not int or not 0 < delay < rays.N:
      raise ValueError("Expected positive transport lag")
    super().__init__(Virtual(((),)*rays.N, False))
    self.camera = rays.Camera(spacing)
    self.gate = rays.Gate(rule)
    self.world, self.delay = world, delay
    self.drop = name == "missing"
    self.frames, self.received, self.on = [], [], []
    self.travel = []

  def at(self, tick, distance):
    if tick != self.tick or tick//2 >= rays.N or not np.isfinite(distance) or distance < 0.:
      raise ValueError("Clock mismatch")
    self.tick += 1
    if tick % 2 == 0:
      i = tick//2
      self.travel.append(distance)
      image = self.camera.observe(self.world.frames[i], distance)
      self.frames.append(rays.Evidence() if self.drop and i >= 55 else image)
      obs = self.frames[i-self.delay] if i >= self.delay else rays.Evidence()
      self.received.append(obs)
      self.on.append(self.gate.receive(obs))
    return (rays.LINE,) if self.on[-1] else ()


def run(world, name, rule, delay, plant, spacing):
  obs = Observer(world, name, rule, delay, spacing)
  empty = obs.plan

  def factory(plan, velocity, vehicle):
    replay = moving_replay.Replay(plan, velocity, vehicle)
    replay.selection = obs
    return replay

  _, result, decisions = moving_replay.execute(world.scene, empty, plant, loop_factory=factory)
  np.testing.assert_array_equal(result.cols["x"][::10], obs.travel)
  chosen = np.repeat(obs.on, 2)[:-1] & (result.cols["x"][::5] < rays.LINE)
  np.testing.assert_array_equal([d.line is not None for d in decisions], chosen)
  return result, obs


def observe(world, name, distance, spacing, cache=None):
  camera = rays.Camera(spacing)
  cache = {} if cache is None else cache
  frames = []
  for i, (x, b) in enumerate(zip(distance, world.frames, strict=True)):
    if (i, x) not in cache:
      cache[i, x] = camera.observe(b, x) if name != "missing" or i < 55 else rays.Evidence()
    frames.append(cache[i, x])
  return frames


def reconstruct(frames, rule, delay):
  """Batch check, independent of Gate. Use indices of last threat and intervening valid runs."""
  received = [rays.Evidence()]*delay + frames[:-delay]
  n = len(frames)
  alert = np.array([r.count >= 3 for r in received])
  newest = np.maximum.accumulate(np.where(alert, np.arange(n), -100))
  held = (np.arange(n)-newest <= 10)
  if rule == "expire":
    return held
  if rule in rays.RECHECK:
    return reconsider(received, alert, rule)
  clean = np.array([getattr(r, rule) == (12 if rule == "wide" else 6) for r in received]) & ~held
  release = np.r_[False, False, clean[2:] & clean[1:-1] & clean[:-2]]
  last = np.maximum.accumulate(np.where(release, np.arange(n), -1))
  return newest > last


def reconsider(received, alert, rule):
  """Independently locate each open interval, including post-release revocation."""
  can_see = np.array([o.wide == 12 for o in received])
  withdraw = ~can_see if rule == "revoke" else np.array([o.nearby >= 3 for o in received])
  passed = np.flatnonzero(alert)
  live = np.zeros(len(alert), bool)
  if not passed.size:
    return live
  start = passed[0]
  live[start:] = True
  # A release requires three full-width views and no raw alert in the last 13 samples.
  possible = can_see[2:] & can_see[1:-1] & can_see[:-2]
  for i in np.flatnonzero(possible)+2:
    if i < start+13 or alert[i-12:i+1].any():
      continue
    ahead = np.flatnonzero((alert | withdraw)[i+1:])
    start = i+1+ahead[0] if ahead.size else len(alert)
    live[i:start] = False
  return live


def group(config, seed=None):
  """Reuse a plant trace only if every capture on it yields the exact same input schedule.

  Every new input is executed through the live observer. Equivalence for other worlds
  follows by induction: same input to date, identical state, same next exposure.
  """
  plant, delay, kph, spacing, names, rules = config
  memo, output = [] if seed is None else list(seed), []
  for name in names:
    world = rays.world(name, kph)
    rendered, cache = {}, {}
    for rule in rules:
      for idx in range(len(memo)):
        result, applied = memo[idx]
        if idx not in rendered:
          rendered[idx] = observe(world, name, result.cols["x"][::10], spacing, cache)
        frames = rendered[idx]
        if np.array_equal(reconstruct(frames, rule, delay), applied):
          break
      else:
        result, obs = run(world, name, rule, delay, plant, spacing)
        idx = len(memo)
        frames = observe(world, name, result.cols["x"][::10], spacing)
        if frames != obs.frames:
          raise ValueError("Camera mismatch")
        applied = reconstruct(frames, rule, delay)
        np.testing.assert_array_equal(applied, obs.on)
        memo.append((result, applied))
        rendered[idx] = frames
        print("SIL", plant, delay, kph, spacing, idx, name, rule, flush=True)
      online = rays.Gate(rule)
      inputs = [rays.Evidence()]*delay+frames[:-delay]
      np.testing.assert_array_equal([online.receive(frame) for frame in inputs], applied)
      output.append((name, rule, idx, frames))
  return config, memo, output


def extend(batch):
  config, memo, output = batch
  plant, delay, kph, spacing, _, _ = config
  if kph != 20 or spacing != 10:
    return batch
  names = ("exit", "return", "pause", "second", "van", "screen", "curb", "missing", "stale", "down", "false")
  _, extra, checks = group((plant, delay, kph, spacing, names, rays.RECHECK), memo)
  return config, extra, output+checks


def grid():
  for plant, delay in product(("nominal", "slow"), (2, 5)):
    yield plant, delay, 20, 10, rays.SCENES, rays.RULES
  for delay in (2, 5):
    yield "nominal", delay, 30, 10, ("stay",), rays.RULES


def execute(config):
  return extend(group(config))


def main():
  from openpilot.tools.corolla_sil.crossing_rays_score import tables

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
    batches = list(pool.map(execute, grid()))
  primary, rear = tables(batches, args.reports)
  args.out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(args.out/"crossing_rays.csv", primary)
  moving_trace.write(args.out/"crossing_rays_rear.csv", rear)


if __name__ == "__main__":
  main()
