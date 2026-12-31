"""20 Hz camera/vehicle feedback. Compare delay, angle coverage and admission width separately."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_rays as rays, crossing_rays_sil as prior, crossing_side as side, moving_replay, moving_trace
from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual


class Live(Selection):
  def __init__(self, sensor, rule, delay):
    if type(delay) is not int or not 0 < delay < rays.N:
      raise ValueError("Invalid image latency")
    super().__init__(Virtual(((),)*rays.N, False))
    self.delay, self.sensor = delay, sensor
    self.advisory = side.Advisory(rule)
    self.frames, self.commands, self.distance = [], [], []

  def capture(self, i, x):
    if i != len(self.frames):
      raise ValueError("Unexpected exposure")
    self.frames.append(self.sensor.capture(i, x))
    self.distance.append(x)
    sample = self.frames[i-self.delay] if i >= self.delay else side.Sample(rays.Evidence())
    self.commands.append(self.advisory.step(sample))
    return self.commands[-1]

  def at(self, tick, distance):
    if tick != self.tick:
      raise ValueError("Discontinuous selection clock")
    self.tick += 1
    if tick % 2 == 0:
      self.capture(tick//2, distance)
    return (rays.LINE,) if self.commands[-1] else ()


def audit(rule, delay, frames):
  """Independent batch computation on the received stream."""
  base = prior.reconstruct([f.camera for f in frames], "watch", delay)
  times = np.arange(rays.N)
  held = (times-np.maximum.accumulate(np.where(base, times, -100))) <= (10 if rule in ("wait", "both") else 0)
  if rule in ("scan", "buffer", "both"):
    signal = np.array([f.buffer if rule == "buffer" else f.scan for f in frames])
    held[delay:] |= signal[:-delay] >= 3
  return held


def actual(commands, result):
  return np.repeat(commands, 2)[:-1] & (result.cols["x"][::5] < rays.LINE)


def simulate(sensor, plant, delay, rule):
  live = Live(sensor, rule, delay)

  def factory(plan, velocity, vehicle):
    replay = moving_replay.Replay(plan, velocity, vehicle)
    replay.selection = live
    return replay

  _, result, log = moving_replay.execute(sensor.world.scene, live.plan, plant, loop_factory=factory)
  np.testing.assert_array_equal(actual(live.commands, result), [d.line is not None for d in log])
  return result, live


def lookup(sensor, rule, delay, archive):
  """Try every existing prefix. No predictions, cumulative state or sensor data from an unmatched future."""
  candidates = list(range(len(archive)))
  live = Live(sensor, rule, delay)
  for i in range(rays.N):
    if not candidates:
      return None
    position = archive[candidates[0]][0].cols["x"][10*i]
    active = live.capture(i, position) and position < rays.LINE
    candidates = [j for j in candidates if archive[j][1][2*i] == active]
  return (candidates[0], live) if candidates else None


def group(pair):
  plant, delay = pair
  archive, output = [], []
  for name in side.NAMES:
    sensor = side.Sensor(name)
    for rule in side.RULES:
      existing = lookup(sensor, rule, delay, archive)
      if existing is None:
        result, live = simulate(sensor, plant, delay, rule)
        index = len(archive)
        archive.append((result, actual(live.commands, result)))
        print("SIL", plant, delay, index, name, rule, flush=True)
      else:
        index, live = existing
      result, chosen = archive[index]
      np.testing.assert_array_equal(result.cols["x"][::10], live.distance)
      applied = audit(rule, delay, live.frames)
      np.testing.assert_array_equal(live.commands, applied)
      np.testing.assert_array_equal(actual(applied, result), chosen)
      output.append((name, rule, index, live.frames, applied))
  return plant, delay, archive, output


def grid():
  return product(("nominal", "slow"), (2, 5))


def main():
  from openpilot.tools.corolla_sil.crossing_side_score import score

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
    rows, rear = score(pool.map(group, grid()), args.reports)
  args.out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(args.out/"crossing_side.csv", rows)
  moving_trace.write(args.out/"crossing_side_rear.csv", rear)


if __name__ == "__main__":
  main()
