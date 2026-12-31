"""Follow-up sensitivity. Change only the first pedestrian's time of turning back."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_rays as rays, crossing_rays_score as report
from openpilot.tools.corolla_sil import crossing_rays_sil as study, moving_trace, recovery_single

TURNS = (84, 88, 92, 100, 116)


def scene(turn):
  if turn not in TURNS:
    raise ValueError("Invalid turn-back time")
  original = rays.world("return")
  if turn == 84:
    return original
  # Shift the return leg (both labels and surfaces), holding position before the turn.
  source = np.arange(rays.N)
  source[84:turn] = 84
  source[turn:] -= turn-84
  gt = original.scene.gt.copy()
  gt[:, 6] = gt[source, 6]
  return rays.World(replace(original.scene, gt=gt, gps_gt=gt.copy()), tuple(original.frames[i] for i in source))


def trial(config):
  plant, delay, turn = config
  world = scene(turn)
  out = []
  for rule in ("wide", "watch"):
    result, obs = study.run(world, "return", rule, delay, plant, 10)
    gate = study.reconstruct(obs.frames, rule, delay)
    np.testing.assert_array_equal(gate, obs.on)
    out.append((report.measure(world, delay, obs.frames, result, gate), result, gate))
  diff = moving_trace.first(out[0][2] != out[1][2], 10)
  recovery_single.check_prefix(out[0][1], out[1][1], diff)
  return [{"plant": plant, "delay": delay, "turn": turn, "rule": rule, "diff_s": diff, **data[0]}
          for rule, data in zip(("wide", "watch"), out, strict=True)]


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  prior = {(r["plant"], int(r["delay"]), r["rule"]): r for r in bound_report.read(args.directory/"crossing_rays.csv")
           if r["scene"] == "return" and r["rule"] in ("wide", "watch")}
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
    configs = product(("nominal", "slow"), (2, 5), TURNS)
    rows = [r for pair in pool.map(trial, configs) for r in pair]
  for r in rows:
    if r["turn"] == 84:
      row = prior.pop((r["plant"], r["delay"], r["rule"]))
      moving_trace.verify({k: v for k, v in r.items() if k not in ("turn", "diff_s")}, row)
  if prior:
    raise ValueError("Incomplete reference replay")
  moving_trace.write(args.directory/"crossing_rays_sweep.csv", rows)


if __name__ == "__main__":
  main()
