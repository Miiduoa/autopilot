"""Frozen-path sensor perturbations. Measure the first usable change only, not post-change driving."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_inward as p, crossing_inward_sil as sim, crossing_station_sil as old
from openpilot.tools.corolla_sil import moving_replay as replay, moving_trace

ERRORS = ("clean", "offset", "cm", "depth", "lateral", "both")
MATCH = ("bin", "near", "two")


def distort(err, tick):
  if err not in ERRORS:
    raise ValueError("Unknown offset pattern")
  side = -1 if tick % 2 else 1
  longitudinal = {"offset": -.01, "cm": .01*side, "depth": .06*side, "both": .06*side}.get(err, 0.)
  lateral = .06*side if err in ("lateral", "both") else 0.
  return lateral, longitudinal


def rays(boxes, x):
  """Point cloud before projection bias; identical first-return physics for every comparison."""
  coords = []
  for sign in (-1, 1):
    d = p.body.beams(boxes, x+replay.BUMPER, sign)
    use = (d <= 12.) & (p.side.DZ > 0.)
    coords.append(np.array([sign*(.9+p.side.DX[use]*d[use]), x+p.side.DZ[use]*d[use]]))
  return np.hstack(coords)


def entering(history, patches, method):
  """Shorter history cannot be filled with a later sample or bridged across a dropout."""
  if method not in MATCH:
    raise ValueError("Unknown association check")
  flagged = set()
  for patch in patches:
    newer = patch
    for n, earlier in enumerate(reversed(history[-3:]), 1):
      other = next((k for k in earlier if k.sign == newer.sign), None)
      if other is None or abs(other.radius-newer.radius) > .50:
        break
      if abs(other.line-newer.line) > (0. if method == "bin" else .20+1e-9):
        break
      if (method != "two" or n == 2) and other.radius-patch.radius >= n*.10-1e-9:
        flagged.add(patch.line)
      newer = other
  return flagged


def detect(series, result, choices, delay, end, method):
  history = []
  first = None
  for i, patches in enumerate(series):
    tick = (i+delay)*2
    if tick/20. > end+1e-10:
      break
    observed = entering(history, patches, method)
    history.append(patches)
    if not observed:
      continue
    if first is None:
      first = tick/20.
    for j in (tick, tick+1):
      if j/20. > end+1e-10:
        break
      x = result.cols["x"][5*j]
      usable = [v for v in observed if x < v and (choices[j] is None or v < choices[j])]
      if usable:
        return first, j/20., min(usable)
  return first, None, None


def study(batch):
  plant, delay, traces, records = batch
  output, cache = [], {}
  for name in old.GRID:
    idx, frames, _ = records[name, "spread"]
    result, selected = traces[idx]
    source = sim.Sensor(name, {}, {})
    gt = source.scene.gt
    stats = replay.score(gt, result, -replay.BUMPER)
    # Never project through a collision. Never extrapolate an earlier observation.
    observations = defaultdict(list)
    for i, x in enumerate(result.cols["x"][::10]):
      if (i+delay)/10. > stats["end_s"]+1e-10:
        break
      surface = source.raw.surface[min(i, old.b.N-1)]
      key = surface, x, i % 2
      if key not in cache:
        lateral, z = rays(surface, x)
        item = {}
        for error in ERRORS:
          dx, dz = distort(error, i)
          item[error] = p.positions(lateral+dx, z+dz)
        cache[key] = item
      for error in ERRORS:
        observations[error].append(cache[key][error])
      if observations["clean"][-1] != frames[i].patches:
        raise ValueError("Different unperturbed surface")
    start = int(name.split("_")[1])
    edge = float(gt[gt[:, 1] == 2][0, 8]-replay.BUMPER-.30)
    for error in ERRORS:
      for method in MATCH:
        first, change, z = detect(observations[error], result, selected, delay, stats["end_s"], method)
        earliest = (start+delay+1)/10. if start else None
        premature = first is not None and (earliest is None or first < earliest)
        wrong = change is not None and (earliest is None or change < earliest)
        prompt = change is not None and not wrong and earliest is not None and change <= earliest+.2+1e-10
        output.append({"plant": plant, "delay": delay, "scene": name, "error": error, "method": method,
                       "earliest_s": earliest, "motion_s": first, "use_s": change, "offset_m": None if z is None else z-edge,
                       "premature": int(premature), "false_use": int(wrong), "prompt": int(prompt)})
  return output


def tables(rows):
  summary, examples = [], []
  if len(rows) != 1800:
    raise ValueError("Incomplete sensitivity study")
  for error in ERRORS:
    for method in MATCH:
      group = [r for r in rows if r["error"] == error and r["method"] == method]
      waiting = [r for r in group if not r["earliest_s"]]
      crossing = [r for r in group if r["earliest_s"]]
      if len(waiting) != 20 or len(crossing) != 80:
        raise ValueError("Incomplete grid")
      summary.append({"error": error, "method": method, "waiting": len(waiting),
                      "false_motion": sum(r["premature"] for r in waiting),
                      "false_use": sum(r["false_use"] for r in waiting),
                      "crossing": len(crossing), "early_motion": sum(r["premature"] for r in crossing),
                      "early_use": sum(r["false_use"] for r in crossing),
                      "prompt": sum(r["prompt"] for r in crossing),
                      "later": sum(r["use_s"] is not None and not r["false_use"] and not r["prompt"] for r in crossing),
                      "none": sum(r["use_s"] is None for r in crossing)})
      examples.extend(r for r in group if r["plant"] == "nominal" and r["delay"] == 2 and
                      r["scene"] in ("z240_145", "z540_0", "z540_135", "z900_145"))
  return {"crossing_inward_noise": summary, "crossing_inward_noise_examples": examples}


def render(pair):
  """Run just the spread baseline for the perturbation screen."""
  plant, delay = pair
  traces, tests = [], {}
  cache, extra = {}, {}
  for name in old.GRID:
    sensor = sim.Sensor(name, cache, extra)
    match = sim.lookup(sensor, "spread", delay, traces)
    if match is None:
      live, trace = sim.simulate(sensor, plant, "spread", delay)
      idx = len(traces)
      traces.append(trace)
    else:
      idx, live = match
    np.testing.assert_array_equal(live.x, traces[idx][0].cols["x"][::5])
    tests[name, "spread"] = idx, live.frames, live.sent
  return study((plant, delay, traces, tests))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
    rows = [r for batch in pool.map(render, old.sil.prev.grid()) for r in batch]
  args.out.mkdir(exist_ok=True, parents=True)
  for name, data in tables(rows).items():
    moving_trace.write(args.out/(name+".csv"), data)


if __name__ == "__main__":
  main()
