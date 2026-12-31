"""Sweep lateral return time with a matched non-return control. Full 10 Hz grid, no post-hoc timing selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_rays as rays, crossing_side as side, crossing_side_sil as sil
from openpilot.tools.corolla_sil import crossing_side_score as score, moving_replay, moving_trace

TICKS = range(80, 131)
ENDS = {"linger": 8, "distant": 16}


def turning(name, tick):
  if tick not in TICKS or name not in ENDS:
    raise ValueError("Invalid phase")
  exact = ("turn" if name == "linger" else "far")+str(tick)
  if exact in side.NAMES:
    return side.Sensor(exact)
  sensor = side.Sensor(name)
  original = sensor.world
  gt = original.scene.gt.copy()
  gt[:, 6] = np.maximum(0., gt[:, 6]-.15*np.maximum(0., np.arange(rays.N)-tick))
  sensor.surface = tuple((replace(b, left=float(x)-.30, right=float(x)+.30),)
                         for x, (b,) in zip(gt[:, 6], original.frames, strict=True))
  sensor.world = rays.World(replace(original.scene, gt=gt, gps_gt=gt.copy()), sensor.surface)
  return sensor


def timing(index, ref, tick, delay, path, turn, lateral):
  """In this experiment motion cannot reach the selector until the first changed sample plus delay."""
  front, tail = path
  eligible = (tick+1+delay)/10.
  side_time = (tick+lateral)/10.
  if turn["contact_type"] == "side" and abs(turn["contact_s"]-side_time) > 1e-8:
    raise ValueError("Invalid side contact")
  if front is not None and eligible >= front:
    if index != ref:
      raise ValueError("Changed trajectory after line passed")
    if tail is None or side_time <= tail:
      if turn["contact_type"] != "side":
        raise ValueError("Expected unavoidable side contact at this phase")
      return "late"
    if turn["contact"]:
      raise ValueError("Unexpected contact after clearing")
  if turn["contact_type"] == "side":
    return "same" if index == ref else "changed"
  return "-"


def summarize(batch):
  plant, delay, previous, base = batch
  archive = list(previous)
  refs = {(name, rule): idx for name, rule, idx, _, _ in base}
  records = []
  for name, lateral in ENDS.items():
    for tick in TICKS:
      sensor = turning(name, tick)
      for rule in side.RULES:
        known = sil.lookup(sensor, rule, delay, archive)
        if known is None:
          result, live = sil.simulate(sensor, plant, delay, rule)
          idx = len(archive)
          archive.append((result, sil.actual(live.commands, result)))
          print("Extra", plant, delay, idx, name, tick, rule, flush=True)
        else:
          idx, live = known
        result, applied = archive[idx]
        np.testing.assert_array_equal(result.cols["x"][::10], live.distance)
        commands = sil.audit(rule, delay, live.frames)
        np.testing.assert_array_equal(commands, live.commands)
        np.testing.assert_array_equal(sil.actual(commands, result), applied)
        key = ("turn" if name == "linger" else "far")+str(tick)
        if (key, rule) in refs and refs[key, rule] != idx:
          raise ValueError("Original comparison not reproduced")
        ref = refs[name, rule]
        ref_result = archive[ref][0]
        path = tuple(score.cross(ref_result.t, ref_result.cols["x"], z, 15.) for z in (rays.LINE, rays.LINE+5.23))
        # Input can first change only after capture and transport, including for a wide sensor.
        k = min(10*(tick+1+delay), len(result.t))
        np.testing.assert_array_equal(ref_result.cols["x"][:k], result.cols["x"][:k])
        s = moving_replay.score(sensor.world.scene.gt, result, -moving_replay.BUMPER)
        reason = timing(idx, ref, tick, delay, path, s, lateral)
        outcome = ({"front": "F", "side": "L", "corner": "C", "rear": "B"}[s["contact_type"]] if s["contact"]
                   else "P" if s["advanced_m"] > rays.LINE+5.23 else "S" if s["terminal_stop"] else "U")
        records.append({"plant": plant, "delay": delay, "scene": name, "turn": tick, "rule": rule, "run": idx+1, "ref": ref+1,
                        "front_s": path[0], "tail_s": path[1], "outcome": outcome, "reason": reason,
                        "contact_s": s["contact_s"], "impact_kph": s["impact_kph"]})
  return records


REASONS = {"-": "-", "late": "l", "same": "s", "changed": "c"}


def pack(records):
  """One row per matched control. Keep per-onset run, first contact and speed in tick order."""
  indexed = {}
  for row in records:
    key = row["plant"], int(row["delay"]), row["scene"], row["rule"], int(row["turn"])
    if key in indexed:
      raise ValueError("Duplicate phase")
    indexed[key] = row
  packed = []
  for (plant, delay), scene, rule in product(sil.grid(), ENDS, side.RULES):
    group = [indexed.pop((plant, delay, scene, rule, t)) for t in TICKS]
    fixed = {k: group[0][k] for k in ("plant", "delay", "scene", "rule", "ref", "front_s", "tail_s")}
    if any(r[k] != v for k, v in fixed.items() for r in group):
      raise ValueError("Mismatched control")
    fixed["outcomes"] = "".join(r["outcome"] for r in group)
    fixed["reasons"] = "".join(REASONS[r["reason"]] for r in group)
    for k in ("run", "contact_s", "impact_kph"):
      fixed[k] = "|".join("" if r[k] is None else str(round(r[k], 5)) if isinstance(r[k], float) else str(r[k]) for r in group)
    packed.append(fixed)
  if indexed:
    raise ValueError("Unexpected phase")
  return packed


def run(pair):
  return summarize(sil.group(pair))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--jobs", type=int, default=2)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
    rows = pack(r for batch in pool.map(run, sil.grid()) for r in batch)
  args.out.mkdir(parents=True, exist_ok=True)
  moving_trace.write(args.out/"crossing_side_phase.csv", rows)


if __name__ == "__main__":
  main()
