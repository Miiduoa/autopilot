#!/usr/bin/env python3
"""
Run road situations through the closed loop simulation and report how the car drove.

  python -m openpilot.sunnypilot.tools.altis_sim.run                       # stock tune, nominal car
  python -m openpilot.sunnypilot.tools.altis_sim.run --config stock altis  # compare tunes
  python -m openpilot.sunnypilot.tools.altis_sim.run --plants all          # also on slower/faster variants of the car
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from openpilot.sunnypilot.tools.altis_sim.plant import PlantParams

NOMINAL = PlantParams()
# the identification leaves the lags and gains uncertain, a tune has to work on all of these
PLANTS = {
  "nominal": NOMINAL,
  "slow": NOMINAL.scaled(lag=1.8, kc=0.7, delay=0.15, launch=1.5),
  "fast": NOMINAL.scaled(lag=0.6, kc=1.4, delay=0.05, launch=0.7),
  "laggy_strong": NOMINAL.scaled(lag=1.8, kc=1.4, delay=0.15),
  "quick_weak": NOMINAL.scaled(lag=0.6, kc=0.6, delay=0.05, launch=1.5),
}


def get_configs():
  from openpilot.sunnypilot.tools.altis_sim.closed_loop import Config
  return {
    "stock": Config("stock"),
    "tss2_smooth": Config("tss2_smooth", tss2_smooth=True),
    "light_hold": Config("light_hold", light_hold=True),
    "light_hold+smooth": Config("light_hold+smooth", light_hold=True, tss2_smooth=True),
    "delay_0.25": Config("delay_0.25", cp={"longitudinalActuatorDelay": 0.25}),
    "delay_0.35": Config("delay_0.35", cp={"longitudinalActuatorDelay": 0.35}),
    "delay_0.45": Config("delay_0.45", cp={"longitudinalActuatorDelay": 0.45}),
    "delay_0.55": Config("delay_0.55", cp={"longitudinalActuatorDelay": 0.55}),
  }


def _one(args):
  cfg, sc, plant_name, seed = args
  from openpilot.common.prefix import OpenpilotPrefix
  from openpilot.sunnypilot.tools.altis_sim.closed_loop import ClosedLoop
  from openpilot.sunnypilot.tools.altis_sim.metrics import evaluate
  with OpenpilotPrefix():
    out = ClosedLoop(sc, cfg, PLANTS[plant_name], seed=seed).run()
  m = evaluate(out)
  m.update(config=cfg.name, scenario=sc.name, plant=plant_name, tags=list(sc.tags))
  return m


def run_suite(cfgs, scenarios, plants=("nominal",), workers=None, seed=0):
  jobs = [(cfg, sc, p, seed) for cfg in cfgs for p in plants for sc in scenarios]
  with ProcessPoolExecutor(workers or os.cpu_count()) as ex:
    return list(ex.map(_one, jobs, chunksize=2))


AGG = [
  # column, key, how, format
  ("crash", "collision", "sum", ".0f"),
  ("impact", "impact_speed", "max", ".1f"),
  ("minGap", "min_gap", "min", ".2f"),
  ("minTTC", "min_ttc", "min", ".2f"),
  ("TTC<2", "min_ttc", lambda x: int((x < 2.0).sum()), ".0f"),
  ("jerkRMS", "jerk_rms", "mean", ".3f"),
  ("jerkP99", "jerk_p99", "mean", ".2f"),
  ("jerkMax", "jerk_max", "max", ".2f"),
  ("accRMS", "accel_rms", "mean", ".3f"),
  ("g/b sw", "gas_brake_switches_per_min", "mean", ".2f"),
  ("aRev", "accel_reversals_per_min", "mean", ".2f"),
  ("vErr", "v_err_rms", "mean", ".3f"),
  ("thwStd", "thw_std", "mean", ".3f"),
  ("launch", "launch_delay", "mean", ".2f"),
  ("stopGap", "stop_gap", "mean", ".2f"),
  ("stopGapMin", "stop_gap_min", "min", ".2f"),
  ("jolt", "stop_jolt", "mean", ".2f"),
  ("restops", "restops", "sum", ".0f"),
  ("ovrshoot", "cruise_overshoot", "max", ".2f"),
]


def aggregate(rows):
  out = {}
  for col, key, how, _ in AGG:
    x = np.array([r[key] for r in rows], dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
      out[col] = np.nan
    elif callable(how):
      out[col] = how(x)
    else:
      out[col] = float(getattr(np, how)(x))
  return out


def table(results, by=("config", "plant"), tag=None):
  rows = [r for r in results if tag is None or tag in r["tags"]]
  groups = {}
  for r in rows:
    groups.setdefault(tuple(r[b] for b in by), []).append(r)
  lines = [f"{'/'.join(by):<34}" + "".join(f"{c:>11}" for c, *_ in AGG)]
  for k, rs in groups.items():
    agg = aggregate(rs)
    cells = ("-" if isinstance(agg[c], float) and np.isnan(agg[c]) else format(agg[c], spec) for c, _, _, spec in AGG)
    lines.append(f"{'/'.join(k)[:34]:<34}" + "".join(f"{cell:>11}" for cell in cells))
  return "\n".join(lines)


def main():
  from openpilot.sunnypilot.tools.altis_sim.scenarios import all_scenarios
  configs = get_configs()
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--config", nargs="+", default=["stock"], choices=list(configs))
  ap.add_argument("--plants", nargs="+", default=["nominal"], help="car variants, or 'all'")
  ap.add_argument("--tag", help="only scenarios with this tag (real, jam, hill, launch, ...)")
  ap.add_argument("--per-scenario", action="store_true")
  ap.add_argument("--json", help="write all results to this file")
  args = ap.parse_args()

  plants = list(PLANTS) if args.plants == ["all"] else args.plants
  scenarios = [s for s in all_scenarios() if args.tag is None or args.tag in s.tags]
  results = run_suite([configs[c] for c in args.config], scenarios, plants)
  normal = [r for r in results if "beyond_acc" not in r["tags"]]
  print(table(normal))
  beyond = [r for r in results if "beyond_acc" in r["tags"]]
  if beyond:
    print("\nbeyond what ACC is allowed to brake (the car's own AEB is what acts here):")
    print(table(beyond))
  if args.per_scenario:
    print()
    print(table(results, by=("scenario", "config")))
  if args.json:
    with open(args.json, "w") as f:
      json.dump(results, f, indent=1, default=float)


if __name__ == "__main__":
  main()
