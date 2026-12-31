#!/usr/bin/env python3
"""
Run the Corolla / Corolla Altis simulation suite and print a scorecard.

  run.py                       # everything, current code
  run.py --suite long --quick  # synthetic longitudinal scenarios only
  run.py --variant baseline    # upstream behavior, for A/B comparison
  run.py --json out.json       # keep the per-scenario numbers
"""
import argparse
import concurrent.futures
import json
import warnings

import numpy as np

from openpilot.tools.corolla_sim import variants

PERSONALITIES = {"aggressive": 0, "standard": 1, "relaxed": 2}  # log.LongitudinalPersonality


def _run_long(args):
  sc, variant, personality = args
  warnings.simplefilter("ignore")
  from openpilot.tools.corolla_sim.long_sim import LongSim, metrics
  with variants.apply(variant) as cp_patch:
    out = LongSim(sc, personality=personality, cp_patch=cp_patch).run()
  m = metrics(sc, out)
  if m is not None:
    m.update(name=sc.name, tag=sc.tag, group=sc.group)
  return m


def _run_curve(args):
  sc, variant = args
  warnings.simplefilter("ignore")
  from openpilot.tools.corolla_sim.curve_sim import CurveSim, metrics
  with variants.apply(variant) as cp_patch:
    out = CurveSim(sc, cp_patch=cp_patch).run()
  m = metrics(sc, out)
  m.update(name=sc.name, tag=sc.tag, group=sc.group)
  return m


def pool_map(fn, jobs, workers):
  if workers <= 1:
    return [fn(j) for j in jobs]
  with concurrent.futures.ProcessPoolExecutor(workers) as ex:
    return list(ex.map(fn, jobs, chunksize=2))


def summarize_long(rows):
  def agg(sel):
    r = [m for m in rows if sel(m)]
    if not r:
      return None
    hours = sum(m["duration"] for m in r) / 3600
    def g(k):
      return np.array([m[k] for m in r], dtype=float)
    def per_hour(k):
      return float(g(k).sum() / hours) if hours > 0 else float("nan")
    ref_distance = sum(m["dist_real"] for m in r if "dist_real" in m)
    return {
      "n": len(r),
      "hours": float(hours),
      "crashes": int(sum(m["crash"] for m in r)),
      "min_ttc_p5": float(np.percentile(g("min_ttc"), 5)),
      "danger_s_per_h": per_hour("danger_s"),
      "tailgate_s_per_h": per_hour("tailgate_s"),
      "headway_med": float(np.nanmedian(g("headway"))) if np.isfinite(g("headway")).any() else float("nan"),
      "jerk_rms": float(np.mean(g("jerk_rms"))),
      "harsh_s_per_h": per_hour("harsh_s"),
      "decel_max_p95": float(np.percentile(g("decel_max"), 95)),
      "brake_s_per_h": per_hour("brake_s"),
      "launch_delay": float(np.nanmean(g("launch_delay"))) if np.isfinite(g("launch_delay")).any() else float("nan"),
      "stop_gap": float(np.nanmedian(g("stop_gap"))) if np.isfinite(g("stop_gap")).any() else float("nan"),
      # distance covered against the recorded car over the same time, real replays only
      "progress": float(sum(m["dist"] for m in r if "dist_real" in m) / ref_distance) if ref_distance > 0 else float("nan"),
    }
  out = {}
  for group in sorted({m["group"] for m in rows}):
    out[f"{group}/ALL"] = agg(lambda m, g=group: m["group"] == g)
    for tag in sorted({m["tag"] for m in rows if m["group"] == group}):
      out[f"{group}/{tag}"] = agg(lambda m, g=group, t=tag: m["group"] == g and m["tag"] == t)
  return out


def summarize_curve(rows):
  def agg(sel):
    r = [m for m in rows if sel(m)]
    if not r:
      return None
    def g(k):
      return np.array([m[k] for m in r], dtype=float)
    km = g("dist").sum() / 1000
    return {
      "n": len(r),
      "over_limit_s_per_100km": float(g("over_limit_s").sum() / km * 100),
      "curves_over_limit": int(np.sum(g("over_limit_s") > 0.3)),
      "worst_shortfall": float(np.max(g("shortfall_max"))),
      "lat_accel_p95": float(np.percentile(g("lat_accel_max"), 95)),
      "decel_max_p95": float(np.percentile(g("decel_max"), 95)),
      "jerk_rms": float(np.mean(g("jerk_rms"))),
      "time_vs_real": float(g("time").sum() / g("time_real").sum()),
    }
  out = {"ALL": agg(lambda m: True)}
  for group in sorted({m["group"] for m in rows}):
    out[group] = agg(lambda m, g=group: m["group"] == g)
  return out


def print_table(title, summary):
  print(f"\n== {title}")
  keys = list(next(v for v in summary.values() if v).keys())
  print(f"{'':28s}" + "".join(f"{k[:14]:>15s}" for k in keys))
  for name, row in summary.items():
    if row:
      print(f"{name[:28]:28s}" + "".join(f"{row[k]:15.2f}" if isinstance(row[k], float) else f"{row[k]:15d}" for k in keys))


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--suite", choices=("all", "long", "curve"), default="all")
  parser.add_argument("--variant", default="current", choices=sorted(variants.VARIANTS))
  parser.add_argument("--personality", default="standard", choices=sorted(PERSONALITIES))
  parser.add_argument("--quick", action="store_true", help="synthetic scenarios and a small sample of the real ones")
  parser.add_argument("--jobs", type=int, default=4)
  parser.add_argument("--json")
  args = parser.parse_args()

  result = {"variant": args.variant, "personality": args.personality}
  if args.suite in ("all", "long"):
    from openpilot.tools.corolla_sim.long_sim import real_lead_scenarios, synthetic_scenarios
    scs = synthetic_scenarios() + real_lead_scenarios(limit=40 if args.quick else None)
    results = pool_map(_run_long, [(sc, args.variant, PERSONALITIES[args.personality]) for sc in scs], args.jobs)
    rows = [m for m in results if m is not None]
    unscored = [sc.name for sc, m in zip(scs, results, strict=True) if m is None]
    result["long"] = {"summary": summarize_long(rows), "rows": rows, "unscored": unscored}
    print(f"Scored {len(rows)}/{len(scs)} longitudinal scenarios. Unscored replays: {len(unscored)}")
    print_table(f"longitudinal, variant={args.variant}, personality={args.personality}", result["long"]["summary"])
    crashed = [m["name"] for m in rows if m["crash"]]
    if crashed:
      print("crashes:", "; ".join(crashed))
  if args.suite in ("all", "curve"):
    from openpilot.tools.corolla_sim.curve_sim import real_curve_scenarios, synthetic_curve_scenarios
    scs = synthetic_curve_scenarios() + real_curve_scenarios(limit=30 if args.quick else None)
    rows = pool_map(_run_curve, [(sc, args.variant) for sc in scs], args.jobs)
    result["curve"] = {"summary": summarize_curve(rows), "rows": rows}
    print_table(f"curves, variant={args.variant}", result["curve"]["summary"])
  if args.json:
    with open(args.json, "w") as f:
      json.dump(result, f, indent=1)


if __name__ == "__main__":
  main()
