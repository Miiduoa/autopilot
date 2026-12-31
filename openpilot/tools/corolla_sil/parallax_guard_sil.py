"""Isolate measured warning timing on a synthetic straight path. No image or vehicle interface."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, moving_replay, moving_trace, parallax_guard, recheck_response
from openpilot.tools.corolla_sil import parallax_audit_images as images, parallax_audit_stream as stream

# Initial distance from front bumper to the near edge of a hypothetical standing pedestrian.
LINE = 18.
N = 81
EXTENDED = 131
SPEED = 30. / 3.6


def simulate(flags, plant, *, speed=SPEED, previous=None):
  """Drive only the gate signal. Score the same trajectory in a clear lane and with a stationary pedestrian."""
  n = N if previous is None else EXTENDED
  if flags.shape != (n,) or flags.dtype != bool:
    raise ValueError("Expected one Boolean per 100 ms")
  poses = np.repeat(np.eye(4)[None], n, axis=0)
  gt = np.zeros((n, 11))
  gt[:, 0] = np.arange(n)
  gt[:, 8] = LINE + moving_replay.BUMPER + .30
  scene = moving_replay.Window(0, 0, n-1, speed, poses, gt, gt.copy())
  plan = tuple((LINE,) if active else () for active in flags)
  scored, result, log = moving_replay.execute(scene, plan, plant)
  if previous is not None:
    k = (N-1)*10+1
    partial = replace(result, t=result.t[:k], cols={name: column[:k] for name, column in result.cols.items()})
    prefix = moving_replay.score(gt[:N], partial, -moving_replay.BUMPER)
    metrics = {name: prefix[name] for name in ("stop_s", "restart_s", "contact_s", "impact_kph", "terminal_stop", "peak_decel")}
    moving_trace.verify({**metrics, "remain_m": LINE-prefix["advanced_m"], "clear_end_kph": float(partial.cols["v_true"][-1]*3.6)}, previous)
  end = scored["end_s"]
  decision = np.array([d.line is not None for d in log])
  desired = np.repeat(flags, 2)[:-1] & (result.cols["x"][::5] < LINE)
  np.testing.assert_array_equal(decision, desired)
  mask = result.t <= end+1e-10
  active = decision & mask[::5]
  dropped = np.flatnonzero(active[:-1] & ~active[1:] & mask[::5][1:])+1
  keys = ("alert_s", "wait_s", "waiting_ticks", "stop_s", "restart_s", "contact_s", "impact_kph", "terminal_stop", "peak_decel")
  row = {k: scored[k] for k in keys}
  v = result.cols["v_true"]
  return {**row, **recheck_response.deceleration(result, end), "gap_s": int(dropped[0])/20 if len(dropped) else None,
          "min_kph": float(v[mask].min()*3.6), "remain_m": LINE-scored["advanced_m"],
          "clear_min_kph": float(v.min()*3.6), "clear_end_kph": float(v[-1]*3.6),
          "clear_peak_decel": float((-result.cols["a_true"]).max(initial=0.))}


def schedules(row, start, delay, *, length=N):
  if (type(start) is not int or start < 0 or type(delay) is not int or delay < 0 or delay >= length
      or len(row["blind"]) != len(row["stamp"]) or start + length - delay > len(row["blind"])):
    raise ValueError("Invalid clip")
  right = images.offsets(len(row["blind"]), "blocks")
  left, _ = stream.plan(right, np.zeros(len(right)), "stamp")
  raw = {}
  for key in ("blind", "stamp"):
    signals = np.array(list(row[key]), dtype=int)
    if not ((0 <= signals) & (signals <= 3)).all():
      raise ValueError("Invalid source code")
    raw[key] = signals > 0
    raw[key][:start] = False
  # No access to any receipt whose selected exposure preceded the synthetic start.
  raw["stamp"] &= left >= start
  raw["guard"], origin = parallax_guard.bridge(raw["stamp"], left, right)
  raw["hold"] = stream.retain(raw["stamp"], left)
  if not np.array_equal(raw["hold"], stream.retain(raw["guard"], origin)):
    raise ValueError("Guard renewed old receipt")
  return {k: np.r_[np.zeros(delay, bool), flags[start:start+length-delay]] for k, flags in raw.items()}


# Contrast a duplicate in a long run, an extended warning dropout, a clear-region duplicate, and a clip without any pedestrians.
STARTS = ((17, 10), (19, 730), (19, 890), (6, 88))
RULES = ("blind", "stamp", "guard", "hold")


def run(reports, *, sensitivity=False):
  rows = {int(r["seq"]): r for r in bound_report.read(reports/"parallax_guard_signals.csv")}
  memo, output = {}, []
  speed = 20. / 3.6 if sensitivity else SPEED
  for key, start in STARTS[:2] if sensitivity else STARTS:
    for delay in (2, 5):
      flags = schedules(rows[key], start, delay)
      for rule in RULES:
        gate = flags[rule]
        code = gate.tobytes()
        if code not in memo:
          memo[code] = len(memo)+1, simulate(gate, "nominal", speed=speed)
        run_id, result = memo[code]
        output.append(dict(seq=key, start=start, delay=delay, rule=rule, run_id=run_id, active=int(gate.sum()), **result))
        print(key, start, delay, rule, run_id, result["impact_kph"], result["stop_s"], result["clear_min_kph"], flush=True)
  if sensitivity:
    control_id = len(memo)
    for kph in (20, 30):
      for tag, state in (("silent", False), ("steady", True)):
        control_id += 1
        gate = np.full(N, state, bool)
        result = simulate(gate, "nominal", speed=kph/3.6)
        output.append(dict(seq=0, start=0, delay=0, rule=f"{tag}_{kph}", run_id=control_id, active=int(gate.sum()), **result))
  return output


def extend(reports):
  """Continue stopped 0019 trials for five seconds of recorded receipts and follow the uninterrupted 20 km/h control."""
  row, = (r for r in bound_report.read(reports/"parallax_guard_signals.csv") if int(r["seq"]) == 19)
  previous = bound_report.read(reports/"parallax_guard_sensitivity.csv")
  output = []
  for prior in previous:
    if prior["seq"] != "19" or not prior["stop_s"]:
      continue
    start, delay, rule = int(prior["start"]), int(prior["delay"]), prior["rule"]
    gate = schedules(row, start, delay, length=EXTENDED)[rule]
    result = simulate(gate, "nominal", speed=20. / 3.6, previous=prior)
    output.append(dict(seq=19, start=start, delay=delay, rule=rule, previous_id=prior["run_id"], active=int(gate.sum()), **result))
  return output


def control(reports):
  prior, = (r for r in bound_report.read(reports/"parallax_guard_sensitivity.csv") if r["rule"] == "steady_20")
  gate = np.ones(EXTENDED, bool)
  result = simulate(gate, "nominal", speed=20. / 3.6, previous=prior)
  return [dict(seq=0, start=0, delay=0, rule="steady_20", previous_id=prior["run_id"], active=EXTENDED, **result)]


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  scope = parser.add_mutually_exclusive_group()
  scope.add_argument("--control", action="store_true", help="Follow steady warning at 20 km/h to 13 seconds")
  scope.add_argument("--extension", action="store_true", help="Follow 0019 stops at 20 km/h to 13 seconds")
  scope.add_argument("--sensitivity", action="store_true", help="20 km/h windows and ideal zero-delay controls at both speeds")
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  if args.control:
    moving_trace.write(args.out/"parallax_guard_control.csv", control(args.reports))
    return
  if args.extension:
    moving_trace.write(args.out/"parallax_guard_extension.csv", extend(args.reports))
    return
  name = "parallax_guard_sensitivity" if args.sensitivity else "parallax_guard_sil"
  moving_trace.write(args.out/(name+".csv"), run(args.reports, sensitivity=args.sensitivity))


if __name__ == "__main__":
  main()
