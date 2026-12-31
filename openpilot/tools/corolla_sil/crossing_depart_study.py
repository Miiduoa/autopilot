"""Measure actual time and spatial margin to clear the far crossing edge after a stationary release."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_depart as depart, crossing_rays as rays, crossing_rays_score as old
from openpilot.tools.corolla_sil import crossing_side as side, crossing_side_score as score, crossing_side_sil as sil
from openpilot.tools.corolla_sil import moving_replay as replay, moving_trace, plant

TAIL = rays.LINE+4.63+.60


def prefix(a, b, n):
  x, y = a[0], b[0]
  if (n > min(len(x.t), len(y.t)) or x.sources[:n] != y.sources[:n] or a[1][:(n+4)//5] != b[1][:(n+4)//5]
      or a[2][:(n+9)//10] != b[2][:(n+9)//10] or a[3][:(n+9)//10] != b[3][:(n+9)//10] or a[4][:n] != b[4][:n]):
    raise ValueError("Unmatched approach, command or launch history")
  for key in x.cols:
    np.testing.assert_array_equal(x.cols[key][:n], y.cols[key][:n], err_msg=key)


def audit(case, trial, *, extended=False):
  """Replay the received acceleration/permit history and reconstruct the moving viewpoints."""
  result, decisions, frames, flags, timers = trial
  replay.validate(result)
  c = result.cols
  if len(result.t) != (1801 if extended else 1501) or len(result.t) != len(timers) or len(decisions)*5 != len(result.t)+4:
    raise ValueError("Incomplete approach")
  if not c["controls_allowed"][100:].all() or not c["can_valid"][100:].all() or c["stock_aeb"].any():
    raise ValueError("Unexpected change in control authority")
  car = plant.CorollaPlant(replay.PLANTS[case.vehicle], v0=20./3.6)
  for i, timer in enumerate(timers):
    if i == depart.SWITCH:
      if car.v or car.a or car.launch_timer:
        raise ValueError("Expected a settled stop")
      car.p = case.setting.parameters(case.vehicle)
    if (car.x, car.v, car.a, car.launch_timer) != (c["x"][i], c["v_true"][i], c["a_true"][i], timer):
      raise ValueError("Physical playback differs")
    if bool(c["acc_sent"][i]) != (i % 3 == 0) or (i % 3 and any(c[k][i] != c[k][i-1] for k in ("pcm_cmd", "permit_braking"))):
      raise ValueError("Unexplained simulated receipt")
    car.step(float(c["pcm_cmd"][i]), bool(c["permit_braking"][i]), driver_accel=0. if i < 50 else None)
  sensor = depart.Continued() if extended else side.Sensor("linger")
  if frames != [sensor.capture(i, x) for i, x in enumerate(c["x"][::10])]:
    raise ValueError("Visibility changed on reconstruction")
  gate = side.Advisory(case.setting.rule)
  delayed = [side.Sample(rays.Evidence())]*case.delay+frames[:-case.delay]
  np.testing.assert_array_equal([gate.step(obs) for obs in delayed], flags)
  np.testing.assert_array_equal(sil.audit(case.setting.rule, case.delay, frames[:rays.N]), flags[:rays.N])
  np.testing.assert_array_equal(sil.actual(flags, result), [d.line is not None for d in decisions])
  return np.asarray(flags, dtype=bool)


def deadline(result, start, budget, crossing):
  """A threshold touched exactly at the deadline still counts as occupied."""
  tick = round((start+budget)*100)
  if not 0 <= tick < len(result.t) or abs(result.t[tick]-start-budget) > 1e-9:
    raise ValueError("Deadline outside the observed record")
  x = float(result.cols["x"][tick])
  stage = "before" if x < rays.LINE else "overlap" if x <= TAIL else "clear"
  if (stage == "clear") != (crossing is not None and crossing < start+budget):
    raise ValueError("Inconsistent tail crossing and displacement")
  return {"stage": stage, "tail_margin_m": x-TAIL, "speed_kph": float(result.cols["v_true"][tick]*3.6),
          "reserve_s": None if crossing is None else start+budget-crossing}


def baseline(reports):
  rows = bound_report.read(reports/"crossing_side.csv")
  refs = {}
  for row in rows:
    if row["scene"] != "linger" or row["rule"] not in ("watch", "wait"):
      continue
    key = row["plant"], int(row["delay"]), row["rule"]
    if key in refs:
      raise ValueError("Duplicate reference")
    refs[key] = row
  if set(refs) != {(*pair, rule) for pair in sil.grid() for rule in ("watch", "wait")}:
    raise ValueError("Missing prior crossing times")
  return refs


def verify(case, trial, refs, load):
  result, _, frames, _, _ = trial
  flags = audit(case, trial)
  world = side.scene("linger")
  stats = old.measure(world, case.delay, [f.camera for f in frames], result, flags)
  details = score.exposure(result, frames, case.delay, stats)
  if (stats["contact_s"] is not None or stats["restarts"] != 1 or stats["rearm_s"] is not None
      or stats["release_s"] is None or stats["positive_s"] is None):
    raise ValueError("Unexpected release or pedestrian contact")
  if case.profile in ("base", "wait"):
    moving_trace.verify({**stats, **details}, refs[case.vehicle, case.delay, case.setting.rule])
  base = refs[case.vehicle, case.delay, "watch"]
  release = stats["release_s"]
  watch = float(base["release_s"])
  if abs(release-watch-int(case.setting.rule == "wait")) > 1e-9:
    raise ValueError("Unexpected difference in advisory release")
  extended = details["tail_s"] is None
  if extended:
    longer = load(case, extend=True)
    prefix(trial, longer, len(result.t))
    audit(case, longer, extended=True)
    result = longer[0]
    if not np.all(world.scene.gt[-1:, 6] > 1.2):
      raise ValueError("Continuation requires an empty lane")
  c = result.cols
  front = score.cross(result.t, c["x"], rays.LINE, result.t[-1])
  tail = score.cross(result.t, c["x"], TAIL, result.t[-1])
  if front is None or tail is None or not stats["stop_s"] < release < stats["positive_s"] < stats["restart_s"] < front < tail:
    raise ValueError("Missing or inverted passage")
  for edge, target in ((front, rays.LINE), (tail, TAIL)):
    if abs(float(np.interp(edge, result.t, c["x"]))-target) > 1e-9:
      raise ValueError("Crossing does not match vehicle position")
  setting = case.setting.parameters(case.vehicle)
  start, launch = round(release*100), round(stats["restart_s"]*100)
  if np.any(c["v_true"][start:launch] != 0.) or c["v_true"][start-1] != 0.:
    raise ValueError("Motion before a measured restart")
  origin = float(c["x"][start])
  elapsed = tail-release
  estimate = float(base["tail_s"])-watch
  keys = {"plant": case.vehicle, "delay": case.delay, "profile": case.profile, "rule": case.setting.rule}
  row = {**keys, "launch_delay_s": setting.launch_delay, "gas_tau_s": setting.gas_tau, "gain": setting.gain,
         "stop_s": stats["stop_s"], "stopped_m": origin, "required_m": TAIL-origin,
         "watch_s": watch, "release_s": release, "positive_s": stats["positive_s"], "restart_s": stats["restart_s"],
         "front_s": front, "tail_s": tail, "extended": extended, "to_pcm_s": stats["positive_s"]-release,
         "pcm_to_move_s": stats["restart_s"]-stats["positive_s"], "move_to_front_s": front-stats["restart_s"],
         "front_to_tail_s": tail-front, "elapsed_s": elapsed, "from_watch_s": tail-watch,
         "reference_s": estimate, "extra_s": elapsed-estimate, "tail_speed_kph": float(np.interp(tail, result.t, c["v_true"])*3.6),
         "blocked": result.blocked_tx, "can_invalid": result.can_invalid, "rx_invalid": result.safety_invalid}
  deadlines = []
  for budget in depart.BUDGETS:
    primary = deadline(result, release, budget, tail)
    earlier = deadline(result, watch, budget, tail)
    deadlines.append({**keys, "budget_s": budget, "deadline_s": release+budget, **primary,
                      "watch_deadline_s": watch+budget, "watch_stage": earlier["stage"], "watch_reserve_s": earlier["reserve_s"]})
  return row, deadlines


def study(reports, load=depart.capture):
  refs = baseline(reports)
  approaches, rows, checks = {}, [], []
  for case in depart.grid():
    trial = load(case)
    pair = case.vehicle, case.delay
    if case.profile == "base":
      approaches[pair] = trial
    row, deadlines = verify(case, trial, refs, load)
    prefix(approaches[pair], trial, round(row["watch_s"]*100))
    rows.append(row)
    checks.extend(deadlines)
    print(case, row["front_s"], row["tail_s"], row["elapsed_s"], row["extended"], flush=True)
  return rows, checks


def write(out, data):
  rows, checks = data
  moving_trace.write(out/"crossing_depart.csv", rows)
  moving_trace.write(out/"crossing_depart_budget.csv", checks)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.out.resolve() == args.reports.resolve():
    parser.error("Use an isolated output directory")
  args.out.mkdir(exist_ok=True, parents=True)
  write(args.out, study(args.reports))


if __name__ == "__main__":
  main()
