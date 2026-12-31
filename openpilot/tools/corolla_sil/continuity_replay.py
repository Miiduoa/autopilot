"""Reproduce paired recovery tests with 20 Hz decisions and 10 Hz sensor deliveries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import continuity as con, continuity_score, moving_trace, view_replay, view_restart
from openpilot.tools.corolla_sil.moving_gate import BUMPER
from openpilot.tools.corolla_sil.recovery_single import check_prefix

EVENTS = (("glimpse", "agree"), ("glimpse", "monitor"), ("common", "monitor"), ("clear", "monitor"), ("clear", "any"))


def twins(case, policy, start, masked, clear):
  """Same sensor input and simulated response up to the earlier contact. Labels differ for scoring only."""
  (a, (m, x, before)), left = masked
  (b, (n, y, after)), right = clear
  end = min(view_replay.horizon(m), view_replay.horizon(n))
  ticks = int(np.searchsorted(x.t, end+1e-10))-1
  k, count = ticks//5+1, ticks//10+1
  cut = start+con.DURATION
  if not cut+case.delay < count or m["stop_s"] != n["stop_s"]:
    raise ValueError("No shared evidence after status recovery")
  if not (a.world.scene.gt[:, 0] >= cut).any() or (b.world.scene.gt[:, 0] >= cut).any():
    raise ValueError("Control must differ in future pedestrian labels")
  if (a.world.camera.receipts[:count] != b.world.camera.receipts[:count] or a.reports[:count] != b.reports[:count]
      or before[:k] != after[:k] or left[:k] != right[:k]):
    raise ValueError("Indistinguishable inputs produced different control decisions")
  for f in range(count):
    np.testing.assert_array_equal(a.images[f].boxes, b.images[f].boxes)
    np.testing.assert_array_equal(a.points[f], b.points[f])
  for name in ("x", "v_true", "a_true", "pcm_cmd", "acc_sent", "a_target", "accel_cmd"):
    np.testing.assert_array_equal(x.cols[name][:ticks+1], y.cols[name][:ticks+1])
  arrival = cut+case.delay
  front = x.cols["x"]+BUMPER
  return {"run": case.name, "policy": policy, "common_s": end, "ticks": ticks+1,
          "captures": count, "blank_arrivals": count-arrival, "decisions": k, "identical": True,
          "first_arrival_s": arrival/10., "people": view_restart.ahead(a.world.scene.gt, arrival*10, front),
          "gps_people": view_restart.ahead(a.world.scene.gps_gt, arrival*10, front),
          "travel_m": float(front[ticks]-front[round(m["stop_s"]*100)]), "contact_s": m["contact_s"],
          "gps_contact_s": m["gps_contact_s"]}


def timeline(case, start, fault, policy, trial, states):
  if case.name != "107" or (fault, policy) not in EVENTS:
    return
  stream, (m, result, log) = trial
  sensor = stream.world.camera
  last = int(np.searchsorted(result.t, view_replay.horizon(m)+1e-10))-1
  c = result.cols
  speed = c["v_true"]
  front = c["x"]+BUMPER
  for i in range(10*(start+case.delay), last+1):
    launch = speed[i-1] == 0. and speed[i] > 0.
    if i%10 and not launch and i != last:
      continue
    t = i//5
    frame = i//10-case.delay
    packet = sensor.receipts[frame]
    state = states[t]
    yield {"fault": fault, "policy": policy, "t": i/100., "stamp": packet.stamp/10., "valid": packet.valid,
           "primary": packet.boxes, "secondary": packet.other, "matched": packet.agrees,
           "reports": len(stream.reports[frame]), "blocked": state.blocked, "extra": state.extra, "line_m": log[t].line,
           "launch": launch, "travel_m": float(front[i]-front[round(m["stop_s"]*100)]),
           "speed_kph": float(speed[i]*3.6), "pcm": float(c["pcm_cmd"][i]),
           "people": view_restart.ahead(stream.world.scene.gt, i, front),
           "gps_people": view_restart.ahead(stream.world.scene.gps_gt, i, front)}


def compare(case, start, fault, policy, reference, trial):
  one, (m, x, before) = reference
  two, (n, y, after) = trial
  diff = next((i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a.line != b.line), None)
  change = None if diff is None else diff/20.
  check_prefix(y, x, change)
  if change is not None and change < (start+con.DURATION+case.delay)/10.:
    raise ValueError("Different response before the reported recovery")
  end = min(view_replay.horizon(m), view_replay.horizon(n))
  keep = x.t <= end+1e-10
  images = int(keep[::10].sum()) if diff is None else min(diff//2+1, int(keep[::10].sum()))
  if one.world.camera.receipts[:images] != two.world.camera.receipts[:images]:
    raise ValueError("Sensor divergence before intervention")
  motion = (y.cols["v_true"][keep]-x.cols["v_true"][keep])*3.6
  return {"run": case.name, "fault": fault, "policy": policy, "common_s": end,
          "first_line_s": change if change is not None and change <= end+1e-10 else None,
          "slower_kph": float(-motion.min()), "faster_kph": float(motion.max())}


def evaluate(case, start, reports, simulate=con.run):
  results, pairs, examples = [], [], []
  twin_inputs = {}
  for fault in con.FAULTS:
    trials = {p: simulate(case, start, fault, p) for p in con.POLICIES}
    for policy, (trial, states) in trials.items():
      args = case, start, fault, policy, trial, states
      continuity_score.audit(*args, reports)
      results.append(continuity_score.score(*args))
      examples.extend(timeline(*args))
      if policy != "flag":
        pairs.append(compare(case, start, fault, policy, trials["flag"][0], trial))
    if fault in ("clear", "common"):
      twin_inputs[fault] = trials
  matched = [twins(case, p, start, twin_inputs["common"][p], twin_inputs["clear"][p]) for p in con.POLICIES]
  return results, pairs, matched, examples


def write(out, groups):
  for key, rows in zip(("replay", "pairs", "twins", "event"), zip(*groups, strict=True), strict=True):
    moving_trace.write(out/f"continuity_{key}.csv", [r for g in rows for r in g])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  if args.out.resolve() == args.reports.resolve():
    parser.error("Use a temporary output directory")
  args.out.mkdir(parents=True, exist_ok=True)
  lookup = {c.name: c for c in view_replay.study(args.directory, args.reports)}
  cases = [lookup[name] for name in view_restart.STOPS]
  starts = continuity_score.starts(cases, args.reports)
  with ProcessPoolExecutor(args.jobs) as pool:
    groups = list(pool.map(evaluate, cases, [starts[c.name] for c in cases], [args.reports]*len(cases)))
  write(args.out, groups)


if __name__ == "__main__":
  main()
