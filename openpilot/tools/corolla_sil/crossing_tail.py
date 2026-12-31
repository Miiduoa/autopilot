"""Desktop-only independent rear-gap resets during the synthetic linger scene."""
import argparse
import math
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_rays_score as rays, crossing_side as side
from openpilot.tools.corolla_sil import crossing_side_score as score, crossing_side_sil as sil, moving_trace, rebound_follow as rear

RESETS = range(880, 921)
GAPS = (.8, 1., 1.2)
EXTRA = (.998, .999)
FOCUS = ("nominal", 2, 900)
RULES = ("buffer", "watch")
REACTION = 1.5
BRAKE = 2.5


def analytic(v, t):
  """Distance and speed for a rear car facing a stationary lead, with a final whole 10 ms ramp to zero."""
  if not math.isfinite(v) or not math.isfinite(t) or min(v, t) < 0.:
    raise ValueError("Expected nonnegative speed and elapsed time")
  if t <= REACTION:
    return v*t, v
  full = math.floor(v/(BRAKE*rear.DT))*rear.DT
  braking = min(full, t-REACTION)
  remaining = max(0., v-braking*BRAKE)
  end = min(rear.DT, t-REACTION-braking)
  final = remaining*(1.-end/rear.DT)
  return REACTION*v+.5*(v+remaining)*braking+.5*(remaining+final)*end, final


def follower(stationary, initial):
  """Use the original independent reset convention. The first delayed speed is the assumed prehistory."""
  if np.any(stationary != 0.):
    raise ValueError("The closed-form comparison requires a stationary lead")
  remembered = stationary.copy()
  remembered[0] = initial
  speeds = rear.follow(remembered, REACTION, BRAKE)
  if speeds[-1] != 0.:
    raise ValueError("Rear motion outlasts the observation window")
  distance, _ = analytic(initial, (len(speeds)-1)*rear.DT)
  integrated = float(np.sum((speeds[1:]+speeds[:-1])*(rear.DT*.5)))
  if abs(integrated-distance) > 1e-10:
    raise ValueError("Unmatched delayed stopping distance")
  return speeds, distance


def measure(stationary, prepared, gap, tick, label):
  speeds, distance = prepared
  result = rear.measure(stationary, speeds, gap)
  initial = float(speeds[0])
  elapsed = result["contact_s"]
  if (elapsed is not None) != (distance >= gap-rear.EPS) or abs(result["min_gap_m"]-max(0., gap-distance)) > 1e-10:
    raise ValueError("Clearance disagrees with independent distance calculation")
  if elapsed is not None:
    x, speed = analytic(initial, elapsed)
    halt = REACTION+math.ceil(initial/(BRAKE*rear.DT))*rear.DT
    if elapsed > halt+1e-9 or abs(x-gap) > 1e-9 or abs(3.6*speed-result["closing_kph"]) > 1e-7:
      raise ValueError("Contact is inconsistent with the within-step motion")
  fields = {"kph": 3.6*initial, "gap_m": result["min_gap_m"], "hit_s": None if elapsed is None else tick/100.+elapsed,
            "closing_kph": result["closing_kph"]}
  return {label+"_"+k: v for k, v in fields.items()}


def select(batch):
  """Verify both selected records even if the original angle sweep shared a longitudinal trajectory."""
  plant, delay, archive, output = batch
  pair = {}
  for rule in RULES:
    (_, _, index, frames, flags), = [row for row in output if row[:2] == ("linger", rule)]
    result, actual = archive[index]
    sil.moving_replay.validate(result)
    np.testing.assert_array_equal(result.t, np.arange(1501)*rear.DT)
    np.testing.assert_array_equal(sil.audit(rule, delay, frames), flags)
    np.testing.assert_array_equal(sil.actual(flags, result), actual)
    sensor = side.Sensor("linger")
    if frames != [sensor.capture(i, x) for i, x in enumerate(result.cols["x"][::10])]:
      raise ValueError("Different sensor evidence")
    stats = rays.measure(sensor.world, delay, [f.camera for f in frames], result, flags)
    if stats["contact_s"] is not None:
      raise ValueError("Unexpected front contact")
    pair[rule] = (result, {**stats, **score.exposure(result, frames, delay, stats)})
  return plant, delay, pair


def focused(pair):
  """Short reproduction path. Run just the two lead policies from the standard side scenario."""
  plant, delay = pair
  archive, output = [], []
  for i, rule in enumerate(RULES):
    result, live = sil.simulate(side.Sensor("linger"), plant, delay, rule)
    flags = np.asarray(live.commands)
    archive.append((result, sil.actual(flags, result)))
    output.append(("linger", rule, i, live.frames, flags))
  return plant, delay, archive, output


def sweep(batch, front, previous):
  plant, delay, pair = select(batch)
  lead, watch = (pair[rule][0] for rule in RULES)
  for rule in RULES:
    key = plant, delay, rule
    moving_trace.verify(pair[rule][1], front[key])
    moving_trace.verify(score.rear_row(pair[rule][0], watch), previous[key])
  for tick in RESETS:
    stationary = lead.cols["v_true"][tick:]
    same = follower(stationary, float(stationary[0]))
    reference = follower(stationary, float(watch.cols["v_true"][tick]))
    fixed = follower(stationary, float(watch.cols["v_true"][900]))
    gaps = GAPS+EXTRA if (plant, delay, tick) == FOCUS else GAPS
    for gap in gaps:
      a = measure(stationary, same, gap, tick, "same")
      b = measure(stationary, reference, gap, tick, "watch")
      c = measure(stationary, fixed, gap, tick, "fixed")
      if tick == 900 and gap == 1.:
        moving_trace.verify({**a, **b}, previous[plant, delay, "buffer"])
      hit = b["watch_hit_s"]
      phase = None if hit is None else "reaction" if hit-tick/100. <= REACTION+1e-12 else "braking"
      yield {"plant": plant, "delay": delay, "scene": "linger", "rule": "buffer", "reset_s": tick/100., "initial_m": gap,
             **a, **b, **c, "phase": phase, "watch_stop_travel_m": reference[1], "watch_margin_mm": (gap-reference[1])*1000.}


def reference(file):
  result = {}
  for r in bound_report.read(file):
    if r["scene"] == "linger" and r["rule"] in RULES:
      key = (r["plant"], int(r["delay"]), r["rule"])
      if key in result:
        raise ValueError("Duplicate linger reference")
      result[key] = r
  if set(result) != {(*pair, rule) for pair in sil.grid() for rule in RULES}:
    raise ValueError("Missing linger reference")
  return result


def study(reports, load=sil.group):
  front = reference(reports/"crossing_side.csv")
  old = reference(reports/"crossing_side_rear.csv")
  rows = []
  for pair in sil.grid():
    batch = load(pair)
    if batch[:2] != pair:
      raise ValueError("Wrong simulation batch")
    rows.extend(sweep(batch, front, old))
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--full", action="store_true", help="Recompute all side scenarios with crossing_side_sil.group")
  args = parser.parse_args()
  if args.reports.resolve() == args.out.resolve():
    parser.error("Use a separate output directory")
  args.out.mkdir(exist_ok=True, parents=True)
  rows = study(args.reports, sil.group if args.full else focused)
  moving_trace.write(args.out/"crossing_tail.csv", rows)


if __name__ == "__main__":
  main()
