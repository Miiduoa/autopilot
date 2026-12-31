"""Post-hoc timing bounds using the stationary sidewalk controls. Never provide inputs to SIL."""
from itertools import groupby, product

import numpy as np

from openpilot.tools.corolla_sil import crossing_notice_score as bounds, crossing_pace as study, crossing_pace_score as score
from openpilot.tools.corolla_sil import moving_replay as replay

STARTS = range(115, 216)
SPEEDS = (1.5, 3.)
OFFSETS = study.prior.old.OFFSETS


def first_effect(result, vehicle, receipt):
  """A new action cannot affect a continuously moving flat-road plant until its common input delay."""
  params = replay.PLANTS[vehicle]
  if params.gas_delay != params.brake_delay:
    raise ValueError("Expected equal dead times in this experiment")
  steps = round(params.brake_delay*100)
  if steps/100. != params.brake_delay:
    raise ValueError("Expected an integer number of steps")
  j = receipt + steps
  # At rest the launch timer reads the instant request. Do not assume the same delay there.
  return j if np.all(result.cols["v_true"][receipt:j] > 0.) else receipt


def margins(result, vehicle, edge, sample, entry):
  """Separate optimistic bounds. No proposed action, no change to the vehicle."""
  x, v = (float(result.cols[k][sample]) for k in ("x", "v_true"))
  gain = replay.PLANTS[vehicle].gain
  state = bounds.envelope(x, v, edge, (entry-sample)/100., gain)
  # Only count exclusions strictly outside numerical tolerance and inside the 25 s horizon.
  no_stop = state["stop_margin_m"] < -1e-8
  no_exit = state["max_tail_margin_m"] < -1e-8
  if no_stop and x < edge:
    b = -bounds.plant.ACCEL_MIN*gain
    latest = sample/100. + (v-(v*v-2*b*(edge-x))**.5)/b
    if latest > float(result.t[-1]):
      raise ValueError("Would need a longer conflict observation")
  return x, v, state["stop_margin_m"], state["max_tail_margin_m"], no_stop and no_exit


def probe(result, vehicle, delay, offset, speed, start):
  if (vehicle, delay) not in score.PAIRS or offset not in OFFSETS or speed not in SPEEDS or not 115 <= start <= len(result.t)//10-32:
    raise ValueError("Unexpected timing probe")
  edge = 18.+offset/100.
  receipt = 10*(start+1+delay)
  entry = 10*(start+(24 if speed == 1.5 else 12))
  effect = first_effect(result, vehicle, receipt)
  xi, vi, room, exit_margin, immediate = margins(result, vehicle, edge, receipt, entry)
  x, v, act_room, act_exit, delayed = margins(result, vehicle, edge, effect, entry)
  if immediate and not delayed:
    raise ValueError("A possible path appeared inside an earlier exclusion")
  return {"start_s": start/10., "receipt_s": receipt/100., "entry_s": entry/100., "x_m": xi, "kph": vi*3.6,
          "stop_m": room, "rear_m": exit_margin, "effect_s": effect/100., "effect_m": x, "effect_kph": v*3.6,
          "stop2_m": act_room, "rear2_m": act_exit, "instant": int(immediate), "limited": int(delayed)}


def script(offset, speed, onset):
  if speed == 1.5 and onset in (115, 125, 135, 145, 155, 165):
    return f"z{offset}_{onset}"
  if speed == 3. and (offset, onset) in ((240, 145), (540, 135), (900, 145)):
    return f"run{offset//10}"
  return None


def ranges(starts):
  """Report each consecutive set of tenth-second start ticks separately."""
  result = []
  for _, items in groupby(enumerate(starts), lambda x: x[1]-x[0]):
    group = [x[1] for x in items]
    result.append(f"{group[0]/10:.1f}-{group[-1]/10:.1f}")
  return "|".join(result)


def verify(record, stationary, moving, gt):
  receipt = round(record["receipt_s"]*100)
  j = round(record["effect_s"]*100)
  for field in ("x", "v_true", "a_true"):
    np.testing.assert_array_equal(moving.cols[field][:j+1], stationary.cols[field][:j+1])
  for field in ("a_target", "accel_cmd", "pcm_cmd", "acc_sent", "permit_braking"):
    np.testing.assert_array_equal(moving.cols[field][:receipt], stationary.cols[field][:receipt])
  actual = replay.score(gt, moving, -replay.BUMPER)
  if record["limited"] and not actual["contact"]:
    raise ValueError("The excluded case cleared in SIL")
  if actual["contact"] and actual["contact_s"] < record["entry_s"]-1e-9:
    raise ValueError("Unexpected early contact")
  return int(actual["contact"])


def table(batch):
  vehicle, delay, traces, records = batch
  rows, examples = [], []
  for offset, speed, mode in product(OFFSETS, SPEEDS, study.MODES):
    control = traces[records[f"z{offset}_0", mode][0]][0]
    checks, contacts, constrained = 0, 0, 0
    points = {}
    for t in STARTS:
      info = probe(control, vehicle, delay, offset, speed, t)
      points[t] = info
      case = script(offset, speed, t)
      if case:
        test = traces[records[case, mode][0]][0]
        gt = study.sensor(case, {}, {}).scene.gt
        contacts += verify(info, control, test, gt)
        constrained += info["limited"]
        checks += 1
    immediate = [t for t, r in points.items() if r["instant"]]
    delayed = [t for t, r in points.items() if r["limited"]]
    key = {"plant": vehicle, "delay": delay, "cm": offset, "mps": speed, "mode": mode}
    rows.append({**key, "tested": len(points), "instant": len(immediate), "limited": len(delayed),
                 "added": len(delayed)-len(immediate), "spans": ranges(delayed),
                 "matched": checks, "matched_hits": contacts, "matched_limited": constrained})
    if delayed:
      # Pick the sampled time furthest inside both exclusions, never an input for the decision.
      worst = min(delayed, key=lambda t: max(points[t]["stop2_m"], points[t]["rear2_m"]))
      examples.append({**key, **points[worst]})
  return rows, examples
