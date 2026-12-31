"""Reachability bounds on the unaltered approach and independent scoring of ideal notices."""
import argparse
import math
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_notice as exp, crossing_side_score, crossing_station_score as station
from openpilot.tools.corolla_sil import moving_replay as replay, moving_trace, plant

BODY = 4.63+.60


def envelope(x, v, edge, remaining, gain):
  """Two separate kinematic extrema at ideal, immediate full authority on a flat road."""
  if not all(map(math.isfinite, (x, v, edge, remaining, gain))) or min(x, v, remaining) < 0. or min(gain, edge) <= 0.:
    raise ValueError("Invalid kinematic state")
  gap = edge-x
  stop = v*v/(-2.*plant.ACCEL_MIN*gain)
  excess = x+v*remaining+.5*plant.ACCEL_MAX*gain*remaining**2-(edge+BODY)
  return {"room_m": gap, "ideal_stop_m": stop, "stop_margin_m": gap-stop, "max_tail_margin_m": excess,
          "constrained": gap <= stop and excess <= 0.}


def crossing(case, gt):
  people = gt[gt[:, 1] == 2]
  np.testing.assert_array_equal(people[:, 0], np.arange(251))
  np.testing.assert_allclose(people[:, 8]-replay.BUMPER-.3, case.edge, atol=1e-10, rtol=0.)
  lateral = people[:, 6]
  motion = np.flatnonzero(np.diff(lateral) > 0.)+1
  enters = np.flatnonzero(np.abs(lateral) <= 1.2+1e-10)
  if (not len(motion) or motion[0] != case.start+1 or not len(enters) or enters[0] != case.start+24
      or not np.all(np.diff(enters) == 1) or enters[-1] != 250 or abs(lateral[enters[0]]+1.2) > 1e-9):
    raise ValueError("Invalid conflict interval")
  return float(enters[0]/10.)


def bounds(case, base, event, stamp, enter):
  """Use original states at each notice. Do not use states changed by a trial of early notice."""
  c = base.cols
  gain = replay.PLANTS[case.vehicle].gain
  tick = round(stamp*100)
  last = round(enter*100)
  if not (0 <= tick <= last and abs(base.t[tick]-stamp) <= 1e-9):
    raise ValueError("Unexpected notice time")
  x, v = c["x"][:last+1], c["v_true"][:last+1]
  bound = envelope(x[tick], v[tick], case.edge, enter-stamp, gain)
  # Last 10 ms tick where even instantaneous deceleration can stop strictly short.
  margins = case.edge-x-v*v/(-2.*plant.ACCEL_MIN*gain)
  valid = np.flatnonzero(margins > 0.)
  if not len(valid) or valid[-1] >= last or np.any(np.diff(valid) != 1) or abs(margins[tick]-bound["stop_margin_m"]) > 1e-9:
    raise ValueError("Unexpected stop threshold")
  latest = float(valid[-1]/100.)
  return {"event": event, "notice_s": stamp, "to_entry_s": enter-stamp, "x_m": x[tick], "kph": v[tick]*3.6,
          "brake_bound": -plant.ACCEL_MIN*gain, "accel_bound": plant.ACCEL_MAX*gain, **bound,
          "last_tick_s": latest, "slack_s": latest-stamp}


def evaluate(case, arm, trace, samples, ref, subject, enter):
  result, selected = trace
  gt = subject.scene.gt
  metrics = station.measure(gt, case.edge, result, selected, *ref, samples, case.delay)
  end = metrics["contact_s"] if metrics["contact_s"] is not None else result.t[-1]
  c, t = result.cols, result.t
  front = crossing_side_score.cross(t, c["x"], case.edge, end)
  tail = metrics["tail_s"]
  code = metrics["result"]
  if code == "L" and (front is None or front >= enter or tail is not None or abs(end-enter) > 1e-8):
    raise ValueError("Side contact outside the occupancy window")
  if code == "P" and (tail is None or tail >= enter):
    raise ValueError("Insufficient clearance for passage")
  if code == "F" and (front is None or abs(front-end) > 1e-8 or front < enter):
    raise ValueError("Unexpected frontal contact")
  receipt = None if arm == "fixed" else case.receive(arm)/10.
  if arm != "fixed" and (receipt != metrics["next_s"] or case.edge != metrics["next_m"]):
    raise ValueError("The supplement was not selected at receipt")
  active = (t >= (receipt if receipt is not None else end+1.)) & (t <= end+1e-10)
  pcm = moving_trace.first(active & (c["acc_sent"] > 0.) & (c["pcm_cmd"] < 0.), 100)
  negative = moving_trace.first(active & (c["a_true"] < 0.), 100)
  gain = replay.PLANTS[case.vehicle].gain
  if np.any(c["a_true"] < plant.ACCEL_MIN*gain-1e-8) or np.any(c["a_true"] > plant.ACCEL_MAX*gain+1e-8):
    raise ValueError("Exceeded flat-road model bound")

  def margin(at):
    if at is None:
      return None
    i = round(at*100)
    return envelope(c["x"][i], c["v_true"][i], case.edge, 0., gain)["stop_margin_m"]

  entry = round(enter*100)
  present = enter <= end+1e-10
  return metrics, {"arm": arm, "result": code, "select_s": metrics["next_s"], "negative_pcm_s": pcm, "negative_a_s": negative,
                   "margin_pcm_m": margin(pcm), "margin_a_m": margin(negative),
                   "entry_x_m": c["x"][entry] if present else None, "entry_kph": c["v_true"][entry]*3.6 if present else None,
                   "front_s": front, "tail_s": tail, "stop2_s": metrics["stop2_s"], "stop2_m": metrics["stop2_m"],
                   "go2_s": metrics["go2_s"], "peak_decel": metrics["decel"], "contact_s": metrics["contact_s"],
                   "impact_kph": metrics["impact_kph"], "end_m": metrics["end_m"], "gap2_m": metrics["gap2_m"],
                   "blocked": result.blocked_tx, "invalid": result.can_invalid, "rx_invalid": result.safety_invalid}


def score(cases, saved, trials):
  observed, physical = [], []
  source = iter(trials)
  for case in cases:
    subject = exp.sim.Sensor(case.scene, {})
    enter = crossing(case, subject.scene.gt)
    key = case.vehicle, case.delay, case.scene
    original = saved[*key, "fixed"]
    dual = saved[*key, "spread"]
    identity = {"plant": case.vehicle, "delay": case.delay, "scene": case.scene, "prior": original["result"],
                "edge_m": case.edge, "start_s": case.start/10., "entry_s": enter}
    ref = None
    for arm in exp.ARMS:
      actual, mode, trace, samples, control = next(source)
      if actual != case or mode != arm:
        raise ValueError("Out of sequence")
      if arm == "fixed":
        ref = trace
        still = exp.sim.Sensor(case.still, {})
        control_stats = station.measure(still.scene.gt, case.edge, *trace, *trace, control, case.delay)
        moving_trace.verify(control_stats, saved[case.vehicle, case.delay, case.still, arm])
        if control_stats["result"] != "P":
          raise ValueError("Missing clear reference")
        identity.update(still_tail_s=control_stats["tail_s"], still_reserve_s=enter-control_stats["tail_s"])
      stats, record = evaluate(case, arm, trace, samples, ref, subject, enter)
      if arm == "fixed":
        moving_trace.verify(stats, original)
        if dual["result"] != stats["result"] or stats["cam_s"] is not None:
          raise ValueError("Changed station result")
        probe = stats["probe_s"]
        if probe is None or (dual["next_s"] and float(dual["next_s"]) != probe):
          raise ValueError("Unexpected probe timing")
        identity.update(probe_s=probe, spread_select_s=dual["next_s"], spread_impact_kph=dual["impact_kph"])
        for kind, at in (("instant", case.receive("instant")/10.), ("delivered", case.receive("delivered")/10.), ("probe", probe)):
          physical.append({**identity, **bounds(case, trace[0], kind, at, enter)})
      observed.append({**identity, **record})
  if next(source, None) is not None:
    raise ValueError("Additional cases")
  return observed, physical


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.reports.resolve() == args.out.resolve():
    parser.error("Use a separate output directory")
  args.out.mkdir(exist_ok=True, parents=True)
  cases, saved = exp.references(args.reports)
  rows, physics = score(cases, saved, exp.trials(cases))
  moving_trace.write(args.out/"crossing_notice.csv", rows)
  moving_trace.write(args.out/"crossing_notice_bounds.csv", physics)


if __name__ == "__main__":
  main()
