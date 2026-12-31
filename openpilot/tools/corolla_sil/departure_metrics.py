"""Rebuild delivered inputs, infer first effective extra stop and replay actual SIL requests."""
from dataclasses import replace
from itertools import product

import numpy as np

from openpilot.tools.corolla_sil import cruise_restart as cr, departure_hold as dh, lead_evidence as ev, plant, rebound_follow

# These two trials share the approach but issue different requests after the first missing observation.
FOCUS = dh.Scenario("ghost", 1175)


def reconstruct(record, vehicle, delay=None):
  """Replay only the flat-road plant with the recorded commands. No changes to the requested acceleration."""
  r, _, _, _, final_speed = record
  if delay is not None and (vehicle != "nominal" or delay not in dh.DELAYS):
    raise ValueError("Unspecified launch sensitivity case")
  params = cr.PLANTS[vehicle]
  if delay is not None:
    params = replace(params, launch_delay=delay/100.)
  car = plant.CorollaPlant(params, v0=5.)
  timers = np.empty(len(r.t))
  c = r.cols
  for i in range(len(r.t)):
    # Car starts in manual constant-speed mode. The virtual PCM engages at the step at 0.50 s.
    if (car.v != c["v_true"][i] or car.x != c["x"][i] or car.a != c["a_true"][i] or c["cancel_req"][i]
        or (i > 0 and not c["acc_sent"][i] and c["pcm_cmd"][i] != c["pcm_cmd"][i-1])):
      raise ValueError(f"Physical replay diverged at {i}")
    timers[i] = car.launch_timer
    car.step(float(c["pcm_cmd"][i]), bool(c["permit_braking"][i]), driver_accel=0. if i < 50 else None)
  if car.v != final_speed:
    raise ValueError("Unmatched final step")
  return timers


def audit(case, mode, trial, control):
  record, states = trial
  r, _, history, _, _ = record
  memory = dh.Memory(mode)
  change = []
  if len(states) != len(r.t):
    raise ValueError("Incomplete release trace")
  for i, (available, stopped, reading, original, previous) in enumerate(history):
    state = memory.step(available, stopped, r.cols["vEgo"][i], i % 5 == 0, reading)
    if state != states[i]:
      raise ValueError("Memory mismatch")
    if state.latched:
      if not available or state.distance is None or state.distance <= 0.:
        raise ValueError("Stop without authority or a prior reference")
      if not (original or previous):
        change.append(i)
  onset = next((i for i, s in enumerate(states) if s.latched), None)
  expected = case.cut + 5 if case.cut is not None and mode == "confirm" else case.cut
  if onset is not None and (onset != expected or (mode == "stopped" and not history[onset][1])):
    raise ValueError("Unexpected latch time")
  if case.cut is not None:
    stop = len(history) if case.back is None else case.back
    if (case.cut >= len(history) or history[case.cut-1][2] is None or any(t[2] is not None for t in history[case.cut:stop])
        or (case.back is not None and history[case.back][2] is None)):
      raise ValueError("Missing observation sequence inconsistent with schedule")
  # The two policies should be indistinguishable up to the first effective change.
  n = change[0] if change else len(history)
  if not change and len(control[2]) != n:
    raise ValueError("Unequal endpoints without a different decision")
  ev.same(record, control, n, geometry=True)
  if history[:n] != control[2][:n] or (change and (history[n] != control[2][n] or record[3][n//5] != control[3][n//5])):
    raise ValueError("Different inputs at first intervention")
  return onset, change


def rear(speed):
  """Independent delayed followers at a hypothetical gap at the instant of lane exit."""
  for lag, brake in product((.5, 1.5), (.75, 2.5)):
    follower = rebound_follow.follow(speed, lag, brake)
    result = rebound_follow.measure(speed, follower, 1.)
    critical = rebound_follow.measure(speed, follower, 1000.)
    if critical["contact"] or result["contact"] != (critical["loss_m"] >= 1.-1e-12):
      raise ValueError("Follower gap mismatch")
    yield {"lag_s": lag, "brake": brake, "loss_m": critical["loss_m"], "contact_s": result["contact_s"],
           "closing_kph": result["closing_kph"]}


def stamp(case, vehicle, mode, delay):
  return {"plant": vehicle, "delay_s": cr.PLANTS[vehicle].launch_delay if delay is None else delay/100.,
          "world": case.world, "cut_s": cr.sec(case.cut), "return_s": cr.sec(case.back), "method": mode}


def score(case, vehicle, mode, trial, control, delay=None):
  record, states = trial
  r, _, history, _, _ = record
  # Audit the inherited 0.8 m progress comparison separately from the new vote.
  old = ev.score(case.world, vehicle, "progress", record, control)
  onset, changes = audit(case, mode, trial, control)
  timer = reconstruct(record, vehicle, delay)
  key = stamp(case, vehicle, mode, delay)
  c = r.cols
  v = c["v_true"]
  x = c["x"] - c["x"][cr.START]
  start = case.cut if case.cut is not None else cr.START
  wheel = next((i for i in range(cr.START, len(history)) if not history[i][1]), None)
  negative = (c["acc_sent"] == 1.) & (c["pcm_cmd"] < 0.) & (c["permit_braking"] == 1.)
  brake = cr.first(negative, start)
  resend = None if brake is None else cr.first((c["acc_sent"] == 1.) & (c["pcm_cmd"] > .05), brake+1)
  release = next((i for i in range(start, len(history)) if not history[i][3] and not history[i][4]), None)
  action = changes[0] if changes else None
  sent_at = None if action is None else cr.first(c["acc_sent"] == 1., action)
  base = control[0].cols
  if action is not None:
    if sent_at is None or sent_at >= len(control[0].t) or sent_at-action > 2 or not base["acc_sent"][sent_at]:
      raise ValueError("Missing paired control packet")
    for field in ("x", "v_true", "a_true"):
      if c[field][sent_at] != base[field][sent_at]:
        raise ValueError("Vehicle motion changed before receipt")
    if c["a_target"][action] != base["a_target"][action]:
      raise ValueError("Different acceleration targets before added stop")
  summary = {**key, **{k: old[k] for k in ("stop_s", "stop_gap_m", "positive_s", "launch_s", "restop_s", "move_m", "min_gap_m", "loss_s",
                                          "brake_s", "final_gap_m", "extra_ticks", "first_extra_s", "last_extra_s", "missing_pairs",
                                          "back_s", "terminal_stop", "contact_s", "impact_kph", "end_s", "blocked", "can_invalid", "rx_invalid")},
             "timer_s": float(timer[start]), "wheel_s": cr.sec(wheel), "wheel_stop": history[start][1],
             "at_kph": float(v[start]*3.6), "at_m": float(x[start]), "remain_m": states[start].distance,
             "request_s": cr.sec(onset), "extra_s": cr.sec(changes[0]) if changes else None, "latch_extra_ticks": len(changes),
             "was_control": None if action is None else float(base["accel_cmd"][action]),
             "now_control": None if action is None else float(c["accel_cmd"][action]),
             "receipt_s": cr.sec(sent_at), "was_pcm": None if sent_at is None else float(base["pcm_cmd"][sent_at]),
             "now_pcm": None if sent_at is None else float(c["pcm_cmd"][sent_at]),
             "first_go_s": cr.sec(release), "negative_s": cr.sec(brake), "renewed_s": cr.sec(resend),
             "after_m": old["move_m"]-float(x[start]), "ten_cm_s": cr.sec(cr.first(x >= .1, cr.START)),
             "peak_kph": float(max(max(v[start:])*3.6, old["impact_kph"] or 0.)), "last_kph": float(v[-1]*3.6)}
  events, followers = [], []
  if case.world == "exit":
    followers = [{**key, **row} for row in rear(v[start:])]
  if case == FOCUS and vehicle == "nominal" and delay is None and mode in ("progress", "depart"):
    for i in range(1165, 1301):
      _, stopped, observed, original, previous = history[i]
      events.append({"method": mode, "t": i/100., "observation": int(observed is not None),
                     "wheel_stop": int(stopped), "timer": float(timer[i]), "raw_stop": int(original),
                     "progress": int(previous), "latch": int(states[i].latched), "extra": int(i in changes),
                     "control": float(c["accel_cmd"][i]), "sent": int(c["acc_sent"][i]), "pcm": float(c["pcm_cmd"][i]),
                     "permit": int(c["permit_braking"][i]), "v_kph": float(v[i]*3.6), "dx_mm": float(x[i]*1000.)})
  return summary, events, followers
