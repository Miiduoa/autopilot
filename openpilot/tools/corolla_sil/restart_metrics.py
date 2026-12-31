"""Separate delivered requests, plant dynamics, feedback and alternate front/rear geometry."""
import numpy as np

from openpilot.tools.corolla_sil import brake_metrics as bm, cruise_restart as cr, departure_metrics as dm, lead_evidence as ev
from openpilot.tools.corolla_sil import plant, restart_reserve as rr

START = cr.START


def stamp(t):
  p = t.after_stop()
  return {"plant": t.vehicle, "profile": t.profile, "mode": t.mode, "world": t.case.world, "cut_s": cr.sec(t.case.cut),
          "delay_s": p.brake_delay, "lag_s": p.brake_tau, "launch_wait_s": p.launch_delay}


def replay(t, record, *, exact):
  """Replay received requests. With exact=False, feedback from the new plant is intentionally absent."""
  r, _, _, _, end = record
  c = r.cols
  car = plant.CorollaPlant(cr.PLANTS[t.vehicle], v0=5.)
  params = t.after_stop()
  rr.reserve_history(car, params)
  x, v, a = (np.empty(len(r.t)) for _ in range(3))
  for i in range(len(r.t)):
    if i == START:
      if car.v or car.launch_timer:
        raise ValueError("No settled approach")
      car.p = params
    x[i], v[i], a[i] = car.x, car.v, car.a
    if c["cancel_req"][i] or (i and not c["acc_sent"][i] and c["pcm_cmd"][i] != c["pcm_cmd"][i-1]):
      raise ValueError("Unexpected cruise state")
    car.step(float(c["pcm_cmd"][i]), bool(c["permit_braking"][i]), driver_accel=0. if i < 50 else None)
  if exact:
    for k, values in zip(("x", "v_true", "a_true"), (x, v, a), strict=True):
      if not np.array_equal(c[k], values):
        raise ValueError(f"Different replay: {k}")
    if car.v != end:
      raise ValueError("Different last step")
  return x, v


def obstacle(x, v, location):
  """A different physical hypothesis on a recorded trajectory. Never used to select motions."""
  if len(x) != cr.END or len(v) != cr.END or not np.isfinite(location) or location <= x[START]:
    raise ValueError("Expected an uninterrupted reference run")
  hit = cr.first(x >= location, START)
  if hit is None:
    return {"contact_s": None, "impact_kph": None, "gap_m": float(location-x[-1]), "end_kph": float(v[-1]*3.6)}
  dt, velocity = cr.contact(float(location-x[hit-1]), float(v[hit-1]), float(v[hit]))
  return {"contact_s": (hit-1)/100.+dt, "impact_kph": 3.6*velocity, "gap_m": 0., "end_kph": None}


def summarize(t, trial):
  record, states, _, adjusted = trial
  r, _, history, _, _ = record
  c = r.cols
  if (len(adjusted) != len(history) or any(not h[0] for h in history[START:]) or
      not c["controls_allowed"][START:].all() or not c["can_valid"][START:].all()):
    raise ValueError("Invalid post-stop authority")
  # Audit upstream memory from actual data on this trajectory. Matched policies are checked separately.
  old = ev.score(t.case.world, t.vehicle, "progress", record, record)
  onset, eligible = dm.audit(t.case, "depart", (record, states), record)
  action, used = bm.audit(trial[:3], record, "receipt", eligible)
  replay(t, record, exact=True)
  for i, (ready, _, _, raw, previous) in enumerate(history):
    value = c["a_target"][i]
    expected = rr.pace(t.mode, states[i], ready, raw or previous, value)
    if expected != adjusted[i] or expected > value or (value <= 0. and expected != value):
      raise ValueError("Unexpected acceleration change")
  reduced = np.array(adjusted) < c["a_target"]
  if reduced[:START].any():
    raise ValueError("Different approach")
  restop = None if old["restop_s"] is None else round(old["restop_s"]*100)
  switch = bm.changes(c, START, restop)
  start = t.case.cut
  at = start if start is not None and start < len(r.t) else None
  return {**stamp(t), **{k: old[k] for k in ("stop_s", "stop_gap_m", "positive_s", "launch_s", "restop_s", "move_m",
                                              "terminal_stop", "final_gap_m", "contact_s", "impact_kph", "end_s",
                                              "can_invalid", "rx_invalid", "blocked")},
          "first_cap_s": cr.sec(cr.first(reduced)), "cap_ticks": int(reduced.sum()), "latched_s": cr.sec(onset),
          "first_vote_s": cr.sec(action), "used": int(used.sum()), "at_kph": None if at is None else float(c["v_true"][at]*3.6),
          "at_m": None if at is None else float(c["x"][at]-c["x"][START]), "last_kph": float(c["v_true"][-1]*3.6),
          "peak_kph": max(float(c["v_true"][START:].max()*3.6), old["impact_kph"] or 0.),
          **{k: switch[k] for k in ("rest_switches", "rest_positive", "relaunch_s")}}


def prefix(a, b, n, *, geometry=True):
  ev.same(a[0], b[0], n, geometry=geometry)
  if (a[0][2][:n] != b[0][2][:n] or a[1][:n] != b[1][:n] or a[3][:n] != b[3][:n]
      or [d for d in a[2] if d.frame < n] != [d for d in b[2] if d.frame < n]):
    raise ValueError("Different decisions before different inputs")


def difference(left, right, fields):
  length = min(len(left[0].t), len(right[0].t))
  return cr.first(np.logical_or.reduce([left[0].cols[k][:length] != right[0].cols[k][:length] for k in fields]))


def compare(t, baseline, candidate):
  a, b = baseline[0], candidate[0]
  n = min(len(a[2]), len(b[2]))
  first = cr.first(np.array(candidate[3][:n]) < b[0].cols["a_target"][:n])
  prefix(baseline, candidate, n if first is None else first)
  if first is None:
    if len(a[2]) != len(b[2]) or a[4] != b[4]:
      raise ValueError("Different motion without different targets")
  elif (a[2][first] != b[2][first] or a[3][first//5] != b[3][first//5] or baseline[1][first] != candidate[1][first]
        or a[0].cols["a_target"][first] != b[0].cols["a_target"][first]):
    raise ValueError("Inputs differ on first cap")
  command = difference(a, b, ("accel_cmd", "long_state"))
  delivery = difference(a, b, ("pcm_cmd", "permit_braking"))
  motion = difference(a, b, ("v_true",))
  if ((command is not None and (first is None or command < first))
      or (delivery is not None and (command is None or delivery < command or not a[0].cols["acc_sent"][delivery]))
      or (motion is not None and (delivery is None or motion <= delivery))):
    raise ValueError("Unexpected ordering")
  return {**stamp(t), "first_cap_s": cr.sec(first), "command_s": cr.sec(command), "delivery_s": cr.sec(delivery), "motion_s": cr.sec(motion),
          "base_at_cap": None if first is None else float(baseline[3][first]),
          "new_at_cap": None if first is None else float(candidate[3][first])}


def sensitivity(t, live, source):
  """Score the static obstacle both with feedback and with the base sequence of requests."""
  if t.case.world != "roll8":
    raise ValueError("Need full matched trajectories")
  cols = live[0][0].cols
  location = float(cols["x"][START]+cols["gap"][START])
  if abs(location - 23.5) > 1e-9:
    raise ValueError("Wrong initial position")
  live_out = obstacle(cols["x"], cols["v_true"], location)
  x, v = replay(t, source[0], exact=t.profile == "base")
  fixed = obstacle(x, v, location)
  command = difference(live[0], source[0], ("pcm_cmd", "permit_braking"))
  motion = cr.first(v != cols["v_true"])
  if motion is not None and (command is None or motion <= command):
    raise ValueError("Feedback acted before a changed request")
  return {**stamp(t), **live_out, **{f"fixed_{k}": v for k, v in fixed.items()},
          "response_s": cr.sec(command), "feedback_s": cr.sec(motion)}


def twin(t, physical, observed, alternate):
  """Match independently generated ghost or exit runs to the real forward movement."""
  record = observed[0]
  r = record[0]
  prefix(physical, observed, len(r.t), geometry=False)
  if t.case.world == "ghost":
    if (alternate["contact_s"] is not None) != r.collided:
      raise ValueError("Unmatched hidden obstacle")
    if r.collided:
      dt, v = cr.contact(r.cols["gap"][-1], r.cols["v_true"][-1], record[4])
      if abs(alternate["contact_s"]-r.t[-1]-dt) > 1e-8 or abs(alternate["impact_kph"]-3.6*v) > 1e-8:
        raise ValueError("Different first contact")
    elif abs(alternate["gap_m"]-r.cols["gap"][-1]) > 1e-8:
      raise ValueError("Different final clearance")
  elif t.case.world != "exit" or r.collided or len(r.t) != cr.END or np.isfinite(r.cols["gap"][t.case.cut:]).any():
    raise ValueError("Expected an actual exit")
  return {**stamp(t), "paired_to": "roll8", "common_ticks": len(r.t), "contact": r.collided}
