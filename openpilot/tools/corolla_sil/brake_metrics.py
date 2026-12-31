"""Audit same-state votes, delivered values, stationary mode changes and contacts in the SIL."""
import numpy as np

from openpilot.tools.corolla_sil import brake_choice as bc, cruise_restart as cr, departure_metrics as met, lead_evidence as ev, sim


def audit(trial, ordinary, method, eligible):
  record, states, decisions = trial
  r, _, history, samples, _ = record
  c = r.cols
  use = np.zeros(len(history), dtype=bool)
  if method in bc.METHODS or method == "rest":
    if [x.frame for x in decisions] != eligible:
      raise ValueError("Missing triggered comparisons")
    moved, pos = False, 0
    for i, (ready, stopped, _, planner, previous) in enumerate(history):
      if not ready or not states[i].latched:
        moved = False
      elif not stopped:
        moved = True
      if pos == len(decisions) or decisions[pos].frame != i:
        continue
      check = decisions[pos]
      pos += 1
      a, b = check.ordinary, check.additional
      if planner or previous or not ready or not states[i].latched or a.stopping or not b.stopping:
        raise ValueError("Invalid comparison inputs")
      if check.used != bc.compare(method, a, b, rest=moved and stopped):
        raise ValueError("Unaccounted mode change")
      use[i] = check.used
      selected = b if check.used else a
      if selected.control != c["accel_cmd"][i] or selected.control > a.control:
        raise ValueError("Unexpected selected control")
      for option in (a, b):
        if (option.pcm is not None) != bool(c["acc_sent"][i]):
          raise ValueError("Wrong decision phase")
      if selected.pcm is not None:
        if abs(selected.pcm-c["pcm_cmd"][i]) > .000501 or selected.permit != bool(c["permit_braking"][i]):
          raise ValueError("Decoded request not accounted for")
  elif method == "depart":
    use[eligible] = True
  elif method != "progress":
    raise ValueError("Unknown comparison")
  stop = [bool(raw or hold or use[i]) for i, (_, _, _, raw, hold) in enumerate(history)]
  if not np.array_equal(c["long_state"][cr.START:] == sim.LongCtrlState.stopping, stop[cr.START:]):
    raise ValueError("Original or selected stop not honored")
  action = cr.first(use)
  n = len(history) if action is None else action
  if action is None and len(ordinary[2]) != n:
    raise ValueError("Unexplained divergence")
  ev.same(record, ordinary, n, geometry=True)
  if history[:n] != ordinary[2][:n]:
    raise ValueError("Prior state differs")
  if action is not None and (history[n] != ordinary[2][n] or samples[n//5] != ordinary[3][n//5]):
    raise ValueError("Observations differ on intervention")
  return action, use


def first_delivery(record, ordinary, action, used):
  fields = ("first_vote_s", "first_send_s", "base_control", "voted_control", "base_pcm", "voted_pcm", "used_at_send")
  if action is None:
    return dict.fromkeys(fields)
  a, b = ordinary[0].cols, record[0].cols
  sent = cr.first(b["acc_sent"] == 1., action)
  if sent is None or sent-action > 2 or sent >= len(ordinary[0].t) or not a["acc_sent"][sent]:
    raise ValueError("Invalid first delivered sample")
  if a["a_target"][action] != b["a_target"][action] or any(a[k][sent] != b[k][sent] for k in ("x", "v_true", "a_true")):
    raise ValueError("Motion differs before receipt")
  return dict(zip(fields, [cr.sec(action), cr.sec(sent), float(a["accel_cmd"][action]), float(b["accel_cmd"][action]),
                           float(a["pcm_cmd"][sent]), float(b["pcm_cmd"][sent]), bool(used[sent])], strict=True))


def changes(c, start, restop):
  switches = np.diff(c["long_state"], prepend=c["long_state"][0]) != 0.
  ticks = np.arange(len(switches))
  stationary = c["v_true"] == 0.
  stable = (ticks > restop) & stationary & np.roll(stationary, 1) if restop is not None else np.zeros_like(switches)
  late = stable & (c["acc_sent"] == 1.)
  return {"switches": int(switches[start:].sum()), "rest_switches": int((switches & stable).sum()),
          "rest_positive": int((late & (c["pcm_cmd"] > 0.)).sum()), "rest_packets": int(late.sum()),
          "rest_max": float(c["pcm_cmd"][late].max()) if late.any() else None,
          "relaunch_s": cr.sec(cr.first(c["v_true"] > 0., restop)) if restop is not None else None}


def score(case, vehicle, method, trial, ordinary):
  record, states, decisions = trial
  r = record[0]
  c = r.cols
  key = met.stamp(case, vehicle, method, None)
  old = ev.score(case.world, vehicle, "progress", record, ordinary)
  met.reconstruct(record, vehicle)
  onset, eligible = met.audit(case, "progress" if method == "progress" else "depart", (record, states), ordinary)
  action, used = audit(trial, ordinary, method, eligible)
  sent = [d for d in decisions if d.additional.pcm is not None]
  higher = [d for d in sent if d.used and d.additional.pcm > d.ordinary.pcm]
  start = case.cut if case.cut is not None else cr.START
  restop = None if old["restop_s"] is None else round(old["restop_s"]*100)
  row = {**key, **{k: old[k] for k in ("stop_s", "positive_s", "launch_s", "restop_s", "move_m", "final_gap_m",
                                      "terminal_stop", "contact_s", "impact_kph", "end_s", "can_invalid", "rx_invalid", "blocked")},
         "latched_s": cr.sec(onset), "eligible": len(eligible), "used": int(used.sum()),
         "sent_checks": len(sent), "skipped": len(eligible)-int(used.sum()),
         "higher_selected": len(higher), "higher_moving": int(sum(c["v_true"][d.frame] > 0. for d in higher)),
         "higher_by_001": sum(d.additional.pcm-d.ordinary.pcm > .001 for d in higher),
         **first_delivery(record, ordinary, action, used), **changes(c, start, restop)}
  follower = [] if case.world != "exit" else [{**key, **v} for v in met.rear(c["v_true"][start:])]
  return row, follower

def first_difference(left, right, methods):
  """Check both branch predictions against independent complete runs at their first disagreement."""
  (a, la, da), (b, lb, db) = left, right
  j = next((k for k, (x, y) in enumerate(zip(da, db, strict=False)) if x != y), None)
  n = da[j].frame if j is not None else len(a[2])
  ev.same(a, b, n, geometry=True)
  if la[:n] != lb[:n] or a[2][:n] != b[2][:n]:
    raise ValueError("Initial histories differ")
  row = {"reference": methods[0], "alternative": methods[1], "differ_s": None, "speed": None, "wheel_stop": None,
         "reference_used": None, "alternative_used": None, "delivery_s": None, "motion_s": None,
         **{f"{kind}_{k}": None for kind in ("ordinary", "additional")
            for k in ("control", "limited", "integral", "pcm", "permit", "decoded")}}
  if j is None:
    if len(b[2]) != n or da != db or a[0].collided != b[0].collided or a[4] != b[4]:
      raise ValueError("Different endpoints without a different vote")
    return row
  x, y = da[j], db[j]
  if (n != y.frame or x.used == y.used or x.ordinary != y.ordinary or x.additional != y.additional
      or a[2][n] != b[2][n] or a[3][n//5] != b[3][n//5] or la[n] != lb[n]
      or a[1][n] != b[1][n] or x.ordinary.pcm is None):
    raise ValueError("Unmatched alternatives")
  ca, cb = a[0].cols, b[0].cols
  if any(ca[k][n] != cb[k][n] for k in ("v_true", "x", "a_true", "a_target", "vEgo", "aEgo")):
    raise ValueError("Different inputs on a diverging vote")
  end = min(len(a[2]), len(b[2]))
  delivered = cr.first((ca["pcm_cmd"][:end] != cb["pcm_cmd"][:end]) | (ca["permit_braking"][:end] != cb["permit_braking"][:end]))
  motion = cr.first(ca["v_true"][:end] != cb["v_true"][:end])
  if ((delivered is not None and (delivered < n or not ca["acc_sent"][delivered] or not cb["acc_sent"][delivered]))
      or (motion is not None and (delivered is None or motion <= delivered))):
    raise ValueError("Unexplained delivery or motion")
  row.update(delivery_s=cr.sec(delivered), motion_s=cr.sec(motion))
  row.update(differ_s=cr.sec(n), speed=float(ca["v_true"][n]), wheel_stop=a[2][n][1],
             reference_used=x.used, alternative_used=y.used)
  for d, c in ((x, ca), (y, cb)):
    kind, branch = ("additional", d.additional) if d.used else ("ordinary", d.ordinary)
    if (not c["acc_sent"][n] or c["accel_cmd"][n] != branch.control or abs(branch.pcm-c["pcm_cmd"][n]) > .000501
        or branch.permit != bool(c["permit_braking"][n])):
      raise ValueError("Unmatched independent delivery")
    row.update({f"{kind}_{k}": getattr(branch, k) for k in ("control", "limited", "integral", "pcm", "permit")})
    row[f"{kind}_decoded"] = float(c["pcm_cmd"][n])
  return row
