"""Separate finite follower speed response from pure time lag, up to closest approach."""
import numpy as np

from openpilot.tools.corolla_sil import edge_rear, lattice, rebound_follow, view_replay

REACTION = 1.5
BRAKE = 2.5
GAP = 10.


def distance(speed, t):
  """Integrate a linearly interpolated 100 Hz velocity through a fractional tick."""
  if not np.isfinite(t) or not 0 <= t <= (len(speed)-1)*.01+1e-10:
    raise ValueError("Outside speed record")
  k = min(int(t*100.), len(speed)-1)
  start = .005*float(np.sum(speed[:k]+speed[1:k+1]))
  if k == len(speed)-1:
    return start
  dt = t-.01*k
  return start+dt*float(speed[k]+50.*dt*(speed[k+1]-speed[k]))


def budget(lead, lagged, rear, t):
  reference = distance(lagged, t)
  delay = reference-distance(lead, t)
  limits = distance(rear, t)-reference
  return {"lag_m": delay, "limits_m": limits, "gap_m": GAP-delay-limits}


def costs(case, name, trial):
  _, (m, result, _) = trial
  if (m["contact"] or m["gps_contact"] or view_replay.horizon(m) != 6. or
      not np.allclose(result.t, np.arange(601)*.01, atol=1e-10, rtol=0.)):
    raise ValueError("Expected complete 0013/279 record without pedestrian contact")
  lead = result.cols["v_true"]
  lagged = lead[np.maximum(0, np.arange(len(lead))-round(REACTION*100))]
  rear = rebound_follow.follow(lead, REACTION, BRAKE)
  stats = edge_rear.score(lead, REACTION, BRAKE)
  hit = stats["contact_s"]
  end = stats["closest_s"] if hit is None else hit
  data = budget(lead, lagged, rear, end)
  if abs(data["gap_m"]-stats["min_gap_m"]) > 1e-8:
    raise ValueError("Gap budget differs from continuous contact oracle")
  row = {"run": case.name, "profile": name, "end_s": end, "contact": hit is not None,
         "closing_kph": stats["closing_kph"], **data}
  samples = []
  if case.name == lattice.TARGET:
    for t in [*result.t[::5][result.t[::5] < end-1e-10], end]:
      values = budget(lead, lagged, rear, float(t))
      samples.append({"profile": name, "t": float(t), "accel": float(np.interp(t, result.t, result.cols["a_true"])),
                      "lead_kph": 3.6*float(np.interp(t, result.t, lead)),
                      "rear_kph": 3.6*float(np.interp(t, result.t, rear)), **values})
  return row, samples


def report(case, trials):
  if (case.world.scene.key, case.world.scene.start) != (13, 279):
    return [], []
  rows, samples = [], []
  for name, trial in trials.items():
    row, timeline = costs(case, name, trial)
    rows.append(row)
    samples.extend(timeline)
  return rows, samples
