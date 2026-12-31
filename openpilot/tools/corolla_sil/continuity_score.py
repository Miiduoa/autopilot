"""Score receipt recovery before contact. A rear vehicle is an independent counterfactual."""
import numpy as np

from openpilot.tools.corolla_sil import continuity as con, crowd_score, moving_trace, view_replay, view_restart
from openpilot.tools.corolla_sil.moving_gate import BUMPER


def starts(cases, reports):
  saved = view_replay.bound_report.read(reports/"view_restart.csv")
  values = {}
  for case in cases:
    row, = [r for r in saved if r["run"] == case.name and r["arm"] == "normal" and r["pose"] == "integrated"]
    n = len(case.world.actors)
    start = view_restart.onset(float(row["stop_s"]), n)
    if start+case.delay+con.DURATION+con.COUNT >= n or start+case.world.scene.start != int(row["start_frame"]):
      raise ValueError("Unexpected outage clock")
    values[case.name] = start
  return values


def first(indices, rate):
  return None if not len(indices) else int(indices[0])/rate


def audit(case, start, fault, policy, trial, states, reports):
  """Compare against older standstill experiments, independent of this run's vehicle history."""
  stream, (m, result, log) = trial
  saved = view_replay.bound_report.read(reports/"view_restart.csv")
  normal, = [r for r in saved if r["run"] == case.name and r["arm"] == "normal" and r["pose"] == "integrated"]
  moving_trace.verify({"stop_s": m["stop_s"], "start_s": start/10.}, normal)
  if fault == "unmarked":
    previous, = [r for r in saved if r["run"] == case.name and r["arm"] == "out" and r["pose"] == "integrated"]
    moving_trace.verify({k: m[k] for k in ("stop_s", "end_s", "restarts", "occupied_restarts", "contact_s", "impact_kph")}, previous)
    if any(state.extra or state.blocked for state in states):
      raise ValueError("Unexpected intervention without fault signal")
  if case.name == "107" and policy == "flag" and fault in ("recover", "silent"):
    name = "flag" if fault == "recover" else "silent"
    for row in view_replay.bound_report.read(reports/"view_restart_hold.csv"):
      if row["mode"] != name:
        continue
      pose = "" if row["pose"] == "integrated" else "gps_"
      changed = [i for i, s in enumerate(states) if s.extra]
      moving_trace.verify({"hold_s": changed[0]/20., "last_hold_s": changed[-1]/20.,
                           "contact_s": m[pose+"contact_s"], "impact_kph": m[pose+"impact_kph"]}, row)

  # Recompute all blocked states solely from deliveries and the earlier position.
  history = []
  for i, (state, decision) in enumerate(zip(states, log, strict=True)):
    f = i//2-stream.delay
    if i%2 == 0 and f >= 0:
      packet = stream.world.camera.receipts[f]
      expected = packet.valid
      if policy != "flag":
        expected &= packet.stamp == f and (packet.boxes > 0 if policy == "any" else packet.agrees)
      if state.eligible != expected or packet.boxes != len(stream.points[f]):
        raise ValueError("Receipt differs from tracker or expected evidence")
      history.append(expected)
    if i%2 and state != states[i-1] and result.cols["x"][i*5] == result.cols["x"][(i-1)*5]:
      raise ValueError("Evidence changed between deliveries at rest")
    if state.extra and (decision.line is None or not state.blocked):
      raise ValueError("Unexplained hold")
  if fault == "unmarked":
    return
  anchor = (start+stream.delay)*2-1
  stationary = result.cols["x"][5*anchor]
  if log[anchor].line is None or not states[anchor+1].blocked:
    raise ValueError("Standstill protection not armed")
  qualified = False
  for f in range(start, len(history)):
    tick = 2*(f+stream.delay)
    if result.cols["x"][5*tick] != stationary:
      break
    count = 1 if policy == "flag" else con.COUNT
    ok = all(history[f+1-count:f+1])
    qualified = ok or (qualified and policy != "monitor")
    if states[tick].blocked == qualified:
      raise ValueError("Release differs from independent history check")


def score(case, start, fault, policy, trial, states):
  stream, (m, result, log) = trial
  scene = stream.world.scene
  end = view_replay.horizon(m)
  last = int(np.searchsorted(result.t, end+1e-10))-1
  stop = round(m["stop_s"]*100)
  speed = result.cols["v_true"]
  front = result.cols["x"]+BUMPER
  restarts, launch, _, _ = view_restart.events(speed, log, stop, last)
  arrival = start+con.DURATION+case.delay
  visible = stream.world.camera.receipts[start+con.DURATION:last//10+1-case.delay]
  ticks = range(2*arrival, last//5+1, 2)
  releases = [i for i in ticks if states[i-1].blocked and not states[i].blocked]
  relocks = [i for i in ticks if not states[i-1].blocked and states[i].blocked]
  active = [i for i, state in enumerate(states[:last//5+1]) if state.extra]
  first_report = [t for t in ticks if stream.reports[t//2-case.delay]]
  # Mark a measurable displacement separately from numerical movements above zero.
  moved = np.flatnonzero(front[stop:last+1]-front[stop] >= .1)+stop
  rear = view_replay.follower(case, policy, trial)
  row = {"run": case.name, "fault": fault, "policy": policy, "delay_s": case.delay/10.,
         "stop_s": m["stop_s"], "loss_s": None if fault == "unmarked" else (start+case.delay)/10.,
         "return_s": arrival/10. if fault != "unmarked" else None,
         "until_s": end, "frames": len(visible), "nonempty": sum(r.boxes > 0 for r in visible),
         "agree": sum(r.agrees for r in visible), "agree_blank": sum(r.agrees and r.boxes == 0 for r in visible),
         "eligible": sum(states[t].eligible for t in ticks),
         "report_s": first(first_report, 20), "release_s": first(releases, 20), "relock_s": first(relocks, 20),
         "extra_ticks": len(active), "starts": len(restarts), "launch_s": first(restarts, 100), "move_s": first(moved, 100),
         "travel_m": float(np.interp(end, result.t, front)-front[stop]), "rear_s": rear["d15_contact_s"]}
  for prefix, gt in (("", scene.gt), ("gps_", scene.gps_gt)):
    check = crowd_score.score(gt, result, -BUMPER)
    if check["contact_s"] != m[prefix+"contact_s"]:
      raise ValueError("Inconsistent pedestrian scoring")
    row[prefix+"at_launch"] = view_restart.ahead(gt, launch, front)
    row[prefix+"occupied"] = sum(view_restart.ahead(gt, int(i), front) != "-" for i in restarts)
    row.update({prefix+k: check[k] for k in ("contact_s", "contact_ids", "contact_type", "impact_kph")})
  return row
