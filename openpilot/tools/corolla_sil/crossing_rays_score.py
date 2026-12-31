"""Score first touch, release, secondary lead loss and the cost of waiting after the crossing clears."""
from dataclasses import replace

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_rays as rays, moving_clearance, moving_replay, moving_trace
from openpilot.tools.corolla_sil import rebound_follow, recheck_response, recovery_single


def references(reports):
  rows = bound_report.read(reports/"crossing_restart.csv")
  prior = {(r["plant"], int(r["delay"]), int(r["kph"])): r for r in rows
           if (r["seq"], r["start"], r["rule"]) == ("17", "10", "hold")}
  if len(prior) != 8:
    raise ValueError("Missing steady reference")
  return prior


def verify(result, gt, prior):
  piece = replace(result, t=result.t[:1301], cols={name: v[:1301] for name, v in result.cols.items()})
  s = moving_replay.score(gt[:131], piece, -moving_replay.BUMPER)
  fields = ("stop_s", "restart_s", "contact_s", "impact_kph", "terminal_stop")
  moving_trace.verify({**{k: s[k] for k in fields}, **recheck_response.deceleration(piece, s["end_s"]),
                       "remain_m": rays.LINE-s["advanced_m"]}, prior)


def measure(world, delay, frames, result, gate):
  gt = world.scene.gt
  stats = moving_replay.score(gt, result, -moving_replay.BUMPER)
  end = stats["end_s"]
  x = result.cols["x"]
  near = moving_clearance.closest(gt, x+moving_replay.BUMPER)
  if (near is not None and near[0] == 0.) != stats["contact"]:
    raise ValueError("Inconsistent closest approach")
  t, c = result.t, result.cols
  received = [rays.Evidence()]*delay+frames[:-delay]
  warning = np.array([r.warning for r in received])
  if (warning & ~gate).any():
    raise ValueError("Advisory dropped")
  last = end+1e-10
  before = (t[::10] <= last) & (x[::10] < rays.LINE)
  cleared = np.r_[False, gate[:-1] & ~gate[1:]] & before
  first = moving_trace.first(cleared, 10)
  after = np.zeros(len(gate), bool) if first is None else before & (t[::10] > first)
  lost = np.r_[False, warning[:-1] & ~warning[1:]]
  # The PCM request is sampled only on an actual simulated delivery.
  stop = stats["stop_s"]
  rearm = moving_trace.first(gate & after, 10)
  central = moving_trace.first(warning & after, 10)
  positive = (c["acc_sent"] > 0) & (c["pcm_cmd"] > 0.) & (t <= last)
  launch = moving_trace.first(positive & (t >= stop), 100) if stop is not None else None
  brake = (c["acc_sent"] > 0) & (c["pcm_cmd"] <= -.5) & (t <= last)
  second = moving_trace.first(brake & (t >= rearm), 100) if rearm is not None else None
  fields = ("stop_s", "restart_s", "restarts", "terminal_stop", "contact_s", "impact_kph", "contact_id", "contact_type")
  return {**{k: stats[k] for k in fields}, "lost_s": moving_trace.first(lost & before, 10),
          "release_s": first, "positive_s": launch, "rearm_s": rearm, "central_s": central, "brake_s": second,
          "min_m": None if near is None else near[0], "advanced_m": stats["advanced_m"],
          "passed_s": moving_trace.first((x > rays.LINE+5.23) & (t <= last), 100)}


def following(result, base, end, index):
  """Two independent initial conditions. The post-stop arm is reset at a fixed clock."""
  keep = result.t <= end+1e-10
  lead = result.cols["v_true"][keep]
  if len(lead) <= index+1:
    raise ValueError("Follower starts beyond first event")
  v = lead[index:]
  gap = 1. if index else 10.
  copied = v.copy()
  assumed = float(base.cols["v_true"][index])
  # One alternative starts with the same speed. Another has the speed of the
  # corresponding timeout vehicle. First 1.5 s preserve the hypothetical prehistory.
  answer = {}
  for tag, initial in (("same", float(v[0])), ("timeout", assumed)):
    copied[0] = initial
    rear = rebound_follow.follow(copied, 1.5, 2.5)
    m = rebound_follow.measure(v, rear, gap)
    answer[tag+"_kph"] = initial*3.6
    answer[tag+"_gap_m"] = m["min_gap_m"]
    answer[tag+"_hit_s"] = None if m["contact_s"] is None else index/100.+m["contact_s"]
    answer[tag+"_closing_kph"] = m["closing_kph"]
  return answer


def tables(batches, reports):
  prior = references(reports)
  rows, rear = [], []
  serial = 0
  for config, memo, output in batches:
    plant, delay, kph, spacing, _, _ = config
    pairs = {name: memo[i] for name, rule, i, _ in output if rule == "expire"}
    for name, rule, idx, frames in output:
      result, gate = memo[idx]
      base, ordinary = pairs[name]
      diff = moving_trace.first(gate != ordinary, 10)
      recovery_single.check_prefix(result, base, diff)
      if diff is not None and not gate[round(diff*10)]:
        raise ValueError("First change must add protection")
      world = rays.world(name, kph)
      if name == "stay" and rule == "expire":
        verify(result, world.scene.gt, prior[plant, delay, kph])
      stats = measure(world, delay, frames, result, gate)
      key = {"plant": plant, "delay": delay, "kph": kph, "spacing": spacing, "scene": name, "rule": rule, "run": serial+idx+1}
      rows.append({**key, "diff_s": diff, **stats})
      end = stats["contact_s"] or result.t[-1]
      if kph == 20 and spacing == 10 and name in ("exit", "false", "curb", "screen"):
        initial = following(result, base, end, 0)
        rear.append({**key, "approach_hit_s": initial["same_hit_s"], "approach_gap_m": initial["same_gap_m"],
                     **following(result, base, end, 900)})
    serial += len(memo)
  return rows, rear
