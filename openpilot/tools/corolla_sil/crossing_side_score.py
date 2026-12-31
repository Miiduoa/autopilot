"""Score both sides of the instant the front reaches the crossing, including side contact."""
import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_rays as rays, crossing_rays_score as old, crossing_side as side
from openpilot.tools.corolla_sil import moving_trace, recovery_single


def references(reports):
  saved = {}
  for filename in ("crossing_rays", "crossing_rays_sweep"):
    for r in bound_report.read(reports/(filename+".csv")):
      if r["rule"] == "watch":
        name = r["scene"] if "scene" in r else "turn"+r["turn"]
        if name in side.NAMES:
          key = r["plant"], int(r["delay"]), name
          if key in saved:
            raise ValueError("Duplicate baseline")
          saved[key] = r
  if len(saved) != 4*(len(side.TURNS)+len(side.HAZARD)+len(side.CLEAR)-2):
    raise ValueError("Missing baseline")
  return saved


def cross(t, travel, edge, end):
  """First crossing from below with linear interpolation as in the contact oracle."""
  indices = np.flatnonzero(travel >= edge)
  if not len(indices):
    return None
  j = int(indices[0])
  if j == 0 or travel[j] <= travel[j-1]:
    raise ValueError("Expected nonzero forward crossing")
  when = float(t[j-1]+(edge-travel[j-1])*(t[j]-t[j-1])/(travel[j]-travel[j-1]))
  return when if when <= end+1e-10 else None


def exposure(result, frames, delay, s):
  """Observe diagnostics even after line selection is no longer possible. Never count after contact."""
  end = s["contact_s"] if s["contact_s"] is not None else result.t[-1]
  release = s["release_s"]
  t, x = result.t, result.cols["x"]
  front = cross(t, x, rays.LINE, end)
  tail = cross(t, x, rays.LINE+5.23, end)
  received = [side.Sample(rays.Evidence())]*delay + frames[:-delay]
  keep = (t[::10] <= end+1e-10) & (t[::10] > (release if release is not None else end))
  extra = moving_trace.first(keep & np.array([f.scan >= 3 for f in received]), 10)
  camera = moving_trace.first(keep & np.array([f.camera.nearby >= 3 for f in received]), 10)
  return {"front_s": front, "tail_s": tail, "scan_s": extra, "camera_s": camera,
          "past_m": s["advanced_m"]-rays.LINE if front is not None else None}


def rear_row(result, ref):
  """Post-stop follower resets 1 m behind at t=9 s. Compare matched vs original watch speed."""
  initial = old.following(result, ref, 15., 0)
  later = old.following(result, ref, 15., 900)
  return {"approach_m": initial["same_gap_m"], "approach_s": initial["same_hit_s"],
          **{k.replace("timeout_", "watch_"): v for k, v in later.items()}}


def score(batches, reports):
  saved = references(reports)
  rows, rear = [], []
  serial = 0
  for plant, delay, archive, output in batches:
    refs = {name: (archive[idx][0], flags) for name, rule, idx, _, flags in output if rule == "watch"}
    for name, rule, idx, frames, flags in output:
      result = archive[idx][0]
      base, ordinary = refs[name]
      diff = moving_trace.first(flags != ordinary, 10)
      recovery_single.check_prefix(result, base, diff)
      if diff is not None and not flags[round(diff*10)]:
        raise ValueError("An original veto was dropped at first divergence")
      world = side.scene(name)
      stats = old.measure(world, delay, [f.camera for f in frames], result, flags)
      key = plant, delay, name
      if rule == "watch" and key in saved:
        moving_trace.verify(stats, saved.pop(key))
      cols = {"plant": plant, "delay": delay, "scene": name, "rule": rule, "run": serial+idx+1}
      rows.append({**cols, "diff_s": diff, **stats, **exposure(result, frames, delay, stats)})
      if name in side.CLEAR:
        if stats["contact_s"] is not None:
          raise ValueError("Unexpected occupied control")
        rear.append({**cols, **rear_row(result, base)})
    serial += len(archive)
  if saved:
    raise ValueError("Unverified controls")
  return rows, rear
