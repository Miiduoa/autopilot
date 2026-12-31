"""Grouped speed, delayed reach and alert burden metrics. No actuation or label-based predictions."""
from collections import Counter
from itertools import pairwise

import numpy as np

from openpilot.tools.corolla_sil import parallax_reach as pr


def profiles(axis, data):
  """For each finite window report the inward component as well as absolute lateral motion."""
  for subset, selected in (("all", data), ("slow", [r for r in data if r.slow]), ("moving_car", [r for r in data if not r.slow]),
                           ("clear", [r for r in data if r.occlusion == 0]), ("stereo", [r for r in data if r.image]),
                           ("paired", [r for r in data if r.peak is not None]), ("blind", [r for r in data if r.blind])):
    for length in (1, 5, 10, "entry", "required"):
      runs = [(r, r.entry if isinstance(length, str) else length) for r in selected]
      finite = [(r, k) for r, k in runs if 0 < k < len(r.path)]
      v = np.array([r.required() if length == "required" else r.inward(k) for r, k in finite])
      if not len(v):
        continue
      m = int(np.argmax(v))
      r, k = finite[m]
      positive = v[v > 0.]
      yield {"axis": axis, "group": subset, "step": length, "anchors": len(selected), "valid": len(v),
             "inward": len(positive), "abs_p95": np.percentile(abs(v), 95), "in_p50": np.median(positive) if len(positive) else None,
             "in_p95": np.percentile(positive, 95) if len(positive) else None, "max_in": v[m], "seq": r.seq, "id": r.pid,
             "t": r.t, "k": k, "x0": r.path[0, 0], "x1": r.path[k, 0], "occ": r.occlusion, "max_posacc": r.pose_error[:k+1].max(),
             **{f"in_gt_{int(speed*10)}": int((v > speed+pr.EPS).sum()) for speed in pr.SPEEDS},
             **{f"abs_gt_{int(speed*10)}": int((abs(v) > speed+pr.EPS).sum()) for speed in pr.SPEEDS}}


def stage(r, v):
  """For a future positive: which gates prevent the measured cone from covering its time?"""
  if r.entry <= 0 or not r.image:
    raise ValueError("A scored entry is required")
  if r.peak is None:
    return "miss"
  if r.peak.z >= 8.:
    return "depth"
  if not r.peak.reaches[pr.SPEEDS.index(v)]:
    return "width"
  if not pr.reachable(r.peak.x, r.peak.z, v, r.entry):
    return "late_bound"
  return "covered"


def coverage(axis, data):
  for subset, selected in (("stereo", [r for r in data if r.image]), ("slow", [r for r in data if r.image and r.slow]),
                           ("blind", [r for r in data if r.image and r.blind]), ("seen", [r for r in data if r.image and not r.blind])):
    arrived = [r for r in selected if r.entry > 0]
    excluded = [r for r in selected if r.entry == 0]
    unknown = [r for r in selected if r.entry < 0]
    for j, speed in enumerate(pr.SPEEDS):
      reasons = Counter(stage(r, speed) for r in arrived)
      hit = [r for r in arrived if r.peak and r.peak.reaches[j]]
      aligned = [r for r in arrived if stage(r, speed) == "covered"]
      yield {"axis": axis, "group": subset, "speed": speed, "anchors": len(selected), "entered": len(arrived),
             "out": len(excluded), "censored": len(unknown), "id_count": len({(r.seq, r.pid) for r in arrived}),
             "truth_bound": sum(r.required() <= speed+pr.EPS for r in arrived),
             **{k: reasons[k] for k in ("miss", "depth", "width", "late_bound", "covered")},
             "hit": len(hit), "extra": sum(not r.alarm for r in hit), "was_plus": sum(bool(r.peak and r.peak.plus) for r in arrived),
             "was_alarm": sum(bool(r.alarm) for r in arrived), "out_hit": sum(bool(r.peak and r.peak.reaches[j]) for r in excluded),
             "censored_hit": sum(bool(r.peak and r.peak.reaches[j]) for r in unknown),
             **{f"{k}{d}": sum(r.entry > d for r in group) for k, group in (("hit", hit), ("covered", aligned), ("possible", arrived))
                for d in (2, 5)}}


def no_actor(scene):
  """R38/R37 empty comparison extended to the origin. Include all typed boxes, even non-pedestrians."""
  radius = np.einsum("nij,nj->ni", abs(scene.axes), scene.radius)
  x, _, z = scene.centers.T
  return not ((abs(x) <= 1.7+radius[:, 0]) & (z+radius[:, 2] >= 0.) & (z-radius[:, 2] <= 20.5)).any()


def controls(seq, scenes, shots, speed):
  """Evaluate added warnings without requiring any peak-to-truth assignment."""
  clear = np.array([no_actor(s) for s in scenes])
  if len(clear) != len(shots) or len(speed) != len(shots):
    raise ValueError("Missing truth or camera data")
  t = np.arange(1, len(clear))
  empty = np.array([i+pr.HORIZON < len(clear) and clear[i:i+pr.HORIZON+1].all() for i in t])
  base = np.array([s.alarm for s in shots[1:]])
  for j, v in enumerate(pr.SPEEDS):
    hit = np.array([s.reach[j].any() for s in shots[1:]])
    row = {"seq": seq, "speed": v}
    for name, mask in (("all", t > 0), ("now", clear[1:]), ("empty", empty), ("slow", empty & (speed[1:] < .1))):
      row.update({f"{name}_{k}": int((mask & value).sum()) for k, value in
                  (("n", mask), ("base", base), ("hit", hit), ("extra", hit & ~base))})
    yield row


def clock(axis, records):
  """When alternative camera positions disagree, keep the three clocks for the same capture."""
  for subset, selected in (("all", records), ("slow", [p for p in records if p[0].slow]), ("stereo", [p for p in records if p[0].image])):
    for j, other in enumerate(pr.AXES):
      if axis == other:
        continue
      times = [r[pr.AXES.index(axis)].entry for r in selected]
      comparison = [r[j].entry for r in selected]
      states = Counter((np.sign(a), np.sign(b)) for a, b in zip(times, comparison, strict=True))
      diffs = [b-a for a, b in zip(times, comparison, strict=True) if a > 0 and b > 0]
      yield {"axis": axis, "other": other, "group": subset, "anchors": len(selected),
             **{a+"_"+b: states[i, k] for i, a in ((1, "in"), (0, "out"), (-1, "cut"))
                for k, b in ((1, "in"), (0, "out"), (-1, "cut"))},
             "earlier": sum(d < 0 for d in diffs), "later": sum(d > 0 for d in diffs),
             "min_delta": min(diffs) if diffs else None, "max_delta": max(diffs) if diffs else None}


def details(groups, direct):
  """First matched measurement within the last two seconds of each recorded moving-axis entry."""
  index = {(r.seq, r.pid, r.t): trio for trio in groups for r in trio[:1]}
  for row in direct:
    key, pid, entry = (int(row[k]) for k in ("seq", "id", "enter"))
    start = max(int(row["start"]), entry-pr.HORIZON, 1)
    anchors = [index[key, pid, t] for t in range(start, entry)]
    if not anchors or any(a[0].entry != entry-a[0].t for a in anchors):
      raise ValueError("Inconsistent near crossing")
    first = next((a for a in anchors if a[0].peak), None)
    peak = first[0].peak if first else None
    yield {"seq": key, "id": pid, "enter": entry, "start": start, "leading": entry-start, "pairs": sum(a[0].peak is not None for a in anchors),
           "blind": sum(a[0].blind for a in anchors), "first": first[0].t if first else None,
           "observed_x": peak.x if peak else None, "observed_z": peak.z if peak else None, "actual_x": first[0].path[0, 0] if first else None,
           "plus": next((a[0].t for a in anchors if a[0].peak and a[0].peak.plus), None),
           **{axis: first[j].entry if first else None for j, axis in enumerate(pr.AXES)},
           **{f"hit_{int(v*10)}": next((a[0].t for a in anchors if a[0].peak and a[0].peak.reaches[j]), None)
              for j, v in enumerate(pr.SPEEDS)},
           **{f"cover_{int(v*10)}": next((a[0].t for a in anchors if stage(a[0], v) == "covered"), None) for v in pr.SPEEDS}}


def positives(groups):
  """All starts with a recorded entry under any of the three axes, preserving disagreement."""
  for trio in groups:
    if all(row.entry <= 0 for row in trio):
      continue
    base = trio[0]
    p = base.peak
    event = {"seq": base.seq, "id": base.pid, "t": base.t, "x": base.path[0, 0], "z": base.path[0, 2],
             "slow": int(base.slow), "occ": base.occlusion, "blind": int(base.blind), "peak_x": p.x if p else None,
             "peak_z": p.z if p else None, "plus": int(p.plus) if p else None, "alarm": int(base.alarm) if base.alarm is not None else None}
    for axis, row in zip(pr.AXES, trio, strict=True):
      event[axis] = row.entry
      event[f"{axis}_fraction"] = passage(row.path)
      event[f"{axis}_req"] = row.required() if row.entry > 0 else None
      event[f"{axis}_measured"] = max(0., abs(p.x)-pr.WIDTH)*10./row.entry if p and p.z < 8. and row.entry > 0 else None
    yield event


def by_subject(groups):
  """Per identity maxima on a half-second baseline. Separate position channel spikes from lateral motion."""
  by_id = {}
  for trio in groups:
    r = trio[0]
    if len(r.path) > 5:
      by_id.setdefault((r.seq, r.pid), []).append(trio)
  for (seq, pid), rows in by_id.items():
    values = {"seq": seq, "id": pid, "anchors": len(rows)}
    for j, axis in enumerate(pr.AXES):
      r = max((a[j] for a in rows), key=lambda s: s.inward(5))
      values.update({f"{axis}_t": r.t, f"{axis}_in": r.inward(5), f"{axis}_abs": max(abs(a[j].inward(5)) for a in rows)})
    yield values


def passage(path):
  """First fractional tick of contact under linear position interpolation. Open depth edges give an infimum."""
  for tick, (a, b) in enumerate(pairwise(path)):
    start, end = 0., 1.
    for k, low, high in ((0, -pr.WIDTH, pr.WIDTH), (2, 0., 8.)):
      delta = b[k]-a[k]
      if delta == 0.:
        if not low <= a[k] <= high:
          end = -1.
          break
      else:
        u, v = (low-a[k])/delta, (high-a[k])/delta
        start = max(start, min(u, v))
        end = min(end, max(u, v))
    if start <= end and 0. < a[2]+(b[2]-a[2])*(start+end)*.5 < 8.:
      return tick+start
  return None


def continuous(axis, records):
  """Count sub-frame changes separately from observed sample times; retain cases with no usable measurement."""
  crossings = [(r, passage(r.path)) for r in records]
  only = sum(t is not None and r.entry <= 0 for r, t in crossings)
  measured = [(r, t) for r, t in crossings if t is not None and r.image and r.peak and r.peak.z < 8.]
  for r, t in crossings:
    if r.entry > 0 and (t is None or not 0. < t <= r.entry):
      raise ValueError("A sampled entry must also be inside the interpolated path")
  for v in pr.SPEEDS:
    bound = [(r, t) for r, t in measured if pr.reachable(r.peak.x, r.peak.z, v, t)]
    yield {"axis": axis, "speed": v, "entered": sum(t is not None for _, t in crossings), "between_only": only,
           "need_faster": sum(t is not None and not pr.reachable(r.path[0, 0], r.path[0, 2], v, t) for r, t in crossings),
           "images": sum(r.image and t is not None for r, t in crossings), "paired_in_depth": len(measured), "covered": len(bound),
           "covered2": sum(t > 2 for _, t in bound), "covered5": sum(t > 5 for _, t in bound)}
