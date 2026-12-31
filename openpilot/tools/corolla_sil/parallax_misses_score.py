"""Post-hoc diagnostics for two causal predictors on the same KITTI stereo surfaces."""
import argparse
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, kitti_labels, kitti_motion, moving_trace, parallax_edge_grid as edge
from openpilot.tools.corolla_sil import parallax_evidence as pe, parallax_grid as pg, parallax_misses as probe, parallax_motion as pm
from openpilot.tools.corolla_sil import pixel_depth as pd, pixel_evidence, view_camera

STAGES = ("absent", "suppressed", "contested", "central", "short", "rejected", "away", "slow", "far", "hit")
METHODS = ("base", "plus")
METRICS = ("frames", "positive", "empty", "surface", "surface_hit", "empty_surface", "empty_extra", "no_ped", "no_ped_forecast",
           "no_ped_extra", "peaks", "forecasts", "assignments", "in", "in_pair", "in_hit", "out", "out_pair", "out_hit",
           "unknown", "unknown_pair", "unknown_hit")
EXTRA = ("unmatched", "other_match", "any", "extra", "early_2", "early_5", "isolated_in", "isolated_out",
         "alert", "starts", "held", "held_starts", "held_empty", "held_no_ped")
KEEP = 10


def pulses(flags, keep=KEEP):
  """Binary timing control only: current frame plus 'keep' following frames, no lookahead."""
  if flags.dtype != bool or flags.ndim != 1 or type(keep) is not int or keep < 0:
    raise ValueError("Expected Boolean flags and a nonnegative integer history")
  index = np.arange(len(flags))
  last = np.maximum.accumulate(np.where(flags, index, -keep-1))
  return index-last <= keep


def starts(flags):
  return int(np.sum(flags & ~np.r_[False, flags[:-1]])) if len(flags) else 0


def missing(grid, local, person):
  """Does any suprathreshold cell or retained peak lie in the evaluator's matching window?"""
  x, z = person[6], person[8]
  tol = max(.75, .1*z)
  if np.any((abs(local.xyz[:, 0]-x) <= .35) & (abs(local.xyz[:, 2]-z) <= tol)):
    return "contested"
  nearby = (abs(pg.X-x)[:, None] <= .35) & (abs(pd.Z-z) <= tol)
  return "suppressed" if np.any((grid >= pd.MIN_AREA) & nearby) else "absent"


def lead_time(stamps, xyz, t, poses):
  """Frames to first annotated entry, holding the camera at the prediction's capture pose."""
  start = int(np.searchsorted(stamps, t))
  if start >= len(stamps) or stamps[start] != t:
    raise ValueError("No current label")
  camera = np.linalg.inv(poses[t])
  for i in range(start+1, min(start+pe.STEPS+1, len(stamps))):
    if stamps[i] != t+i-start:
      break
    q = camera @ (poses[stamps[i]] @ np.append(xyz[i], 1.))
    if abs(q[0]) <= pm.WIDTH and 3. <= q[2] <= 20.:
      return i-start
  raise ValueError("Cannot validate positive example")


def additions(key, mode, t, row, matched, linked, targets, empty, surface, no_ped):
  """Attribute only *after* predicting, including peaks unmatched by the one-to-one evaluation."""
  for i in np.flatnonzero(row.plus & ~row.base):
    track = int(row.local.ids[i])
    pid = matched.get(i)
    label = "unmatched" if pid is None else targets.get((t, pid), "other")
    ids = [owner for f, owner in linked[track] if f > t-probe.WINDOW]
    estimate = row.fits[i]
    if estimate is None or not estimate.valid or len(ids) > row.sizes[i]:
      raise ValueError("Cannot explain supplemental estimate")
    yield {"seq": key, "mode": mode, "frame": t, "track": track, "id": pid, "label": label, "reason": row.reasons[i],
           "long_n": row.sizes[i], "known": len(ids), "same": None if pid is None else ids.count(pid),
           "long_vx": estimate.vx, "bound": estimate.uncertainty,
           "surface": int(surface), "base_any": int(row.base.any()), "new_frame": int(not surface and not row.base.any()),
           "empty": int(empty), "no_ped": int(no_ped)}


def collapse(rows):
  values = Counter(r["reason"] for r in rows)
  result = {"seq": rows[0]["seq"], "id": rows[0]["id"], "first": rows[0]["frame"], "last": rows[-1]["frame"],
            "samples": len(rows), "episodes": 1+sum(b["frame"]-a["frame"] != 1 for a, b in pairwise(rows)),
            "occluded": sum(r["occlusion"] in (1, 2) for r in rows),
            "tracks": len({r["track"] for r in rows if r["track"] is not None}),
            "surface": sum(r["surface"] for r in rows), **{k: values[k] for k in STAGES}}
  for method in METHODS:
    hits = [r for r in rows if r[method]]
    result[method+"_n"] = len(hits)
    result[method+"_delay"] = hits[0]["frame"]-result["first"] if hits else None
    result[method+"_lead"] = hits[0]["lead"] if hits else None
    for lag in (2, 5):
      result[f"{method}_early_{lag}"] = int(any(r["lead"] > lag for r in hits))
  return result


def score(key, mode, grids, poses, people, groups, targets, prior):
  predictor = probe.Predictor()
  counts = {k: Counter() for k in METHODS}
  positive = defaultdict(list)
  extra = Counter()
  labels, added_rows = {}, []
  linked = defaultdict(list)
  signals = {name: [] for name in METHODS}
  vacant, no_ped = [], []
  for pid in np.unique(people[:, 1]):
    a = people[people[:, 1] == pid]
    labels[int(pid)] = a[:, 0].astype(int), a[:, 6:9]
  for t, (grid, pose, group) in enumerate(zip(grids, poses, groups, strict=True)):
    row = predictor.step(grid, pose)
    truth = people[people[:, 0] == t]
    pairs = pe.pair(row.local, truth)
    matched = {i: int(truth[j, 1]) for j, i in pairs.items()}
    for i, pid in matched.items():
      linked[int(row.local.ids[i])].append((t, pid))
    if t == 0:
      continue
    surface = bool(np.any(grid[pg.MIDDLE] >= pd.MIN_AREA))
    empty = not pixel_evidence.nearby(group)
    central = (abs(truth[:, 6]) <= pm.WIDTH) & (truth[:, 8] >= 3.) & (truth[:, 8] <= 20.)
    added_rows.extend(additions(key, mode, t, row, matched, linked, targets, empty, surface, not len(truth)))
    vacant.append(empty)
    no_ped.append(not len(truth))
    selected = (row.base, row.plus)
    for name, flags in zip(METHODS, selected, strict=True):
      signals[name].append(surface or bool(flags.any()))
    for counts_for_method, flags in zip(counts.values(), selected, strict=True):
      added = flags.any() and not surface
      counts_for_method.update(frames=1, positive=int(central.any()), empty=int(empty), surface=int(surface),
                               surface_hit=int(central.any() and surface), empty_surface=int(empty and surface),
                               empty_extra=int(empty and added), no_ped=int(not len(truth)),
                               no_ped_forecast=int(not len(truth) and flags.any()), no_ped_extra=int(not len(truth) and added),
                               peaks=len(flags), forecasts=int(flags.sum()), assignments=len(pairs), any=int(flags.any()), extra=int(added),
                               unmatched=int(flags.sum())-sum(int(flags[i]) for i in pairs.values()))
    for j, person in enumerate(truth):
      pid, i = int(person[1]), pairs.get(j)
      label = targets.get((t, pid))
      hits = [int(i is not None and flags[i]) for flags in selected]
      if not label:
        for c, hit in zip(counts.values(), hits, strict=True):
          c["other_match"] += hit
        continue
      lead = lead_time(*labels[pid], t, poses) if label == "in" else None
      for c, hit, flags in zip(counts.values(), hits, selected, strict=True):
        c.update({label: 1, label+"_pair": int(i is not None), label+"_hit": hit})
        if lead is not None and hit:
          c.update(early_2=int(lead > 2), early_5=int(lead > 5))
        if label in ("in", "out") and hit and not surface and flags.sum() == 1:
          c["isolated_"+label] += 1
      if mode != "sync":
        continue
      if hits == [0, 1]:
        extra[label, pid] += 1
      if label != "in":
        continue
      old = prior.pop((key, t, pid))
      if int(old["new_pair"]) != int(i is not None) or int(old["new_hit"]) != hits[0]:
        raise ValueError("Prior sync evidence changed")
      estimate = None if i is None else row.fits[i]
      reason = missing(grid, row.local, person) if i is None else row.reasons[i]
      nearby_ids = ""
      if reason == "contested":
        eligible = (abs(row.local.xyz[:, 0]-person[6]) <= .35) & (abs(row.local.xyz[:, 2]-person[8]) <= max(.75, .1*person[8]))
        nearby_ids = "|".join(str(matched[k]) for k in np.flatnonzero(eligible))
      positive[pid].append({"seq": key, "id": pid, "frame": t, "lead": lead, "occlusion": int(person[10]),
                            "surface": int(surface), "reason": reason, "claimed_by": nearby_ids,
                            "track": None if i is None else int(row.local.ids[i]),
                            "x": None if i is None else float(row.local.xyz[i, 0]),
                            "short_n": None if i is None else int(row.local.size[i]),
                            "vx": None if i is None else float(row.local.velocity[i, 0]),
                            "long_n": None if i is None else row.sizes[i],
                            "fit": None if estimate is None else int(estimate.valid), "long_vx": None if estimate is None else estimate.vx,
                            "bound": None if estimate is None else estimate.uncertainty,
                            "base": hits[0], "plus": hits[1], "base_any": int(row.base.any()), "plus_any": int(row.plus.any())})
  summaries = []
  for addition in added_rows:
    t = addition["frame"]
    addition["prior_gap"] = next((t-i for i in range(t-1, 0, -1) if signals["base"][i-1]), None)
    addition["lead"] = lead_time(*labels[addition["id"]], t, poses) if addition["label"] == "in" else None
  for name, c in counts.items():
    flags = np.asarray(signals[name], dtype=bool)
    held = pulses(flags)
    c.update(alert=int(flags.sum()), starts=starts(flags), held=int(held.sum()), held_starts=starts(held),
             held_empty=int(np.sum(held & np.asarray(vacant, bool))), held_no_ped=int(np.sum(held & np.asarray(no_ped, bool))))
    if c["forecasts"] != sum(c[k] for k in ("unmatched", "other_match", "in_hit", "out_hit", "unknown_hit")):
      raise ValueError("Incomplete forecast attribution")
    summaries.append({"seq": key, "mode": mode, "method": name, **{k: c[k] for k in METRICS+EXTRA}})
  groups_of_people = [collapse(rows) for rows in positive.values()]
  failures = [r for rows in positive.values() if not any(r["base"] for r in rows) for r in rows]
  changes = [{"seq": key, "label": k, "id": pid, "added": n} for (k, pid), n in sorted(extra.items())]
  return summaries, groups_of_people, failures, changes, added_rows


def study(directory, cache, reports):
  reference = {(int(r["seq"]), r["mode"]): r for r in bound_report.read(reports/"parallax_edge_summary.csv") if r["edge"] == "1216"}
  expected = [r for r in bound_report.read(reports/"parallax_edge_incoming.csv") if r["label"] == "in"]
  prior = {(int(r["seq"]), int(r["frame"]), int(r["id"])): r for r in expected}
  if len(prior) != len(expected):
    raise ValueError("Duplicate positive evidence")
  seqs = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, pd.LEFT)
  result = {k: [] for k in ("summary", "people", "frames", "changes", "added")}
  for key in pd.LEFT:
    seq, poses = seqs[key], motions[key].integrated
    groups = view_camera.frames(directory, key, seq)
    targets = pe.future(poses, seq.people)
    for mode, grids in zip(("sync", "skew"), edge.load(cache, key), strict=True):
      tables = score(key, mode, grids, poses, seq.people, groups, targets, prior)
      old, new = tables[0]
      moving_trace.verify({k: old[k] for k in METRICS}, reference[key, mode])
      for rows, data in zip(result.values(), tables, strict=True):
        rows.extend(data)
      print(key, mode, [(r["in_hit"], r["out_hit"], r["no_ped_extra"]) for r in (old, new)], flush=True)
  if prior:
    raise ValueError("Missing prior positive labels")
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  for name in ("cache", "reports", "out"):
    parser.add_argument("--"+name, type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  for name, rows in study(args.directory, args.cache, args.reports).items():
    moving_trace.write(args.out/f"parallax_misses_{name}.csv", rows)


if __name__ == "__main__":
  main()
