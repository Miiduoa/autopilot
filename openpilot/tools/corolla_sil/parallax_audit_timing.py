"""Evaluate incoming warnings at delivery, after running the candidate on the observed stereo stream."""
import argparse
from collections import Counter, defaultdict
import io
from pathlib import Path
import sys

import numpy as np

from openpilot.tools.corolla_sil import bound_report, kitti_labels, kitti_motion, moving_trace, parallax_edge_grid as edge
from openpilot.tools.corolla_sil import parallax_audit_images as images, parallax_audit_stream as stream, parallax_evidence as pe
from openpilot.tools.corolla_sil import parallax_misses_score as old, parallax_motion as pm, pixel_depth as pd, pixel_evidence, view_camera

STATS = ("frames", "positive", "empty", "no_ped", "surface", "surface_hit", "forecasts", "in", "in_hit", "out", "out_hit",
         "unknown", "unknown_hit", "early_2", "early_5", "alert", "extra", "empty_extra", "no_ped_extra", "held", "held_empty", "held_no_ped")


def reference(seq, poses, groups):
  """Label-only scoring data indexed by current receipt, never passed to the selector or predictor."""
  frames = [seq.people[seq.people[:, 0] == t] for t in range(seq.frames)]
  targets = [{} for _ in frames]
  tracks = {}
  for pid in np.unique(seq.people[:, 1]):
    a = seq.people[seq.people[:, 1] == pid]
    tracks[int(pid)] = a[:, 0].astype(int), a[:, 6:9]
  for (t, pid), label in pe.future(poses, seq.people).items():
    targets[t][pid] = label, old.lead_time(*tracks[pid], t, poses) if label == "in" else 0
  central = np.array([np.any((abs(f[:, 6]) <= pm.WIDTH) & (f[:, 8] >= 3.) & (f[:, 8] <= 20.)) for f in frames])
  empty = np.array([not pixel_evidence.nearby(g) for g in groups])
  no_ped = np.array([not len(f) for f in frames])
  return frames, targets, central, empty, no_ped


def match(row, capture, receipt):
  """Require a match at the capture pose and the same annotated person at delivery."""
  if row is None:
    return [(set(), 0)]*2
  pairs = pe.pair(row.local, capture)
  current = set(receipt[:, 1].astype(int))
  return [(current & {int(capture[j, 1]) for j, i in pairs.items() if flags[i]}, int(flags.sum())) for flags in (row.base, row.plus)]


def assess(left, observations, truth):
  frames, targets, central, empty, no_ped = truth
  counts = {name: Counter() for name in old.METHODS}
  seen = defaultdict(list)
  n = len(left)
  surfaces = np.zeros(n, bool)
  forecasts = {name: np.zeros(n, bool) for name in counts}
  for t, ((row, surface), l) in enumerate(zip(observations, left, strict=True)):
    if not t:
      continue
    surfaces[t] = surface
    if (row is None) != (l < 0):
      raise ValueError("Unexpected missing receipt")
    pairs = match(row, frames[l] if l >= 0 else None, frames[t])
    for method, (matched, total) in zip(counts, pairs, strict=True):
      forecasts[method][t] = total > 0
      counts[method].update(forecasts=total, unlinked=total-len(matched), other=len(matched-targets[t].keys()))
    for pid, (label, lead) in targets[t].items():
      hits = tuple(pid in ids for ids, _ in pairs)
      for method, hit in zip(counts, hits, strict=True):
        c = counts[method]
        c[label] += 1
        c[label+"_hit"] += int(hit)
        if hit and label == "in":
          c.update(early_2=int(lead > 2), early_5=int(lead > 5))
      if label == "in":
        seen[pid].append((t, lead, *hits))
  summary, people = [], []
  for j, (name, cnt) in enumerate(counts.items()):
    def total(a):
      return int(a[1:].sum())

    extra = ~surfaces & forecasts[name]
    alert = surfaces | extra
    held = stream.retain(alert, left)
    cnt.update(frames=n-1, positive=total(central), empty=total(empty), no_ped=total(no_ped),
               surface=total(surfaces), surface_hit=total(surfaces & central), alert=total(alert), extra=total(extra),
               empty_extra=total(empty & extra), no_ped_extra=total(no_ped & extra), held=total(held),
               held_empty=total(held & empty), held_no_ped=total(held & no_ped), covered=total(central & alert),
               held_covered=total(central & held), empty_alert=total(empty & alert))
    if cnt["forecasts"] != sum(cnt[k] for k in ("in_hit", "out_hit", "unknown_hit", "unlinked", "other")):
      raise ValueError("Incomplete forecast attribution")
    summary.append({"method": name, **{k: cnt[k] for k in STATS+("unlinked", "other", "covered", "held_covered", "empty_alert")}})
    for pid, entries in sorted(seen.items()):
      hits = [(t, lead) for t, lead, *matched in entries if matched[j]]
      people.append({"method": name, "id": pid, "samples": len(entries), "hits": len(hits), "start": entries[0][0],
                     "first": hits[0][0] if hits else None, "lead": hits[0][1] if hits else None,
                     "max_lead": max((lead for _, lead in hits), default=0)})
  return summary, people


def diagnose(case, lag, right, left, repeated):
  t = np.arange(len(right))
  skew = (right != t) & (right >= 0)
  guessed = lag == -1
  used = (left >= 0) & (t > 0)
  episodes = np.flatnonzero(skew & ~np.r_[False, skew[:-1]])
  delays = []
  for start in episodes:
    end = start
    while end < len(skew) and skew[end]:
      end += 1
    found = np.flatnonzero(guessed[start:end])
    if found.size:
      delays.append(int(found[0]))
  return {"case": case, "frames": len(t)-1, "skew": int(skew.sum()), "detected": int((skew & guessed).sum()),
          "false": int((~skew & guessed).sum()), "other": int(((lag != 0) & ~guessed).sum()),
          "episodes": len(episodes), "noticed": len(delays), "delay_sum": sum(delays),
          "max_delay": max(delays, default=None), "used": int(used.sum()), "duplicates": repeated,
          "aged": int((used & (left < t)).sum()), "mispaired": int((used & (left != right)).sum()),
          "opposite": int((used & (left < right)).sum())}


def study(directory, cache, reports, payload):
  prior = {(int(r["seq"]), r["mode"], r["method"]): r for r in bound_report.read(reports/"parallax_misses_summary.csv")}
  labels = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, pd.LEFT)
  tables = {name: [] for name in ("pairing", "summary", "people")}
  for key in pd.LEFT:
    seq, poses = labels[key], motions[key].integrated
    truth = reference(seq, poses, view_camera.frames(directory, key, seq))
    grids = edge.load(cache, key)
    lags, reverse = stream.payload(payload, key)
    memo = {}
    for case, lag in zip(images.CASES, lags, strict=True):
      right = images.offsets(seq.frames, case)
      for rule in stream.RULES:
        left, repeated = stream.plan(right, lag, rule)
        meta = {"seq": key, "case": case, "rule": rule}
        tables["pairing"].append({**meta, **diagnose(case, lag, right, left, repeated)})
        signature = left.tobytes(), right.tobytes()
        if signature not in memo:
          observations = stream.observe(left, right, grids, reverse, poses)
          memo[signature] = assess(left, observations, truth)
        summary, people = memo[signature]
        if rule == "blind" and case != "blocks":
          for row in summary:
            base = prior.pop((key, "sync" if case == "clean" else "skew", row["method"]))
            moving_trace.verify({k: row[k] for k in STATS}, base)
        for name, rows in (("summary", summary), ("people", people)):
          tables[name].extend({**meta, **row} for row in rows)
      print(key, case, "complete", flush=True)
  if prior:
    raise ValueError("Missed reference clips")
  return tables


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  for name in ("cache", "reports", "out"):
    parser.add_argument("--"+name, type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as payload:
    tables = study(args.directory, args.cache, args.reports, payload)
  for name, rows in tables.items():
    moving_trace.write(args.out/f"parallax_audit_{name}.csv", rows)


if __name__ == "__main__":
  main()
