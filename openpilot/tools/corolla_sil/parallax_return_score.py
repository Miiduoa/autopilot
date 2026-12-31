"""Score additional intermediate peaks only after all causal estimates are final."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, kitti_labels, kitti_motion, moving_trace, parallax_clear
from openpilot.tools.corolla_sil import parallax_conflict_score as old, parallax_edge_grid as edge
from openpilot.tools.corolla_sil import parallax_return as study, parallax_side, pixel_depth as pd, view_camera

GROUPS = ("all", "outside19", "slow", "near", "box", "occluded")


def summary(rows, d):
  for group in GROUPS:
    current = list(old.group_rows(rows, group))
    for name in study.METHODS:
      status = Counter()
      differences = Counter()
      for r in current:
        original = r.frame.lines["inward"]
        value = r.frame.lines[name]
        a, b = r.code("inward", group), r.code(name, group)
        status[b] += 1
        differences["replaced"] += original != value
        differences["added_early3"] += a != "s" and b == "s"
        differences["added_late3"] += a != "x" and b == "x"
        differences["fixed_late3"] += a == "x" and b == "w"
        differences["lost"] += a == "w" and b != "w"
        differences["new"] += a != "w" and b == "w"
        differences["clear_nearer"] += b == "1" and original is not None and value < original
      yield {"delay": d, "group": group, "method": name, "n": len(current), "positive": sum(status[k] for k in "meswlx"),
             "missing": status["m"], "early": status["e"]+status["s"], "early3": status["s"], "within": status["w"],
             "late": status["l"]+status["x"], "late3": status["x"], "clear": status["0"]+status["1"], "extras": status["1"],
             **differences}


def changed(row, proposal, d):
  """Compact exhaustive detail on every altered estimate, plus all R42 far misses."""
  f = row.frame
  if row.code("inward") != "x" and not any(proposal.picks.values()):
    return None
  p = f.truth.person
  return {"seq": f.seq, "delay": d, "t": f.t, "i": f.source, "pid": p.pid if p else None, "target": p.gap if p else None,
          "box": f.truth.box_gap, "clear": int(f.truth.empty), "gated": f.lines["gated"], "inward": f.lines["inward"],
          **{name: v.estimate if v else None for name, v in proposal.picks.items()}}


def alignment(scene, people, person, p):
  if p is None or person is None:
    return None
  # Same rectangle separation test as R42, now also for peaks beyond 8 m.
  for q in people:
    if int(q[1]) == person.pid:
      j = parallax_side.identify(scene, q)
      axes = scene.axes[j, ::2, ::2]
      radius = scene.radius[j, ::2]
      center = np.array([p.x, p.z]) - scene.centers[j, ::2]
      half = np.array([.20, .50])
      hit = np.all(abs(center) <= half+abs(axes) @ radius+1.e-9)
      return int(hit and np.all(abs(center @ axes) <= radius+half @ abs(axes)+1.e-9))
  return 0


def detailed(row, proposal, d, scene, people):
  """Audit all severe far misses and extrapolated changes, using IDs only in evaluation."""
  f = row.frame
  far = row.code("inward") == "x"
  if not (far or proposal.picks["drift"] is not None or proposal.picks["distinct"] is not None):
    return
  for method, pick in proposal.picks.items():
    if pick is None or (not far and method not in ("drift", "distinct")):
      continue
    yield {"seq": f.seq, "delay": d, "t": f.t, "i": f.source, "method": method, "count": proposal.count,
           "key": pick.key, "size": pick.size, "x": pick.x, "z": pick.z, "vx": pick.vx, "static_x": pick.static_x,
           "moving_x": pick.moving_x, "ambiguous": int(pick.ambiguous), "same": alignment(scene, people, f.truth.person, pick), "estimate": pick.estimate}


def collect(key, motion, signal, masks, peaks, cache):
  fields = study.images.masks.unpack(signal, masks["masks"])
  stamps = parallax_clear.arrivals(len(motion.speed))
  poses = motion.integrated
  if int(signal["frames"]) != len(stamps) or int(masks["samples"]) != len(fields):
    raise ValueError("Manifest mismatch")
  primary = dict(study.ref.anchors(edge.load(cache, key)[0], poses, stamps))
  tall, pair = (study.history(study.unpack(peaks, fields, k), poses, stamps) for k in ("tall", "pair"))
  return {d: list(study.proposals(signal, fields, poses, stamps, primary, tall, pair, d)) for d in study.station.DELAYS}


def run(directory, data, cache, reports):
  def manifest(base, name):
    original = bound_report.read(base/f"parallax_{name}.csv")
    by_key = {int(r["seq"]): r for r in original}
    if len(original) != len(pd.LEFT) or by_key.keys() != pd.LEFT.keys():
      raise ValueError("Wrong set of sequences")
    return by_key

  signals = manifest(reports, "layers_signals")
  masks = manifest(reports, "conflict_masks")
  peaks = manifest(data, "return_peaks")
  motions = kitti_motion.load(directory, pd.LEFT)
  traces = {k: collect(k, m, signals[k], masks[k], peaks[k], cache) for k, m in motions.items()}
  references = kitti_labels.load(directory)
  saved = {(int(r["seq"]), int(r["delay"])): r for r in bound_report.read(reports/"parallax_conflict_timelines.csv")}
  changes, cases = [], []
  batches = {d: [] for d in study.station.DELAYS}
  for key, trace in traces.items():
    seq = references[key]
    scenes = view_camera.frames(directory, key, seq)
    people = [seq.people[seq.people[:, 0] == i] for i in range(len(scenes))]
    truths = [old.gt.truth(p, scene) for p, scene in zip(people, scenes, strict=True)]
    for d, predictions in trace.items():
      current = []
      for p in predictions:
        t, i = p.old.t, p.old.i
        frame = old.layers.Sample(key, t, i, p.lines, bool(motions[key].speed[t] < .1), truths[t], False)
        row = old.Scored(frame, p.old, None)
        current.append(row)
        if (change := changed(row, p, d)) is not None:
          changes.append(change)
        cases.extend(detailed(row, p, d, scenes[i], people[i]))
      moving_trace.verify(old.timelines(current, seq.frames, d), saved.pop((key, d)))
      batches[d].extend(current)
  stats = [item for d, observations in batches.items() for item in summary(observations, d)]
  previous = {(int(r["delay"]), r["group"], r["method"]): r for r in bound_report.read(reports/"parallax_conflict_summary.csv")
              if r["method"] in study.BASE}
  for r in stats:
    if r["method"] in study.BASE:
      expected = previous.pop((r["delay"], r["group"], r["method"]))
      moving_trace.verify({k: r[k] for k in r.keys() & expected.keys()}, expected)
  if previous or saved:
    raise ValueError("Incomplete R42 comparison")
  return {"summary": stats, "changes": changes, "cases": cases}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  for arg in ("data", "cache", "reports", "out"):
    parser.add_argument("--"+arg, type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  for name, rows in run(args.directory, args.data, args.cache, args.reports).items():
    moving_trace.write(args.out/f"parallax_return_{name}.csv", rows)


if __name__ == "__main__":
  main()
