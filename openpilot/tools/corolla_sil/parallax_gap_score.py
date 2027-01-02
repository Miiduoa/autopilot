"""Observe stereo gap recovery on delivered images. Judge against receipt labels only after all predictions."""
import argparse
from collections import Counter
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, kitti_labels, kitti_motion, moving_trace, parallax_clear, parallax_edge_grid
from openpilot.tools.corolla_sil import parallax_gap as study, parallax_station_truth, parallax_stress_score as reference, pixel_depth, view_camera


def observations(directory, cache, reports):
  def manifest(name):
    rows = bound_report.read(reports/f"parallax_{name}.csv")
    by_key = {int(r["seq"]): r for r in rows}
    if len(rows) != len(pixel_depth.LEFT) or by_key.keys() != pixel_depth.LEFT.keys():
      raise ValueError("Wrong source set")
    return by_key

  signals = manifest("layers_signals")
  masks = manifest("conflict_masks")
  peaks = manifest("return_peaks")
  data = {}
  for key, m in kitti_motion.load(directory, sorted(pixel_depth.LEFT)).items():
    stamps = parallax_clear.arrivals(len(m.speed))
    grids = parallax_edge_grid.load(cache, key)[0]
    stream = study.sweep(signals[key], masks[key], peaks[key], grids, m.integrated, stamps)
    data[key] = dict(stream)
    print(f"{key:04d} complete, {len(data[key])} schedules", flush=True)
  return data


def summarize(rows, method, group):
  """Denominator includes absent packets. Compare methods only within the same schedule."""
  counts = Counter()
  total = 0.
  for _, result, label in rows:
    before = result.estimate("gap") if result else None
    after = result.estimate(method) if result else None
    target = reference.target(label, group)
    a = reference.code(before, target, label.empty)
    b = reference.code(after, target, label.empty)
    counts[b] += 1
    if target is not None and after is not None:
      total += abs(after-target)
    if not result:
      counts["drops"] += 1
      counts["drop_pos"] += target is not None
    if before != after:
      if after is None or (before is not None and after >= before):
        raise ValueError("Recovery lost or lengthened a range")
      counts["changed"] += 1
      counts["new"] += a == "m"
      counts["new_good"] += a == "m" and b == "w"
      counts["gained"] += a != "w" and b == "w"
      counts["lost"] += a == "w" and b != "w"
      counts["near_now"] += a != "s" and b == "s"
      counts["far_now"] += a != "x" and b == "x"
      counts["fixed"] += a == "x" and b == "w"
      counts["extra_now"] += a == "0"
      counts["extra_closer"] += a == "1"
  n = sum(counts[k] for k in "sewlx")
  return {"n": len(rows), "positive": n+counts["m"], "missing": counts["m"], "early": counts["e"]+counts["s"],
          "early3": counts["s"], "within": counts["w"], "late": counts["l"]+counts["x"], "late3": counts["x"],
          "clear": counts["0"]+counts["1"], "extras": counts["1"], "mae": total/n if n else None,
          **{k: counts[k] for k in ("drops", "drop_pos", "changed", "new", "new_good", "gained", "lost", "near_now",
                                    "far_now", "fixed", "extra_now", "extra_closer")}}


def record(changes, seq, signature, result, label, scene, people):
  delay, width, phase = signature
  bit = (width-1)*10+phase if width else 20
  p = label.person
  before = result.estimate("gap")
  far = p and reference.code(before, p.gap, label.empty) == "x"
  if not far and not (result.single or result.mixed):
    return
  base = result.original
  row = {"seq": seq, "delay": delay, "t": base.t, "i": base.i, "pid": p.pid if p else None, "target": p.gap if p else None,
         "box_pid": label.box_pid, "box": label.box_gap, "clear": int(label.empty), "gap": before}
  by_method = [("single", result.single), ("mixed", result.mixed)] if result.single != result.mixed else [("both", result.single)]
  for method, selected in by_method:
    if selected is None and not far:
      continue
    same = reference.prior.alignment(scene, people, p, selected)
    attrs = {name: getattr(selected, name, None) for name in ("route", "x", "z", "vx", "at", "points")}
    details = {**row, "method": method, **attrs, "value": selected.gap if selected else before, "same": same}
    key = tuple(details.items())
    if changes.get(key, 0) & (1 << bit):
      raise ValueError("Duplicate event")
    changes[key] = changes.get(key, 0) | (1 << bit)


def score(directory, reports, data):
  """Labels and R44 reports enter here, after every proposal has been frozen."""
  actual = kitti_labels.load(directory)
  by_test, changes = {}, {}
  for k, tests in data.items():
    seq = actual[k]
    scenes = view_camera.frames(directory, k, seq)
    people = [seq.people[seq.people[:, 0] == i] for i in range(seq.frames)]
    labels = [parallax_station_truth.truth(q, s) for q, s in zip(people, scenes, strict=True)]
    for signature, observed in tests.items():
      d, width, phase = signature
      clean = tests[d, 0, 0]
      if not observed.keys() <= clean.keys():
        raise ValueError("Unexpected receipt")
      for t, original in clean.items():
        now = observed.get(t)
        if (now is None) != ((t-d-phase) % 10 < width):
          raise ValueError("Inconsistent fault schedule")
        if now is not None:
          i = now.original.i
          if i != original.original.i or now.original.face != original.original.face:
            raise ValueError("Changed current image or central evidence")
          record(changes, k, signature, now, labels[t], scenes[i], people[i])
        by_test.setdefault(signature, []).append((k, now, labels[t]))
  saved = {(int(r["delay"]), int(r["width"]), int(r["phase"]), r["group"]): r
           for r in bound_report.read(reports/"parallax_stress_summary.csv") if r["method"] == "gap"}
  summary = []
  for (d, width, phase), rows in by_test.items():
    groups = {"all": rows, "box": rows, "occluded": [r for r in rows if r[2].person and r[2].person.occ in (1, 2)],
              "other": [r for r in rows if r[0] not in (15, 19)]}
    for group, subset in groups.items():
      for method in study.METHODS:
        stats = summarize(subset, method, group)
        if group != "other" and method == "gap":
          old = saved.pop((d, width, phase, group))
          # The new change counts are within one fault schedule. Only R44 endpoint totals are comparable.
          keys = list(stats)[:list(stats).index("changed")]
          moving_trace.verify({k: stats[k] for k in keys}, old)
        summary.append({"delay": d, "width": width, "phase": phase, "group": group, "method": method, **stats})
  if saved:
    raise ValueError("Missing schedules")
  cases = [{**dict(details), "mask": f"{mask:06x}"} for details, mask in changes.items()]
  return {"summary": summary, "cases": cases}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  for arg in ("cache", "reports", "out"):
    parser.add_argument("--"+arg, type=Path, required=True)
  args = parser.parse_args()
  data = observations(args.directory, args.cache, args.reports)
  results = score(args.directory, args.reports, data)
  args.out.mkdir(parents=True, exist_ok=True)
  for name, rows in results.items():
    moving_trace.write(args.out/f"parallax_gap_{name}.csv", rows)


if __name__ == "__main__":
  main()
