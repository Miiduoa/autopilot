"""Paired tests of missing stereo pairs. Score the original receipt slots even when a packet is lost."""
import argparse
from collections import Counter
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, kitti_labels, kitti_motion, moving_trace, parallax_clear
from openpilot.tools.corolla_sil import parallax_edge_grid as edge, parallax_return_score as prior, parallax_station_truth as truth
from openpilot.tools.corolla_sil import parallax_stress as study, pixel_depth, view_camera


def observations(directory, cache, reports):
  def manifest(name):
    rows = bound_report.read(reports/f"parallax_{name}.csv")
    by_key = {int(r["seq"]): r for r in rows}
    if len(rows) != len(pixel_depth.LEFT) or by_key.keys() != pixel_depth.LEFT.keys():
      raise ValueError("Wrong stereo sources")
    return by_key

  signals = manifest("layers_signals")
  masks = manifest("conflict_masks")
  peaks = manifest("return_peaks")
  data = {}
  for key, m in kitti_motion.load(directory, sorted(pixel_depth.LEFT)).items():
    stamps = parallax_clear.arrivals(len(m.speed))
    stream = study.sweep(signals[key], masks[key], peaks[key], edge.load(cache, key)[0], m.integrated, stamps)
    data[key] = dict(stream)
    print(f"{key:04d} finished {len(data[key])} schedules", flush=True)
  return data


def target(label, group):
  if group == "box":
    return label.box_gap
  return label.person.gap if label.person else None


def code(value, reference, empty):
  if reference is None:
    return str(int(value is not None)) if empty else "."
  if value is None:
    return "m"
  delta = value-reference
  if abs(delta) > 3.+study.EPS:
    return "s" if delta < 0. else "x"
  if abs(delta) > .75+study.EPS:
    return "e" if delta < 0. else "l"
  return "w"


def metrics(rows, method, group):
  """Each tuple pairs a clean receipt, the same slot after injection (possibly empty), and simultaneous labels."""
  counts = Counter()
  total = 0.
  for clean, observed, label in rows:
    before = clean.estimate(method)
    after = observed.estimate(method) if observed is not None else None
    ref = target(label, group)
    a, b = code(before, ref, label.empty), code(after, ref, label.empty)
    counts[b] += 1
    if ref is not None and after is not None:
      total += abs(after-ref)
    if observed is None:
      counts["drops"] += 1
      counts["drop_pos"] += ref is not None
      counts["drop_clear"] += label.empty
      counts["drop_missing"] += b == "m" and a != "m"
      counts["drop_good"] += a == "w"
      counts["drop_extra"] += a == "1"
    else:
      counts["changed"] += before != after
      counts["missing_now"] += a != "m" and b == "m"
      counts["returned"] += a == "m" and b != "m"
      counts["near_now"] += a != "s" and b == "s"
      counts["far_now"] += a != "x" and b == "x"
      counts["lost"] += a == "w" and b != "w"
      counts["gained"] += a != "w" and b == "w"
      counts["extra_now"] += a == "0" and b == "1"
      counts["removed"] += a == "1" and b == "0"
  n = sum(counts[k] for k in "sewlx")
  return {"n": len(rows), "positive": n+counts["m"], "missing": counts["m"], "early": counts["e"]+counts["s"],
          "early3": counts["s"], "within": counts["w"], "late": counts["l"]+counts["x"], "late3": counts["x"],
          "clear": counts["0"]+counts["1"], "extras": counts["1"], "mae": total/n if n else None,
          **{k: counts[k] for k in ("drops", "drop_pos", "drop_clear", "drop_missing", "drop_good", "drop_extra",
                                    "changed", "missing_now", "returned", "near_now", "far_now", "lost", "gained", "extra_now", "removed")}}


def keyframes(key, data, labels, people, scenes, reference):
  """Keep every altered slot, not just newly successful ranges. No packet drops in the intact rows."""
  cases, histories = [], []
  for delay in study.previous.station.DELAYS:
    clean = data[delay, 0, 0]
    expected = reference[key, delay]
    if (set(clean) != {t for t, c in enumerate(expected) if c != "-"} or len(expected) != len(labels)):
      raise ValueError("Different R43 comparison slots")
    for t, original in clean.items():
      label = labels[t]
      person = label.person
      ref = target(label, "all")
      if code(original.distinct, ref, label.empty) != expected[t]:
        raise ValueError("Different R43 outcome")
      outcomes = tuple(original.estimate(m) for m in study.METHODS)
      differences = {}
      if delay == 5:
        for bit, (width, phase) in enumerate(study.FAULTS[1:]):
          now = data[delay, width, phase].get(t)
          if (now is None) != ((t-delay-phase) % study.PERIOD < width):
            raise ValueError("Incorrect loss schedule")
          if now is None:
            continue
          if now.i != original.i or now.face != original.face:
            raise ValueError("Changed current measurement on an intact pair")
          values = tuple(now.estimate(m) for m in study.METHODS)
          if values != outcomes:
            record = (now.origin, *values)
            differences[record] = differences.get(record, 0) | (1 << bit)
      if not (original.peak or differences or original.origin != "linked" or expected[t] == "x" or
              (person and person.occ in (1, 2)) or (delay == 5 and key == 15 and 80 <= t <= 88)):
        continue
      info = {"seq": key, "delay": delay, "t": t, "i": original.i}
      peak = original.peak
      same = prior.alignment(scenes[original.i], people[original.i], person, peak)
      cases.append({**info, "pid": person.pid if person else None, "target": ref, "occ": person.occ if person else None,
                    "box_pid": label.box_pid, "box": label.box_gap, "clear": int(label.empty),
                    "origin": original.origin, "face": original.face, **dict(zip(study.METHODS, outcomes, strict=True)),
                    **{k: getattr(peak, k, None) for k in ("key", "x", "z", "vx", "at")}, "same": same})
      for (origin, *result), mask in differences.items():
        histories.append({**info, "mask": f"{mask:05x}", "origin": origin, **dict(zip(study.METHODS, result, strict=True))})
  return cases, histories


def timeline(reports):
  """Apply only the published R43 substitutions to the R42 post-hoc reference classification."""
  rows = bound_report.read(reports/"parallax_conflict_timelines.csv")
  previous = {(int(r["seq"]), int(r["delay"])): list(r["inward"]) for r in rows}
  for r in bound_report.read(reports/"parallax_return_changes.csv"):
    if r["distinct"]:
      old = previous[int(r["seq"]), int(r["delay"])]
      old[int(r["t"])] = code(float(r["distinct"]), float(r["target"]) if r["target"] else None, r["clear"] == "1")
  return previous


def score(directory, reports, data):
  # No labels are acquired until predictions for all clips, methods and fault schedules are fixed.
  actual = kitti_labels.load(directory)
  reference = timeline(reports)
  measurements, cases, histories = {}, [], []
  for k, tests in data.items():
    seq = actual[k]
    scenes = view_camera.frames(directory, k, seq)
    people = [seq.people[seq.people[:, 0] == i] for i in range(seq.frames)]
    labels = [truth.truth(p, s) for p, s in zip(people, scenes, strict=True)]
    examples, faults = keyframes(k, tests, labels, people, scenes, reference)
    cases.extend(examples)
    histories.extend(faults)
    for signature, observed in tests.items():
      delay, width, phase = signature
      clean = tests[delay, 0, 0]
      if not observed.keys() <= clean.keys():
        raise ValueError("Unexpected additional delivery")
      for t, before in clean.items():
        measurements.setdefault(signature, []).append((before, observed.get(t), labels[t]))
  saved = {(int(r["delay"]), r["group"]): r for r in bound_report.read(reports/"parallax_return_summary.csv")
           if r["method"] == "distinct" and r["group"] in ("all", "box", "occluded")}
  summary = []
  for (d, width, phase), rows in measurements.items():
    for group in ("all", "box", "occluded"):
      selected = rows if group != "occluded" else [item for item in rows if item[2].person and item[2].person.occ in (1, 2)]
      for method in study.METHODS:
        stats = metrics(selected, method, group)
        if not width and method == "distinct":
          old = saved.pop((d, group))
          # R43 lost counts changes against R42. This round measures losses against intact receipts.
          moving_trace.verify({k: stats[k] for k in (stats.keys() & old.keys())-{"lost"}}, old)
        summary.append({"delay": d, "width": width, "phase": phase, "group": group, "method": method, **stats})
  if saved:
    raise ValueError("Missing clean outcomes")
  return {"summary": summary, "cases": cases, "history": histories}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  for arg in ("cache", "reports", "out"):
    parser.add_argument("--"+arg, type=Path, required=True)
  args = parser.parse_args()
  data = observations(args.directory, args.cache, args.reports)
  tables = score(args.directory, args.reports, data)
  args.out.mkdir(parents=True, exist_ok=True)
  for name, rows in tables.items():
    moving_trace.write(args.out/f"parallax_stress_{name}.csv", rows)


if __name__ == "__main__":
  main()
