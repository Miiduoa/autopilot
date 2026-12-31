"""Retrospective depth accuracy and control burden. No identity is available to the candidate generator."""
import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, kitti_labels, kitti_motion, moving_trace, parallax_clear as pc
from openpilot.tools.corolla_sil import parallax_layers_gate as gate, parallax_station as ps, parallax_station_broad as prior
from openpilot.tools.corolla_sil import parallax_station_truth as gt, pixel_depth as pd, view_camera


@dataclass(frozen=True)
class Sample:
  seq: int
  t: int
  source: int
  lines: dict
  slow: bool
  truth: gt.Truth
  history: bool


def target(row, group):
  if group == "box":
    return row.truth.box_gap
  return row.truth.person.gap if row.truth.person else None


def summarize(rows, delay, group):
  if group == "slow":
    rows = [r for r in rows if r.slow]
  active = [r for r in rows if target(r, group) is not None]
  empty = [r for r in rows if r.truth.empty]
  if group == "near":
    active = [r for r in active if r.truth.person.xyz[2] < 8.]
    empty = []
  for method in gate.METHODS:
    pairs = Counter((prior.category(r.lines["face"], target(r, group)), prior.category(r.lines[method], target(r, group))) for r in active)
    regular = Counter()
    for (_, current), n in pairs.items():
      regular[current] += n
    late3 = [r for r in active if r.lines[method] is not None and r.lines[method] > target(r, group)+3.+ps.EPS]
    ids = {(r.seq, r.truth.box_pid if group == "box" else r.truth.person.pid) for r in late3}
    old = [r for r in active if r.lines["face"] is not None and r.lines["face"] > target(r, group)+3.+ps.EPS]
    yield {"delay": delay, "group": group, "method": method, "receipts": len(rows), "aged": sum(r.t-r.source > delay for r in rows),
           "positive": len(active), **{k: regular[k] for k in ("missing", "early", "within", "late")},
           "late3": len(late3), "late3_ids": len(ids), "clear": len(empty), "extras": sum(r.lines[method] is not None for r in empty),
           "clear_history": sum(r.history for r in empty), "extras_history": sum(r.history and r.lines[method] is not None for r in empty),
           "restored3": sum(r.lines[method] is not None and r.lines[method] <= target(r, group)+3.+ps.EPS for r in old),
           **{f"{a}_{b}": pairs[a, b] for a in ("missing", "late", "within") for b in ("early", "within", "late") if a != b}}


def reversals(rows, delay):
  """Paired losses and gains against the R40 linked wide-band probe. Preserve ties too."""
  active = [r for r in rows if r.truth.person]
  for method in gate.METHODS:
    changes = Counter((prior.category(r.lines["linked"], r.truth.person.gap), prior.category(r.lines[method], r.truth.person.gap))
                      for r in active)
    clear = [r for r in rows if r.truth.empty]
    categories = ("missing", "early", "within", "late")
    yield {"delay": delay, "method": method, "positive": len(active), "clear": len(clear),
           "added": sum(r.lines["linked"] is None and r.lines[method] is not None for r in clear),
           "removed": sum(r.lines["linked"] is not None and r.lines[method] is None for r in clear),
           **{a+"_"+b: changes[a, b] for a in categories for b in categories}}


def examples(rows, delay):
  for r in rows:
    if r.seq == 19 and r.truth.person and r.truth.person.pid in (56, 83, 86) and (661 <= r.t <= 671 or 937 <= r.t <= 953 or 1021 <= r.t <= 1037):
      yield {"seq": r.seq, "id": r.truth.person.pid, "t": r.t, "delay": delay, "capture": r.source, "target": r.truth.person.gap, **r.lines}


def extremes(rows, delay):
  """One worst gated overestimate and underestimate, plus one worst new underestimate from previously in-band estimates."""
  valid = [r for r in rows if r.truth.person and r.lines["gated"] is not None]
  for name, subset, select in (
    ("farthest", valid, max), ("nearest", valid, min),
    ("regression", [r for r in valid if prior.category(r.lines["linked"], r.truth.person.gap) == "within"], min),
  ):
    if subset:
      r = select(subset, key=lambda row: row.lines["gated"]-row.truth.person.gap)
      yield {"delay": delay, "case": name, "seq": r.seq, "id": r.truth.person.pid, "capture": r.source,
             "t": r.t, "target": r.truth.person.gap, **r.lines}


def entry_code(row, pid, method):
  if row is None:
    return "-"  # unpaired exposure or delivery beyond recording
  if not row.truth.person or row.truth.person.pid != pid:
    return "o"  # someone else is nearest or corridor no longer applies
  gap = row.truth.person.gap
  value = row.lines[method]
  if value is not None and value-gap > 3.+ps.EPS:
    return "x"
  return prior.category(value, gap)[0]


def arrivals(entries, rows, delay):
  """Follow each R38 direct entry, without extending the track or crediting other identities."""
  at = {(r.seq, r.t): r for r in rows}
  for event in entries:
    seq, pid, start, end = (int(event[k]) for k in ("seq", "id", "enter", "mid_end"))
    frames = [at.get((seq, t)) for t in range(start, end+1)]
    yield {"seq": seq, "id": pid, "delay": delay, "start": start, "end": end,
           **{k: "".join(entry_code(f, pid, k) for f in frames) for k in gate.METHODS}}


def run(directory, data, reports):
  signals = {int(r["seq"]): r for r in bound_report.read(data/"parallax_layers_signals.csv")}
  motions = kitti_motion.load(directory, pd.LEFT)
  truth = kitti_labels.load(directory)
  batches = {d: [] for d in ps.DELAYS}
  for key, motion in motions.items():
    signal = signals.pop(key)
    n = len(motion.speed)
    stamps = pc.arrivals(n)
    if int(signal["frames"]) != n or int(signal["matched"]) != int(np.sum(stamps > 0)):
      raise ValueError("Inconsistent paired recordings")
    choices = {d: list(gate.candidates(signal, motion.integrated, stamps, d)) for d in ps.DELAYS}
    seq = truth[key]
    scenes = view_camera.frames(directory, key, seq)
    references = [gt.truth(seq.people[seq.people[:, 0] == t], scene) for t, scene in enumerate(scenes)]
    for d, values in choices.items():
      batches[d].extend(Sample(key, t, source, lines, bool(motion.speed[t] < .1), references[t],
                               t >= 11 and all(f.empty for f in references[t-10:t+1])) for t, source, lines in values)
  if signals:
    raise ValueError("Unexpected source")
  summary = [r for d, rows in batches.items() for name in ("all", "near", "slow", "box") for r in summarize(rows, d, name)]
  saved = {(int(r["delay"]), r["group"], r["method"]): r for r in bound_report.read(reports/"parallax_station_broad.csv")
           if r["method"] in ("face", "linked")}
  for row in summary:
    index = row["delay"], row["group"], row["method"]
    if index in saved:
      expected = saved.pop(index)
      moving_trace.verify({k: item for k, item in row.items() if k in expected}, expected)
  if saved:
    raise ValueError("Missing comparison")
  entries = bound_report.read(reports/"parallax_side_entries.csv")
  return {"arrivals": [r for d, rows in batches.items() for r in arrivals(entries, rows, d)],
          "extremes": [r for d, rows in batches.items() for r in extremes(rows, d)],
          "summary": summary, "paired": [r for d, rows in batches.items() for r in reversals(rows, d)],
          "examples": [r for d, rows in batches.items() for r in examples(rows, d)]}


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("directory", type=Path)
  for name in ("data", "reports", "out"):
    cli.add_argument("--"+name, type=Path, required=True)
  args = cli.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  for name, rows in run(args.directory, args.data, args.reports).items():
    moving_trace.write(args.out/f"parallax_layers_{name}.csv", rows)


if __name__ == "__main__":
  main()
