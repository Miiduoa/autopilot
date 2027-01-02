"""Re-score the same paths against closer pedestrian labels. This is a sensitivity check, not new sensor input."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_fresh_window as study, crossing_fresh_window_score as windows
from openpilot.tools.corolla_sil import crossing_passage_score as score, moving_trace

OFFSETS = (0, 5, 10, 15, 20, 30, 40)
MODES = ("visible", *study.MODES)


def shifted(gt, cm, nearer):
  if nearer not in OFFSETS or cm not in study.sim.study.CM:
    raise ValueError("Unsupported displacement")
  labels = gt.copy()
  person = labels[:, 1] == 2
  if not np.any(person) or not np.allclose(labels[person, 8], 18.+cm/100.+score.replay.BUMPER+.30, atol=1e-8, rtol=0.):
    raise ValueError("Expected a transverse path at a constant range")
  labels[person, 8] -= nearer/100.
  return labels


def table(pauses, variants, prior_rows, root):
  pair = pauses[0]
  if variants[0] != pair:
    raise ValueError("Mismatched dynamics or delay")
  visible = {(int(r["cm"]), r["kind"]): r for r in bound_report.read(root/"crossing_fresh_pause.csv")
             if (r["plant"], int(r["delay"])) == pair and r["mode"] == "visible"}
  previous = {(r["cm"], r["mode"], r["kind"]): r for r in prior_rows}
  rows = []
  for cm, mode, kind in product(study.sim.study.CM, MODES, study.sim.study.WALK):
    key = cm, mode, kind
    _, archive, cases = pauses if mode == "visible" else variants
    start, idx, _, _ = cases[key]
    trace = archive[idx]
    labels = study.pause.scene(cm, start, kind, mode != "visible", {}).scene.gt
    baseline = score.timing(trace, labels, cm, start+10, kind)
    if mode == "visible":
      moving_trace.verify({"start": start/10., **baseline}, visible[cm, kind])
    elif not all(previous[key][k] == v for k, v in baseline.items()):
      raise ValueError("Different trajectory before offset")
    for nearer in OFFSETS:
      gt = shifted(labels, cm, nearer)
      stats = score.timing(trace, gt, cm-nearer, start+10, kind)
      if (stats["contact_s"] or 35.) > (baseline["contact_s"] or 35.)+1e-8:
        raise ValueError("Cannot use time after reference contact")
      rows.append({"plant": pair[0], "delay": pair[1], "cm": cm, "kind": kind, "mode": mode, "nearer_cm": nearer,
                   "entry_s": stats["entry_s"], "front_s": stats["front_s"], "result": stats["result"],
                   "contact_s": stats["contact_s"], "impact_kph": stats["impact_kph"], "gap_m": stats["gap_m"]})
  return rows


def both(pauses, variants, root):
  previous = windows.table(variants, root)
  return previous, table(pauses, variants, previous, root)


def run(pair, root):
  pauses = study.pause.batch(pair)
  return both(pauses, study.batch(pair, reuse=pauses), root)


def write(out, groups):
  prior, offsets = zip(*groups, strict=True)
  rows = []
  for pair, group in zip(study.sim.study.PAIRS, offsets, strict=True):
    if len(group) != 210 or any((r["plant"], r["delay"]) != pair for r in group):
      raise ValueError("Incomplete displacement trials")
    rows.extend(group)
  windows.write(out, prior)
  moving_trace.write(out/"crossing_fresh_offset.csv", rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool:
    futures = [pool.submit(run, pair, args.reports) for pair in study.sim.study.PAIRS]
    write(args.out, (f.result() for f in futures))


if __name__ == "__main__":
  main()
