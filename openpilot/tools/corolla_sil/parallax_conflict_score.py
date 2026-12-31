"""Reproduce the anonymous side-vs-centre conflict audit; labels are scored separately after estimates."""
import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, kitti_labels, kitti_motion, moving_trace, parallax_clear, parallax_conflict as probe
from openpilot.tools.corolla_sil import parallax_conflict_truth as attribution
from openpilot.tools.corolla_sil import parallax_edge_grid as edge, parallax_layers_score as layers, parallax_station as ps
from openpilot.tools.corolla_sil import parallax_station_broad as prior, parallax_station_truth as gt, pixel_depth as pd, view_camera

NAMES = ("linked", "gated", "inward")
GROUPS = ("all", "outside19", "slow", "near", "box", "occluded")
FLAGS = {"base": "b", "single": "s", "tied": "t", "separate": "d"}
REASONS = {"base": "b", "depth": "d", "lateral": "l", "motion": "m", "enter": "e"}


@dataclass(frozen=True)
class Scored:
  frame: layers.Sample
  decision: probe.Decision
  check: attribution.Check | None

  def code(self, method, group="all"):
    estimate = self.frame.lines[method]
    ref = layers.target(self.frame, group)
    if ref is None:
      return str(int(estimate is not None)) if self.frame.truth.empty else "."
    if estimate is not None and abs(estimate-ref) > 3.+ps.EPS:
      return "x" if estimate > ref else "s"
    return prior.category(estimate, ref)[0]


def group_rows(rows, group):
  for row in rows:
    r = row.frame
    if (group in ("all", "box") or (group == "outside19" and r.seq != 19) or (group == "slow" and r.slow)
        or (group == "near" and r.truth.person and r.truth.person.xyz[2] < 8.)
        or (group == "occluded" and r.truth.person and r.truth.person.occ in (1, 2))):
      yield row


def summary(rows, delay):
  for group in GROUPS:
    subset = list(group_rows(rows, group))
    for method in probe.METHODS:
      counts = Counter(r.code(method, group) for r in subset)
      yield {"delay": delay, "group": group, "method": method, "n": len(subset), "positive": sum(counts[k] for k in "mewlxs"),
             "missing": counts["m"], "early": counts["e"]+counts["s"], "early3": counts["s"], "within": counts["w"],
             "late": counts["l"]+counts["x"], "late3": counts["x"], "clear": counts["0"]+counts["1"], "extras": counts["1"],
             "changes": sum(r.frame.lines["linked"] != r.frame.lines[method] for r in subset)}


def timelines(rows, n, delay):
  """One column per recording frame including non-receipts, no omission of negative results."""
  cells = {r.frame.t: r for r in rows}
  if len(cells) != len(rows) or not all(0 < k < n for k in cells):
    raise ValueError("Duplicate receipt or outside recording")
  return {"seq": rows[0].frame.seq, "delay": delay,
          "conflict": "".join(FLAGS[cells[t].decision.conflict] if t in cells else "-" for t in range(n)),
          "decision": "".join(REASONS[cells[t].decision.reason] if t in cells else "-" for t in range(n)),
          **{k: "".join(cells[t].code(k) if t in cells else "-" for t in range(n)) for k in NAMES}}


def uncertainty(rows, delay):
  for flag in FLAGS:
    part = [r for r in rows if r.decision.conflict == flag]
    score = Counter(r.code("inward") for r in part)
    changes = Counter((r.code("gated"), r.code("inward")) for r in part)
    yield {"delay": delay, "conflict": flag, "n": len(part), "accepted": sum(r.decision.reason == "enter" for r in part),
           "clear": score["0"]+score["1"], "positive": sum(score[k] for k in "mewlxs"),
           "missing": score["m"], "early": score["s"]+score["e"], "early3": score["s"], "within": score["w"],
           "late": score["l"]+score["x"], "late3": score["x"], "flips": changes["s", "x"]}


def examples(rows, delay):
  """All overrides, all new >3 m overestimates vs R41 and specified development windows."""
  for r in rows:
    f = r.frame
    comparison = f.seq == 19 and delay == 5 and (204 <= f.t <= 215 or 661 <= f.t <= 666 or 937 <= f.t <= 940 or 1021 <= f.t <= 1037)
    if not (comparison or r.decision.reason == "enter" or (r.code("inward") == "x" and r.code("gated") != "x")):
      continue
    decision = r.decision
    w = decision.witness
    props = {} if r.check is None else vars(r.check)
    yield {"delay": delay, "seq": f.seq, "t": f.t, "capture": f.source, "pid": f.truth.person.pid if f.truth.person else None,
           "target": layers.target(f, "all"), "box_pid": f.truth.box_pid, "box_gap": f.truth.box_gap,
           "reason": decision.reason, "conflict": decision.conflict, **{k: f.lines[k] for k in NAMES},
           "low": props.get("low"), "high": props.get("high"),
           **{k: int(props[k]) if props.get(k) is not None else None for k in ("same", "other", "typed", "chosen")},
           **{k: getattr(w, k) if w else None for k in ("key", "age", "col", "x", "z", "vx", "at", "depth")}}


def compare(summary_rows, reports):
  old = {(int(r["delay"]), r["group"], r["method"]): r for r in bound_report.read(reports/"parallax_layers_summary.csv")
         if r["method"] in ("face", "linked", "gated")}
  for r in summary_rows:
    key = r["delay"], r["group"], r["method"]
    if key in old:
      expected = old.pop(key)
      moving_trace.verify({k: item for k, item in r.items() if k in expected}, expected)
  if old:
    raise ValueError("Missing R41 reference")


def run(directory, cache, reports, data):
  signals = {int(r["seq"]): r for r in bound_report.read(reports/"parallax_layers_signals.csv")}
  masks = {int(r["seq"]): r for r in bound_report.read(data/"parallax_conflict_masks.csv")}
  if masks.keys() != signals.keys() or signals.keys() != pd.LEFT.keys():
    raise ValueError("Unexpected sequence list")
  motions = kitti_motion.load(directory, pd.LEFT)
  references = kitti_labels.load(directory)
  batches = {d: [] for d in ps.DELAYS}
  sequences = []
  for key, m in motions.items():
    mask = masks[key]
    signal = signals[key]
    n = len(m.speed)
    stamps = parallax_clear.arrivals(n)
    fields = probe.images.unpack(signal, mask["masks"])
    if int(signal["frames"]) != n or int(mask["samples"]) != len(fields):
      raise ValueError("Wrong exposure count")
    grids = edge.load(cache, key)[0]
    history = dict(probe.anchors(grids, m.integrated, stamps))
    choices = {d: list(probe.candidates(signal, fields, m.integrated, stamps, history, d)) for d in ps.DELAYS}
    seq = references[key]
    scenes = view_camera.frames(directory, key, seq)
    truths = [gt.truth(seq.people[seq.people[:, 0] == t], scene) for t, scene in enumerate(scenes)]
    for d, decisions in choices.items():
      rows = []
      for c in decisions:
        truth = truths[c.t]
        check = None
        if c.reason != "base":
          people = seq.people[seq.people[:, 0] == c.i]
          check = attribution.check(scenes[c.i], people, truth.person.pid if truth.person else None, fields[c.i],
                                    probe.images.isolated(signal, c.i), c)
        rows.append(Scored(layers.Sample(key, c.t, c.i, c.lines, bool(m.speed[c.t] < .1), truth, False), c, check))
      batches[d].extend(rows)
      sequences.append(timelines(rows, n, d))
  scores = [r for d, rows in batches.items() for r in summary(rows, d)]
  compare(scores, reports)
  return {"uncertainty": [r for d, rows in batches.items() for r in uncertainty(rows, d)],
          "attribution": [r for d, rows in batches.items() for r in attribution.attribution(rows, d)],
          "summary": scores, "timelines": sequences, "examples": [r for d, rows in batches.items() for r in examples(rows, d)]}


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("directory", type=Path)
  for arg in ("cache", "reports", "data", "out"):
    cli.add_argument("--"+arg, type=Path, required=True)
  args = cli.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  for name, rows in run(args.directory, args.cache, args.reports, args.data).items():
    moving_trace.write(args.out/f"parallax_conflict_{name}.csv", rows)


if __name__ == "__main__":
  main()
