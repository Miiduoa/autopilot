"""Regenerate the offline KITTI range-candidate evidence. No ground truth enters station estimation."""
import argparse
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, kitti_labels, kitti_motion, moving_trace, parallax_edge_grid, parallax_station as ps
from openpilot.tools.corolla_sil import parallax_station_score as score, parallax_station_truth as gt, pixel_depth as pd, view_camera


def run(directory, cache, reports):
  original = {int(r["seq"]): r for r in bound_report.read(reports/"parallax_edge_summary.csv") if (r["edge"], r["mode"]) == ("1216", "sync")}
  labels = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, pd.LEFT)
  data, sources = [], []
  for key, m in motions.items():
    grids = parallax_edge_grid.load(cache, key)[0]
    predictions = list(ps.stream(grids, m.integrated, m.gps))
    seq = labels[key]
    scenes = view_camera.frames(directory, key, seq)
    frames = [gt.truth(seq.people[seq.people[:, 0] == t], scene) for t, scene in enumerate(scenes)]
    transitions = dict(gt.transitions(frames, m.integrated))
    rows = [score.Sample(key, t, bool(m.speed[t] < .1), s, transitions.get(t), p,
                         t >= 11 and all(f.empty for f in frames[t-10:t+1]))
            for t, (s, p) in enumerate(zip(frames[1:], predictions, strict=True), 1)]
    active = [r for r in rows if r.predicted[0]["face"] is not None]
    check = {"frames": len(rows), "positive": sum(bool(r.truth.person) for r in rows), "people": sum(r.truth.count for r in rows),
             "empty": sum(r.truth.near_empty for r in rows), "surface": len(active),
             "surface_hit": sum(bool(r.truth.person) for r in active), "empty_surface": sum(r.truth.near_empty for r in active)}
    moving_trace.verify(check, original.pop(key))
    sources.append({"seq": key, **check, "box": sum(r.truth.box_gap is not None for r in rows),
                    "switches": len(transitions), "type_clear": sum(r.truth.empty for r in rows),
                    "clear_history": sum(r.clear_history for r in rows)})
    data.extend(rows)
    print(key, check["positive"], len(transitions), flush=True)
  if original:
    raise ValueError("Missing original recordings")
  return {"source": sources, "summary": list(score.summarize(data)), "controls": list(score.controls(data)),
          "changes": list(score.changes(data)), "losses": list(score.losses(data)), "ledger": list(score.ledger(data))}


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("directory", type=Path)
  for name in ("cache", "reports", "out"):
    cli.add_argument("--"+name, type=Path, required=True)
  args = cli.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  for name, rows in run(args.directory, args.cache, args.reports).items():
    moving_trace.write(args.out/f"parallax_station_{name}.csv", rows)


if __name__ == "__main__":
  main()
