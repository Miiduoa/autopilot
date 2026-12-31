"""Compare two range summaries on identical R36 paired timestamps, accounting for absent exposures."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, kitti_labels, kitti_motion, moving_trace, parallax_clear, parallax_edge_grid
from openpilot.tools.corolla_sil import parallax_grid as pg, parallax_station as ps, parallax_station_score as score
from openpilot.tools.corolla_sil import parallax_station_truth as gt, pixel_depth as pd, view_camera


def nearest(grid):
  supported = np.flatnonzero((grid[pg.MIDDLE] >= pd.MIN_AREA).any(axis=0))
  return float(pd.Z[supported[0]]-.50) if len(supported) else None


def transfer(depth, relative):
  """Both inputs are scalar depths. Approximate each by a stationary point at X=0, Y=.45."""
  if depth is None:
    return None
  if not 2.5 <= depth <= 19.5 or relative.shape != (4, 4) or not np.isfinite(relative).all():
    raise ValueError("Bad support range or pose")
  z = float(relative[2] @ np.array([0., .45, depth, 1.]))
  return z-ps.BUMPER if ps.BUMPER < z <= 19.5+ps.EPS else None


def pairs(grids, poses, stamps, obstruction, delay):
  if (len(grids) != len(stamps) or len(stamps) != len(obstruction) or delay not in ps.DELAYS
      or poses.shape != (len(grids), 4, 4)):
    raise ValueError("Incomplete stream or invalid delay")
  last = 0
  last_support = -ps.KEEP-1
  for arrival in range(1, len(stamps)-delay):
    source = int(stamps[arrival])
    value = obstruction[arrival]
    if source < 0 and value == "-":
      continue
    if not last < source <= arrival or arrival-source > 1 or value == "-":
      raise ValueError("Invalid exposure order or missing range")
    last = source
    t = arrival+delay
    relative = np.linalg.inv(poses[t]) @ poses[source]
    face = transfer(nearest(grids[source]), relative)
    broad = transfer(int(value)/100. if int(value) else None, relative)
    both = min((v for v in (face, broad) if v is not None), default=None)
    if face is not None:
      last_support = source
    linked = both if source-last_support <= ps.KEEP else None
    yield t, source, {"face": face, "broad": broad, "both": both, "linked": linked}


def category(estimate, target):
  if estimate is None:
    return "missing"
  diff = estimate-target
  return "late" if diff > score.BAND+ps.EPS else "early" if diff < -score.BAND-ps.EPS else "within"


def evaluate(data, delay):
  for group, subset in (("all", data), ("slow", [r for r in data if r[3]])):
    for method in ("face", "broad", "both", "linked"):
      active = [(tr.person.gap, lines[method]) for (t, origin, lines, slow, tr) in subset if tr.person]
      error = np.array([b-a for a, b in active if b is not None])
      pairs = [(category(lines["face"], tr.person.gap), category(lines[method], tr.person.gap))
               for _, _, lines, _, tr in subset if tr.person]
      clear = [lines[method] for (t, origin, lines, slow, tr) in subset if tr.empty]
      yield {"delay": delay, "group": group, "method": method, "receipts": len(subset),
             "aged": sum(t-origin > delay for t, origin, *_ in subset), "positive": len(active),
             "missing": len(active)-len(error), "early": int((error < -score.BAND-ps.EPS).sum()),
             "within": int((abs(error) <= score.BAND+ps.EPS).sum()), "late": int((error > score.BAND+ps.EPS).sum()),
             "late3": int((error > 3.+ps.EPS).sum()), "clear": len(clear), "extras": sum(v is not None for v in clear),
             **{f"{start}_{end}": pairs.count((start, end)) for start in ("missing", "late", "within")
                for end in ("early", "within", "late", "missing") if start != end}}


def run(directory, cache, reports):
  summaries = {int(r["seq"]): r["obstruction"].split("|") for r in bound_report.read(reports/"parallax_clear_views.csv")}
  motion = kitti_motion.load(directory, pd.LEFT)
  labels = kitti_labels.load(directory)
  rows, examples = {d: [] for d in ps.DELAYS}, []
  for key, m in motion.items():
    grid = parallax_edge_grid.load(cache, key)[0]
    stream = parallax_clear.arrivals(len(grid))
    forecasts = {d: list(pairs(grid, m.integrated, stream, summaries[key], d)) for d in ps.DELAYS}
    seq = labels[key]
    frames = [gt.truth(seq.people[seq.people[:, 0] == t], scene) for t, scene in enumerate(view_camera.frames(directory, key, seq))]
    for d, ordered in forecasts.items():
      for t, source, lines in ordered:
        frame = frames[t]
        rows[d].append((t, source, lines, bool(m.speed[t] < .1), frame))
        if key == 19 and frame.person and frame.person.pid in (56, 83) and t in (*range(661, 672), *range(1021, 1038)):
          examples.append({"seq": key, "t": t, "id": frame.person.pid, "delay": d, "capture": source,
                           "target": frame.person.gap, **lines})
  return {"broad": [r for d, data in rows.items() for r in evaluate(data, d)], "examples": examples}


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
