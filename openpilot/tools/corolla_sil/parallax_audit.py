"""Score annotation visibility in the stereo crop and inspect two apparent empty-road episodes."""
import argparse
from collections import Counter
from pathlib import Path


from openpilot.tools.corolla_sil import bound_report, kitti_labels, kitti_motion, moving_trace, parallax_evidence as pe
from openpilot.tools.corolla_sil import parallax_grid as pg, parallax_motion as pm, pixel_depth as pd, pixel_evidence, pixel_vacancy, view_camera


def overlap(row):
  left, top, right, bottom = row[2:6]
  if right <= left or bottom <= top:
    raise ValueError("Degenerate annotation")
  width = max(0., min(1056., right)-max(96., left))
  height = max(0., min(370., bottom)-max(98., top))
  return float(width*height/((right-left)*(bottom-top)))


def controls(name, key, start, end, directory, seq, motion, grids):
  groups = view_camera.frames(directory, key, seq)
  tracker = pm.Tracker()
  for t, grid in enumerate(grids[0, :end+1]):
    pose = motion.integrated[t]
    tracks = tracker.step(grid, pose).local(pose)
    if t < start:
      continue
    if pixel_evidence.nearby(groups[t]) or grid[pg.MIDDLE].max() < pd.MIN_AREA:
      raise ValueError("Unexpected donor window")
    tracks.xyz[:] = tracks.xyz.round(6)
    central = abs(tracks.xyz[:, 0]) <= pm.WIDTH
    moving = central & (abs(tracks.velocity[:, 0]) >= .45)
    rows = seq.people[seq.people[:, 0] == t]
    pairs = pe.pair(tracks, rows)
    incoming = set(tracks.entering()[0])
    ids = sorted(int(rows[j, 1]) for j, i in pairs.items() if i in incoming)
    yield {"clip": name, "seq": key, "frame": t, "surface": 1, "central_peaks": int(central.sum()), "moving": int(moving.sum()),
           "incoming": len(incoming), "matched": "|".join(map(str, ids)), "peak_vx": float(abs(tracks.velocity[central, 0]).max(initial=0.))}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  labels = kitti_labels.load(args.directory)
  samples = bound_report.read(args.out/"parallax_incoming.csv")
  groups = {}
  for sample in samples:
    key, t, pid = (int(sample[k]) for k in ("seq", "frame", "id"))
    people = labels[key].people
    row, = people[(people[:, 0] == t) & (people[:, 1] == pid)]
    fraction = overlap(row)
    category = "none" if fraction == 0. else "full" if fraction >= 1.-1e-10 else "partial"
    for seq in (key, "all"):
      total = groups.setdefault((seq, category), Counter())
      total.update(samples=1, paired=int(sample["paired"]), predicted=int(sample["predicted"]), occluded=int(row[10] != 0))
  moving_trace.write(args.out/"parallax_crop.csv", [{"seq": k, "view": v, **c} for (k, v), c in groups.items()])
  motion = kitti_motion.load(args.directory, [k for k, _, _ in pixel_vacancy.DONORS.values()])
  rows = [row for name, (k, a, b) in pixel_vacancy.DONORS.items()
          for row in controls(name, k, a, b, args.directory, labels[k], motion[k], pg.load(args.out, k))]
  moving_trace.write(args.out/"parallax_control.csv", rows)


if __name__ == "__main__":
  main()
