"""Post-hoc attribution in KITTI 0004. Report only derived measurements, never images or source annotations."""
import argparse
import io
from itertools import product
from pathlib import Path
import zipfile

import numpy as np

from openpilot.tools.corolla_sil import focus_pair, focus_replay, focus_unmatched, kitti_labels, kitti_motion, kitti_regionlets
from openpilot.tools.corolla_sil import moving_eval, moving_trace, video_tracker
from openpilot.tools.corolla_sil.pedestrian_eval import verified

START, END = 188, 248


def annotation_rows(directory):
  data = verified(directory / "data_tracking_label_2.zip", kitti_labels.LABELS_SHA)
  with zipfile.ZipFile(io.BytesIO(data)) as archive:
    rows = [r.split() for r in archive.read("training/label_02/0004.txt").decode("ascii").splitlines()]
  return [r for r in rows if START <= int(r[0]) <= END]


def transformed(values, pose):
  """Bottom center and horizontal clearance of the whole cuboid from a straight 1.80 m wide strip."""
  h, w, length, x, y, z, yaw = values
  if not np.isfinite(values).all() or min(h, w, length) <= 0.:
    raise ValueError("Invalid box geometry")
  c, s = np.cos(yaw), np.sin(yaw)
  center = pose @ np.array([x, y, z, 1.])
  corners = np.array([[x+c*i+s*k, y+j, z-s*i+c*k, 1.]
                      for i, j, k in product((-length/2, length/2), (-h, 0.), (-w/2, w/2))])
  lateral = corners @ pose[0]
  margin = max(lateral.min(), -lateral.max()) - .90
  return float(center[0]), float(center[2]), float(margin)


def actor_rows(raw, motion):
  labels = [r for r in raw if r[2] in ("Pedestrian", "Cyclist")]
  rows = []
  for track in sorted({int(r[1]) for r in labels}):
    group = sorted([r for r in labels if int(r[1]) == track], key=lambda r: int(r[0]))
    frames = [int(r[0]) for r in group]
    if len(frames) != len(set(frames)):
      raise ValueError("Repeated annotation")
    row = {"id": track, "kind": group[0][2], "first": frames[0], "last": frames[-1], "samples": len(group),
           "truncated": sum(int(r[3]) != 0 for r in group), **{f"occlusion_{k}": sum(int(r[4]) == k for r in group) for k in range(4)}}
    for prefix, poses in (("", motion.integrated), ("gps_", motion.gps)):
      rel = np.linalg.inv(poses[START]) @ poses[frames]
      x, z, gap = np.array([transformed(np.array(r[10:17], float), t) for r, t in zip(group, rel, strict=True)]).T
      row.update({prefix+"closest_center_m": float(np.min(np.abs(x))), prefix+"min_side_gap_m": float(gap.min()),
                  prefix+"gap_frame": frames[int(gap.argmin())], prefix+"delta_x_m": float(x[-1]-x[0]),
                  prefix+"forward_span_m": float(np.ptp(z))})
    rows.append(row)
  return rows


def fraction(box, candidates):
  """Fraction of the detection area covered by each larger label, not IoU or an identity assignment."""
  dims = np.maximum(0., np.minimum(candidates[:, 2:], box[2:])-np.maximum(candidates[:, :2], box[:2]))
  return dims.prod(axis=1)/np.prod(box[2:]-box[:2])


def overlap(box, truth, region, other):
  def boxes(kind):
    return np.array([r[6:10] for r in truth if r[2] == kind], dtype=float).reshape(-1, 4)

  def iou(b):
    return float(video_tracker.iou_matrix(box[None], b).max(initial=0.))

  return {"person_iou": iou(boxes("Pedestrian")), "cyclist_iou": iou(boxes("Cyclist")),
          "riders_covering_90pct": "|".join(r[1] for r, overlap in zip((a for a in truth if a[2] == "Cyclist"),
                                          fraction(box, boxes("Cyclist")), strict=True) if overlap >= .90),
          "rider_cover": float(fraction(box, boxes("Cyclist")).max(initial=0.)),
          "ignore_cover": float(fraction(box, boxes("DontCare")).max(initial=0.)),
          "other_iou": iou(other), "regionlets_iou": iou(region)}


def diagnose(directory: Path, extra: Path):
  seq = kitti_labels.load(directory)[4]
  motion = kitti_motion.load(directory, keys=[4])[4]
  wide, crop = focus_replay.streams(4, extra, extra)
  a, obs_a = focus_pair.track(wide, seq.frames, seq.p2)
  b, obs_b = focus_pair.track(crop, seq.frames, seq.p2)
  fixed = focus_pair.select(a, b, motion, seq.p2, START)
  live = focus_pair.select(a, b, motion, seq.p2)
  # Labels and independent Regionlets proposals only enter the audit.
  raw = annotation_rows(directory)
  public = kitti_regionlets.load(directory)[4]
  rows = []
  for source, stream, obs, mask, original, other in (
      ("focus", b, obs_b, fixed.confirmed, live.confirmed, wide), ("square", a, obs_a, fixed.prior, live.prior, crop)):
    owners = moving_eval.owners(seq, obs)
    audit = focus_unmatched.check(stream, motion, seq.p2, START)
    pred = audit.forecast
    active = (stream.frames >= START) & (stream.frames <= END)
    tracks = np.unique(stream.tracks[mask & active])
    camera = focus_unmatched.check(stream, motion, seq.p2).forecast
    for i in np.flatnonzero(active & np.isin(stream.tracks, tracks)):
      frame = int(stream.frames[i])
      truth = [r for r in raw if int(r[0]) == frame]
      owner = int(owners[i])
      matched = next((r for r in truth if int(r[1]) == owner and r[2] == "Pedestrian"), None)
      region = public[(public[:, 0] == frame) & (public[:, 5] >= 1.), 1:5]
      measures = overlap(stream.boxes[i], truth, region, other[other[:, 0] == frame, 1:5])
      valid = np.isfinite(audit.slope[i])
      rows.append({"source": source, "frame": frame, "track": int(stream.tracks[i]), "score": float(stream.score[i]),
                   "history": int(pred.count[i]), "person": owner, "occlusion": None if matched is None else int(matched[4]),
                   **measures, "capture_alert": bool(original[i] and stream.points[i, 4] <= 35.),
                   "capture_x_m": float(camera.x[i]), "capture_vx_mps": float(camera.vx[i]),
                   "alert": bool(mask[i]), "short_horizon": bool(pred.original[i]), "plane": bool(mask[i] and (source == "square" or audit.keep[i])),
                   "x_m": float(pred.x[i]), "z_m": float(pred.z[i]), "vx_mps": float(pred.vx[i]), "median_mps": float(pred.slope[i]),
                   "z_span_m": float(audit.span[i]) if valid else None, "plane_vx_mps": float(audit.slope[i]) if valid else None,
                   "plane_median_mps": float(audit.median[i]) if valid else None})
  return rows, actor_rows(raw, motion)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--extra", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  rows, actors = diagnose(args.directory, args.extra)
  moving_trace.write(args.out/"focus_unmatched_tracks.csv", rows)
  moving_trace.write(args.out/"focus_unmatched_actors.csv", actors)


if __name__ == "__main__":
  main()
