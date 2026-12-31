"""Regenerate compact synchronous evidence from original left and right PNG pairs. No actor labels."""
import argparse
from importlib import import_module
from pathlib import Path


from openpilot.tools.corolla_sil import bound_report, camera_stereo, kitti_detect, parallax_clear as pc, parallax_edge_grid as edge
from openpilot.tools.corolla_sil import parallax_grid as pg, parallax_layers as pl, pixel_depth as pd
from openpilot.tools.corolla_sil.pedestrian_eval import verified


def collect(directory, parts, cache, key, old):
  cv = import_module("cv2")
  cv.setNumThreads(1)
  cv.ocl.setUseOpenCL(False)
  sample = pd.LEFT[key]
  source = kitti_detect.images(verified(parts/f"{key:04d}.part", sample.digest), key, sample=sample)
  other = kitti_detect.images(verified(parts/f"{key:04d}.right", pd.RIGHT[key][2]), key, sample=sample, camera=3)
  left, right = camera_stereo.projections(directory/"data_tracking_calib.zip", key)
  stereo = cv.StereoSGBM_create(minDisparity=8, numDisparities=64, blockSize=5, P1=200, P2=800,
                               disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=10, speckleWindowSize=15,
                               speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM)
  past = {int(i): int(v) for i, v in zip(pc.arrivals(len(source)), old, strict=True) if i >= 1}
  grid = edge.load(cache, key)[0]
  columns = []
  timeline = []
  pairs = checked = 0
  for i in sample.frames:
    a = pd.decode(cv, source[i], sample, 2, crop_stop=edge.RIGHT_EDGE)
    b = pd.decode(cv, other[i], sample, 2, crop_stop=edge.RIGHT_EDGE)
    raw = stereo.compute(a, b)
    reverse = stereo.compute(b[:, ::-1].copy(), a[:, ::-1].copy())[:, ::-1]
    prior = grid[i, pg.RADIUS-pl.RADIUS:pg.RADIUS+pl.RADIUS+1]
    codes, total, agreed, n, good = pl.inspect(raw, reverse, left, right, prior, past.get(i))
    columns.append(codes)
    pairs += n
    checked += good
    if key == 19 and (650 <= i <= 666 or 1013 <= i <= 1037):
      timeline.append({"seq": key, "t": i, **{k: pl.decode(v) for k, v in codes.items()}, **pl.detail(total, agreed)})
    if i % 250 == 0:
      print(key, i, flush=True)
  return {"seq": key, "frames": len(columns), "matched": len(past), "pixels": pairs, "agreed": checked,
          **{k: "".join(c[k] for c in columns) for k in pl.LABELS}}, timeline


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("directory", type=Path)
  for name in ("parts", "cache", "reports", "out"):
    cli.add_argument("--"+name, type=Path, required=True)
  args = cli.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  old = {int(r["seq"]): r["obstruction"].split("|") for r in bound_report.read(args.reports/"parallax_clear_views.csv")}
  rows, timeline = [], []
  for key in (19, 17, 16, 15, 6, 3, 12, 14, 18):
    signal, examples = collect(args.directory, args.parts, args.cache, key, old[key])
    rows.append(signal)
    timeline.extend(examples)
  pc.write(args.out/"parallax_layers_signals.csv", rows)
  pc.write(args.out/"parallax_layers_detail.csv", timeline)


if __name__ == "__main__":
  main()
