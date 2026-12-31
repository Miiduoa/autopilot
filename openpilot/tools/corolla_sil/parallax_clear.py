"""Offline active visibility probe. A missing pair or blank disparity is never free-space evidence."""
import argparse
import csv
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_stereo, kitti_detect, parallax_audit_images as images, parallax_audit_stream as stream
from openpilot.tools.corolla_sil import parallax_edge_grid as edge, pixel_depth as pd
from openpilot.tools.corolla_sil.pedestrian_eval import verified

PATCH = 25
DEEP = 8


@dataclass(frozen=True)
class View:
  near: int  # minimum number of plausible ground points per lateral strip, Z [8, 14)
  far: int   # Z [14, 20)
  obstruction: int  # centimetres to near edge of first supported elevated bin, 0 if none


def support(x, y, z, focal):
  """KITTI rectified reference coordinates. Positive Y points down. No semantic or object labels."""
  if (x.ndim != 1 or x.shape != y.shape or x.shape != z.shape or not np.isfinite([x, y, z]).all()
      or not np.isfinite(focal) or focal <= 0 or (z <= 0).any()):
    raise ValueError("Invalid projected points")
  floor = (x >= -1.2) & (x < 1.2) & (y >= 1.35) & (y < 2.05) & (z >= 8.) & (z < 20.)
  col = np.searchsorted([-.4, .4], x[floor], side="right")
  bands = np.bincount(col + 3*(z[floor] >= 14.), minlength=6).reshape(2, 3)
  # Veto broad elevated objects even when there is no tall narrow pedestrian peak.
  above = (x >= -1.4) & (x < 1.4) & (y >= -.15) & (y < 1.15) & (z >= 2.5) & (z < 20.5)
  ix = np.floor(x[above]*10).astype(int)+14
  iz = np.floor(z[above]*4).astype(int)-10
  area = np.bincount(ix*72+iz, weights=z[above]**2/focal, minlength=28*72).reshape(28, 72)
  sat = np.pad(area.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
  boxes = sat[4:, 4:]-sat[:-4, 4:]-sat[4:, :-4]+sat[:-4, :-4]
  blocked = np.flatnonzero((boxes >= 3*pd.MIN_AREA).any(axis=0))
  return View(int(bands[0].min()), int(bands[1].min()), 250+25*int(blocked[0]) if len(blocked) else 0)


def visibility(raw, left, right):
  if raw.shape != (136, 560) or raw.dtype != np.int16:
    raise ValueError("Expected half-size 1216-crop stereo disparity")
  v, u = np.nonzero(raw >= 128)
  points = pd.xyz(2*u+96.5, 2*v+98.5, raw[v, u].astype(float)/8., left, right)
  return support(*points, left[0, 0]*left[1, 1]/4.)


def flags(view, warning):
  patch = bool(view is not None and not warning and view.obstruction == 0 and view.near >= PATCH)
  return patch, bool(patch and view is not None and view.far >= DEEP)


def arrivals(n):
  right = images.offsets(n, "blocks")
  left, _ = stream.plan(right, np.zeros(n), "stamp")
  if (left[1:][left[1:] >= 0] != right[1:][left[1:] >= 0]).any():
    raise ValueError("Exposure mismatch")
  return left


def views(directory, parts, key):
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
  for t, i in enumerate(arrivals(len(sample.frames))):
    if i < 0 or t == 0:
      yield None
      continue
    a = pd.decode(cv, source[i], sample, 2, crop_stop=edge.RIGHT_EDGE)
    b = pd.decode(cv, other[i], sample, 2, crop_stop=edge.RIGHT_EDGE)
    yield visibility(stereo.compute(a, b), left, right)


def warnings(reports):
  raw = {}
  with (reports/"parallax_guard_signals.csv").open() as f:
    for r in csv.DictReader(f):
      key = int(r["seq"])
      if (key in raw or len(r["stamp"]) != len(pd.LEFT[key].frames) or set(r["stamp"])-set("0123")
          or any(c != "0" and (t == 0 or i < 0) for t, (c, i) in enumerate(zip(r["stamp"], arrivals(len(r["stamp"])), strict=True)))):
        raise ValueError("Invalid source stream")
      raw[key] = [c != "0" for c in r["stamp"]]
  if raw.keys() != pd.LEFT.keys():
    raise ValueError("Missing recording")
  return raw


def write(path, rows):
  with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("directory", type=Path)
  for field in ("parts", "reports", "out"):
    cli.add_argument("--"+field, type=Path, required=True)
  args = cli.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  alerts = warnings(args.reports)
  signals, evidence = [], []
  for key in (19, 17, 6, 15, 16, 3, 12, 14, 18):
    records = list(views(args.directory, args.parts, key))
    valid = [flags(v, w) for v, w in zip(records, alerts[key], strict=True)]
    codes = ["".join(str(int(f)) for f in a) for a in zip(*valid, strict=True)]
    signals.append({"seq": key, "patch": codes[0], "deep": codes[1]})
    evidence.append({"seq": key, **{name: "|".join(str(getattr(v, name)) if v is not None else "-" for v in records)
                                  for name in ("near", "far", "obstruction")}})
    print(key, len(records), codes[0].count("1"), codes[1].count("1"), flush=True)
  write(args.out/"parallax_clear_signals.csv", signals)
  write(args.out/"parallax_clear_views.csv", evidence)


if __name__ == "__main__":
  main()
