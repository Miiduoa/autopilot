"""Standalone, offline KITTI stereo surface probe. No object boxes, labels or vehicle controls."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_stereo, kitti_detect
from openpilot.tools.corolla_sil.pedestrian_eval import verified

LEFT = {
  **camera_stereo.LEFT,
  14: kitti_detect.Sample(5627214961, 5710126036, "d37d72a57b94f90bcfe6bcc599db850af01d1ae5ba3656c50e784999d0b24d29", 1224, 370, tuple(range(106))),
  18: kitti_detect.Sample(3960635919, 4253144609, "6963800c7ef27e4b10e58a22f5c46278b93c08dde9078661e7748b693f9dbedc", 1238, 374, tuple(range(339))),
}
RIGHT = {
  **camera_stereo.RIGHT,
  14: (5373048082, 5451599543, "4beb6361bb8dd4e6e86a16e4030d64a6b905126780fbd7971cb6c5b645d8b0e7"),
  18: (3785392563, 4064518490, "e3279ecf03cfc608a906d79045de9c354fe82b0e3819217cdebd5c2ba0e23036"),
}

# Grid centres, metres in KITTI's rectified reference camera. Positive Y points down.
X = np.arange(-12, 13)/10.
Z = np.arange(12, 81)/4.
MIN_AREA = .03
LAGS = (0, 1)


def xyz(u, v, disparity, left, right):
  """Solve u2, u3, v2 including unequal projection depth offsets."""
  if (left.shape != (3, 4) or right.shape != (3, 4) or not np.array_equal(left[:, :3], right[:, :3])
      or not np.isfinite([left, right]).all() or right[0, 3] >= left[0, 3] or (disparity <= 0.).any()):
    raise ValueError("Expected rectified KITTI color projections and positive disparities")
  depth = (left[0, 3]-right[0, 3]+u*(right[2, 3]-left[2, 3]))/disparity-right[2, 3]
  x = ((u-left[0, 2])*depth + u*left[2, 3]-left[0, 3])/left[0, 0]
  y = ((v-left[1, 2])*depth + v*left[2, 3]-left[1, 3])/left[1, 1]
  return x, y, depth


def support(x, y, z, focal_product, *, radius=12):
  """Minimum projected area across three vertical bands in overlapping .4 x 1 m columns."""
  if (x.ndim != 1 or x.shape != y.shape or x.shape != z.shape or not np.isfinite([x, y, z]).all()
      or not np.isfinite(focal_product) or focal_product <= 0):
    raise ValueError("Expected finite aligned 3D points and camera calibration")
  if type(radius) is not int or not 1 <= radius <= 100:
    raise ValueError("Expected a half width in decimetres")
  limit, width = (radius+2)/10., 2*radius+4
  keep = (x >= -limit) & (x < limit) & (y >= -.15) & (y < 1.05) & (z >= 2.5) & (z < 20.5)
  i = np.floor(x[keep]*10).astype(int)+radius+2
  j = np.floor(z[keep]*4).astype(int)-10
  band = np.searchsorted([.25, .65], y[keep], side="right")
  weight = z[keep]**2/focal_product
  bins = np.bincount((band*width+i)*72+j, weights=weight, minlength=3*width*72).reshape(3, width, 72)
  integral = np.pad(bins.cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
  area = integral[:, 4:, 4:]-integral[:, :-4, 4:]-integral[:, 4:, :-4]+integral[:, :-4, :-4]
  return np.round(np.maximum(0., area.min(axis=0)), 6)


def surfaces(raw, left, right, scale=1, *, radius=12):
  """OpenCV 1/16 pixel disparity, positive candidates only. This is not a pedestrian classifier."""
  if raw.ndim != 2 or raw.dtype != np.int16:
    raise ValueError("Expected a fixed point disparity map")
  if scale not in (1, 2):
    raise ValueError("Expected native or half resolution")
  v, u = np.nonzero(raw >= 16*16//scale)
  disparity = raw[v, u]*float(scale)/16.
  if scale == 2:
    u, v = u*2+96.5, v*2+98.5
  x, y, z = xyz(u, v, disparity, left, right)
  return support(x, y, z, left[0, 0]*left[1, 1]/scale**2, radius=radius)


def decode(cv, data, sample, scale, *, crop_stop=1056):
  if (type(crop_stop) is not int or (scale == 2 and (not 96 < crop_stop <= sample.width or crop_stop % 2)) or
      (scale != 2 and crop_stop != 1056)):
    raise ValueError("Expected an even, in-frame right edge for half-resolution stereo")
  image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE)
  if image is None or image.shape != (sample.height, sample.width) or image.dtype != np.uint8:
    raise ValueError("Invalid frame or image size")
  if scale == 2:
    return cv.resize(image[98:370, 96:crop_stop], ((crop_stop-96)//2, 136), interpolation=cv.INTER_AREA)
  return image


def calculate(directory, parts, key, scale, lags=LAGS, *, radius=12, crop_stop=1056):
  cv = import_module("cv2")
  cv.setNumThreads(1)
  cv.ocl.setUseOpenCL(False)
  sample = LEFT[key]
  source = kitti_detect.images(verified(parts/f"{key:04d}.part", sample.digest), key, sample=sample)
  other = kitti_detect.images(verified(parts/f"{key:04d}.right", RIGHT[key][2]), key, sample=sample, camera=3)
  left, right = camera_stereo.projections(directory/"data_tracking_calib.zip", key)
  stereo = cv.StereoSGBM_create(minDisparity=16//scale, numDisparities=128//scale, blockSize=5, P1=200, P2=800,
                               disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=10, speckleWindowSize=60//scale**2,
                               speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM)
  result = np.zeros((len(lags), len(source), 2*radius+1, len(Z)), dtype=np.float32)
  history = []
  for i in sample.frames:
    a = decode(cv, source[i], sample, scale, crop_stop=crop_stop)
    history.append(decode(cv, other[i], sample, scale, crop_stop=crop_stop))
    history = history[-(max(lags)+1):]
    for slot, delay in enumerate(lags):
      if i >= delay:
        result[slot, i] = surfaces(stereo.compute(a, history[-1-delay]), left, right, scale, radius=radius)
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--parts", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--keys", type=int, nargs="+", default=list(LEFT), choices=LEFT)
  parser.add_argument("--scale", type=int, choices=(1, 2), default=2)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  for k in args.keys:
    result = calculate(args.directory, args.parts, k, args.scale)
    np.savez_compressed(args.out/f"depth_{k:04d}.npz", grids=result, scale=args.scale, lags=LAGS, left=LEFT[k].digest, right=RIGHT[k][2])
    print(k, result.shape, flush=True)


if __name__ == "__main__":
  main()
