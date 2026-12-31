"""Pinned rectified KITTI Tracking color pairs for desktop diagnostics, never for control.

Each cache contains the left narrow, left wide, and right wide model inputs.
These projections preserve the actual stereo baseline and do not simulate a C3X.
"""
import argparse
import io
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from openpilot.tools.corolla_sil import kitti_detect, kitti_labels, kitti_moving, road_model
from openpilot.tools.corolla_sil.pedestrian_eval import verified

# Inclusive byte ranges in data_tracking_image_2.zip and data_tracking_image_3.zip.
LEFT = {
  **kitti_moving.SAMPLES, **{k: kitti_detect.SAMPLES[k] for k in (16, 17)},
  3: kitti_detect.Sample(955201800, 1090491216, "d31d5393b2f80e56abd66dc8a7f93d7cb98b78ac88d08d035a847a53fd8232a3", 1242, 375, tuple(range(144))),
  6: kitti_detect.Sample(6294069529, 6523215619, "b1dfb29c30b1b3254a65d97bc6c103cfd8f1c4abb0a037374253498d0b8098c4", 1242, 375, tuple(range(270))),
  12: kitti_detect.Sample(4505566511, 4568095869, "1f2bd9681680e545086f23e4482eb68c83ac6a69b649eed39648544060f1b336", 1242, 375, tuple(range(78))),
}
RIGHT = {
  3: (907324331, 1036921807, "cb449efe762e5e60fe770a2d5f4bea542ed40d8bf56ca388894f4eac88e1463d"),
  6: (6003810091, 6221920305, "7c7182cec06f9ac6978740c8391d3240a7d10c8aa5807905525708003a48933c"),
  12: (4307890197, 4367749642, "46470b9f3ac1b1019d3e17dd49ed4f10032a9de6b46469a9dc2cabf8751b16d1"),
  15: (635286338, 907324249, "1f99c676ad88a722af3cc5ea7cc89d72cb674508c2d794d155dfd1b274045cfe"),
  16: (5211105394, 5373048000, "b839b023307e683912333ee8e1392799f6f5b7123f78ac5d5af8259802b8b1b1"),
  17: (4190635537, 4307890115, "480addcd6c934f1334d029cfb2de160ce27bbe232a41397aa26e05b35c7aefe8"),
  19: (1036921889, 1871296562, "50b84c4c3520570675ca0c2ccdca11402c3dcc0e39c84466c1d27418c4e81065"),
}
SHAPE = (3, 6, 128, 256)
PACKED = {
  3: "d00e88e99c04fa1bb2649d337ef386464b958173ba74e27b8a8b8ea2253b6f93",
  6: "e61a8255f1843dd9d98d4091bd5e852da7e1d1950649f8d98a1e9726bfe54868",
  12: "47b1a497cfd511c91878e72b21f63441cae2e43148c8ef3df25e0ecb2cf82d30",
  15: "1e82ace178a779274ab345d6236fc8c1a7fc71baf032ad3dc833050cbf92318b",
  16: "4b5c736c9b7436bc274b0f25dfed3aa3f6d8b875423ed6002bfa8de410b11b66",
  17: "acb55cf43aecaf6b0eba2221d1acfbac569a3d46e4c91596a7d2e55584fed8e0",
  19: "9a0533b90a146731dedcf4880505d64f3bc3b1e9124ee69f7327d470b15cd673",
}


def projections(path: Path, key: int) -> tuple[np.ndarray, np.ndarray]:
  with zipfile.ZipFile(io.BytesIO(verified(path, kitti_labels.CALIB_SHA))) as calib:
    text = calib.read(f"training/calib/{key:04d}.txt").decode("ascii")
  left, right = kitti_labels._projection(text), kitti_labels._projection(text, 3)
  if not np.array_equal(left[:, :3], right[:, :3]) or right[0, 3] >= left[0, 3]:
    raise ValueError("Expected rectified KITTI color pair")
  return left, right


def encode(data: memoryview, sample: kitti_detect.Sample, matrices: list[np.ndarray]):
  with Image.open(io.BytesIO(data), formats=("PNG",)) as img:
    if img.mode != "RGB" or img.size != (sample.width, sample.height):
      raise ValueError("Unexpected color frame geometry")
    source = road_model.planes(np.asarray(img))
  return [road_model.pack(source, matrix)[0] for matrix in matrices]


def prepare(calib: Path, parts: Path, out: Path, key: int) -> None:
  p2, p3 = projections(calib, key)
  sample = LEFT[key]
  left = kitti_detect.images(verified(parts / f"{key:04d}.part", sample.digest), key, sample=sample)
  right = kitti_detect.images(verified(parts / f"{key:04d}.right", RIGHT[key][2]), key, sample=sample, camera=3)
  pair = [road_model.warp(p2, np.eye(4), "identity", v) for v in (0, 1)]
  other = [road_model.warp(p3, np.eye(4), "identity", 1)]
  out.mkdir(parents=True, exist_ok=True)
  with (out / f"{key:04d}.yuv").open("wb") as stream:
    for i in range(len(sample.frames)):
      batch = [*encode(left[i], sample, pair), *encode(right[i], sample, other)]
      stream.write(np.stack(batch).tobytes())


def load(out: Path, key: int) -> np.ndarray:
  data = verified(out / f"{key:04d}.yuv", PACKED[key])
  return np.frombuffer(data, dtype=np.uint8).reshape(len(LEFT[key].frames), *SHAPE)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("calib", type=Path)
  parser.add_argument("--parts", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  for key in RIGHT:
    prepare(args.calib, args.parts, args.out, key)
    print(key, load(args.out, key).shape, flush=True)


if __name__ == "__main__":
  main()
